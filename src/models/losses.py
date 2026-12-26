"""Masked multi-task losses for CiPA-LTN (Phase 2).

All losses follow strict NaN/sentinel-safe masking semantics:
  * masked-out slots are replaced with zero targets BEFORE any arithmetic;
  * masked-out slots contribute exact zero loss and exact zero gradient;
  * all-masked batches return a differentiable zero scalar connected to ``preds``.

Conventions:
  * ``preds``, ``targets``, and ``mask`` have the same shape ``(..., C)`` where the
    last dimension is the task/channel axis.
  * ``mask > 0`` marks a valid label. Mask values are treated as binary.
  * ``masked_multitask_loss`` expects probabilities in ``[0, 1]`` by default
    (``from_logits=False``). Use ``from_logits=True`` to pass raw logits.
  * The loss is first averaged within each task over its valid labels, then the
    per-task losses are averaged across active tasks with ``task_weights``:
    ``L = sum_c (a_c * w_c * L_c) / sum_c (a_c * w_c)`` where ``a_c`` marks tasks
    with at least one valid label. This keeps a dense task (hERG) from drowning
    sparse tasks (Nav1.5, Cav1.2) through label count alone. With a single task
    (or 1-D input), this is exactly the standard masked mean loss.
  * ``task_weights`` (shape ``(C,)``) scales per-task losses; ``pos_weight`` (shape
    ``(C,)``) scales the positive-class term inside each task's BCE.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch


def _prepare_task_vector(
    vector: Any,
    pred_shape: torch.Size,
    name: str,
    device: torch.device,
    dtype: torch.dtype,
    *,
    broadcast: bool,
) -> torch.Tensor | None:
    """Validate a ``(C,)`` task vector and optionally reshape it for broadcasting."""
    if vector is None:
        return None
    tensor = torch.as_tensor(vector, device=device, dtype=dtype)
    if tensor.ndim != 1:
        raise ValueError(
            f"{name} must be a 1-D tensor of shape (C,), got {tuple(tensor.shape)}"
        )
    if tensor.numel() == 0:
        raise ValueError(f"{name} must not be empty")
    n_tasks = int(pred_shape[-1]) if len(pred_shape) >= 1 else 1
    if tensor.numel() == n_tasks:
        vec = tensor
    elif tensor.numel() == 1:
        vec = tensor.expand(n_tasks)
    else:
        raise ValueError(
            f"{name} has {tensor.numel()} entries but preds has {n_tasks} task(s) "
            f"(last dimension of shape {tuple(pred_shape)})"
        )
    if not broadcast:
        return vec
    if len(pred_shape) == 0:
        return vec.reshape(())
    return vec.reshape(*([1] * (len(pred_shape) - 1)), n_tasks)


def _validate_inputs(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    fn_name: str,
) -> None:
    if not isinstance(preds, torch.Tensor):
        raise TypeError(f"{fn_name}: preds must be a torch.Tensor")
    if not isinstance(targets, torch.Tensor):
        raise TypeError(f"{fn_name}: targets must be a torch.Tensor")
    if not isinstance(mask, torch.Tensor):
        raise TypeError(f"{fn_name}: mask must be a torch.Tensor")
    if not preds.is_floating_point():
        raise TypeError(f"{fn_name}: preds must be a floating-point tensor")
    if targets.shape != preds.shape or mask.shape != preds.shape:
        raise ValueError(
            f"{fn_name}: preds {tuple(preds.shape)}, targets {tuple(targets.shape)}, "
            f"and mask {tuple(mask.shape)} must have the same shape"
        )


def _masked_weighted_task_mean(
    values: torch.Tensor,
    mask_bool: torch.Tensor,
    task_weights: torch.Tensor | None,
    preds: torch.Tensor,
) -> torch.Tensor:
    """Per-task masked means, weighted across tasks that have valid labels."""
    mask_f = mask_bool.to(dtype=preds.dtype)
    if preds.ndim == 1:
        task_totals = values * mask_f
        task_counts = mask_f
    else:
        reduce_dims = tuple(range(preds.ndim - 1))
        task_totals = (values * mask_f).sum(dim=reduce_dims)
        task_counts = mask_f.sum(dim=reduce_dims)

    active = task_counts > 0
    task_means = torch.where(
        active,
        task_totals / task_counts.clamp(min=1.0),
        torch.zeros_like(task_totals),
    )
    if task_weights is None:
        weights = active.to(dtype=preds.dtype)
    else:
        weights = task_weights * active.to(dtype=preds.dtype)
    denom = weights.sum()
    if not bool(torch.isfinite(denom).item()) or float(denom.detach().item()) <= 0.0:
        return preds.sum() * 0.0
    return (task_means * weights).sum() / denom


def masked_multitask_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    task_weights: torch.Tensor | None = None,
    pos_weight: torch.Tensor | None = None,
    from_logits: bool = False,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Masked binary cross-entropy with per-task balancing.

    Args:
        preds: Predicted probabilities in ``[0, 1]`` (or logits when
            ``from_logits=True``). Shape ``(..., C)``.
        targets: Binary targets in ``{0, 1}``. Values in masked-out slots may be
            ``NaN``, ``-1``, ``-999``, or any sentinel; they are replaced with zero
            before any arithmetic.
        mask: Label mask; ``mask > 0`` marks a valid slot.
        task_weights: Optional per-task weights of shape ``(C,)`` applied to the
            per-task masked means.
        pos_weight: Optional per-task positive-class weights of shape ``(C,)``.
        from_logits: If True, apply ``sigmoid`` to ``preds`` before BCE.
        eps: Probability clipping epsilon for numerical stability.

    Returns:
        Scalar loss tensor. Returns ``preds.sum() * 0.0`` (differentiable zero)
        when no slot is valid.
    """
    _validate_inputs(preds, targets, mask, "masked_multitask_loss")

    task_w = _prepare_task_vector(
        task_weights,
        preds.shape,
        "task_weights",
        preds.device,
        preds.dtype,
        broadcast=False,
    )
    pos_w = _prepare_task_vector(
        pos_weight,
        preds.shape,
        "pos_weight",
        preds.device,
        preds.dtype,
        broadcast=True,
    )
    if task_w is not None and bool((task_w < 0).any().item()):
        raise ValueError("task_weights must be non-negative")
    if pos_w is not None and bool((pos_w < 0).any().item()):
        raise ValueError("pos_weight must be non-negative")

    mask_bool = mask > 0
    # Mask BEFORE arithmetic so NaN/sentinel targets in masked slots never
    # enter any log/mean computation (forward or backward).
    safe_targets = torch.where(mask_bool, targets, torch.zeros_like(targets)).to(
        dtype=preds.dtype
    )

    if not bool(torch.any(mask_bool).item()):
        return preds.sum() * 0.0

    if from_logits:
        probs = torch.sigmoid(preds)
    else:
        probs = preds
    probs = torch.clamp(probs, min=eps, max=1.0 - eps)

    log_p = torch.log(probs)
    log_1mp = torch.log1p(-probs)
    if pos_w is None:
        bce = -(safe_targets * log_p + (1.0 - safe_targets) * log_1mp)
    else:
        bce = -(pos_w * safe_targets * log_p + (1.0 - safe_targets) * log_1mp)

    return _masked_weighted_task_mean(bce, mask_bool, task_w, preds)


def masked_mse_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    *,
    task_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Masked mean-squared error with per-task balancing for pIC50 heads.

    Masked-out slots are replaced with zero targets before arithmetic and
    contribute exact zero loss and exact zero gradient. Per-task errors are
    averaged over valid labels, then weighted across active tasks. Returns a
    differentiable zero scalar connected to ``preds`` when the mask has no active
    slots.
    """
    _validate_inputs(preds, targets, mask, "masked_mse_loss")
    task_w = _prepare_task_vector(
        task_weights,
        preds.shape,
        "task_weights",
        preds.device,
        preds.dtype,
        broadcast=False,
    )
    if task_w is not None and bool((task_w < 0).any().item()):
        raise ValueError("task_weights must be non-negative")

    mask_bool = mask > 0
    safe_targets = torch.where(mask_bool, targets, torch.zeros_like(targets)).to(
        dtype=preds.dtype
    )
    if not bool(torch.any(mask_bool).item()):
        return preds.sum() * 0.0

    squared_error = (preds - safe_targets) ** 2
    return _masked_weighted_task_mean(squared_error, mask_bool, task_w, preds)


def compute_task_weights(
    train_df: Any,
    mask_cols: Sequence[str],
    strategy: str = "inv_sqrt",
) -> torch.Tensor:
    """Compute normalized per-task weights from training-fold label counts.

    The weights are normalized to mean 1.0 (sum == number of tasks). Because
    :func:`masked_multitask_loss` / :func:`masked_mse_loss` average per-task
    masked losses and then weight across active tasks, the share of task ``c``
    in the loss is ``w_c / sum_active(w)`` (if all task losses are equal) and
    does not scale with label count. With ``inv_sqrt`` the share scales as
    ``1 / sqrt(n_c)``: on tan70 train counts (238,678 / 2,674 / 812) hERG gets
    about 3.6% weight instead of drowning the sparse channels.

    Strategies:
      * ``inv_sqrt`` (default): ``w_c = 1 / sqrt(n_c)``
      * ``inv_freq``: ``w_c = 1 / n_c`` (fully count-balanced)
      * ``sqrt``: ``w_c = sqrt(n_c)``
      * ``uniform``: all ones (equal per-task means)

    ``n_c`` is the number of active (truthy) entries in each mask column on the
    training fold; zero-count tasks are clamped to n_c = 1.
    """
    if not mask_cols:
        raise ValueError("mask_cols must contain at least one mask column name")
    import pandas as pd

    counts: list[float] = []
    for col in mask_cols:
        if col not in train_df.columns:
            raise KeyError(f"Mask column not found in train_df: {col!r}")
        series = pd.to_numeric(train_df[col], errors="coerce").fillna(0.0)
        n_active = float((series.to_numpy() > 0).sum())
        counts.append(max(n_active, 1.0))
    count_array = np.asarray(counts, dtype=np.float64)

    name = str(strategy).strip().lower()
    if name in ("inv_sqrt", "inverse_sqrt"):
        raw = 1.0 / np.sqrt(count_array)
    elif name in ("inv_freq", "inverse", "inv_count"):
        raw = 1.0 / count_array
    elif name in ("sqrt", "sqrt_freq"):
        raw = np.sqrt(count_array)
    elif name in ("uniform", "none"):
        raw = np.ones_like(count_array)
    else:
        raise ValueError(
            f"Unknown strategy {strategy!r}; expected one of "
            "'inv_sqrt', 'inv_freq', 'sqrt', 'uniform'"
        )
    normalized = raw / raw.mean()
    return torch.tensor(normalized, dtype=torch.float32)
