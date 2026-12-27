#!/usr/bin/env python3
"""Unified training CLI for CiPA-LTN baselines and CiPA-LTN (Phases 4-6).

Example:
    python src/train.py --model cipa_ltn --seed 42
    python src/train.py --model cipa_ltn --split tan70 --seed 42 --smoke-test

Strict rules implemented here:
  * deterministic seeding of Python, NumPy, Torch (and CUDA if present);
  * RDKit descriptor scaling fitted strictly on the ``train`` fold only;
  * never train on ``val``, ``test``, ``excluded``, or CiPA 28 rows;
  * masked binary/regression losses only over matching ``mask_*`` columns;
  * LTN models add ``lambda_logic * compute_logic_loss(outputs)["loss"]``;
  * best validation checkpoint selected by mean active-channel AUROC
    (``herg_blocker_10um`` AUROC for hERG-only models);
  * evaluation is automatically invoked from ``src/evaluate.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import (  # noqa: E402
    HERG_MODEL_NAMES,
    MODEL_NAMES,
    FeatureArrays,
    compute_auroc,
    fit_descriptor_scaler,
    get_model_heads,
    load_chemberta_embeddings,
    load_config_paths,
    load_feature_cache,
    make_feature_arrays,
    resolve_device,
    sanitize_json,
)
from src.models.architectures import (  # noqa: E402
    BINARY_HEADS,
    REGRESSION_HEADS,
    build_model,
)
from src.models.losses import (  # noqa: E402
    compute_task_weights,
    masked_mse_loss,
    masked_multitask_loss,
)

SMOKE_TRAIN_ROWS = 2048
SMOKE_VAL_ROWS = 512
SMOKE_TEST_ROWS = 512
SMOKE_EPOCHS = 2


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, Torch, and CUDA RNGs for deterministic runs."""
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cudnn = getattr(torch.backends, "cudnn", None)
    if cudnn is not None:
        cudnn.deterministic = True
        cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Deterministic smoke-test subsampling
# ---------------------------------------------------------------------------


def _strata_codes(df: pd.DataFrame, columns: Sequence[str]) -> np.ndarray:
    """Encode binary label availability/values into integer strata codes."""
    n = len(df)
    codes = np.zeros(n, dtype=np.int64)
    for column in columns:
        mapped = np.zeros(n, dtype=np.int64)
        if column in df.columns and f"mask_{column}" in df.columns:
            values = pd.to_numeric(df[column], errors="coerce").to_numpy(
                dtype=np.float64
            )
            mask = (
                df[f"mask_{column}"].fillna(False).to_numpy(dtype=bool)
                & np.isfinite(values)
            )
            mapped[mask] = (values[mask] >= 0.5).astype(np.int64) + 1
        codes = codes * 3 + mapped
    return codes


def _stratified_pick(
    pool: np.ndarray,
    codes: np.ndarray,
    n_select: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Deterministically pick ``n_select`` indices while covering all strata."""
    pool = np.asarray(pool, dtype=np.int64)
    codes = np.asarray(codes, dtype=np.int64)
    if pool.size == 0 or n_select <= 0:
        return np.empty(0, dtype=np.int64)
    if pool.size <= n_select:
        return np.sort(pool.copy())
    chosen: list[int] = []
    remaining_chunks: list[np.ndarray] = []
    for code in np.unique(codes):
        group = pool[codes == code].copy()
        rng.shuffle(group)
        if len(chosen) < n_select:
            chosen.append(int(group[0]))
            group = group[1:]
        if group.size:
            remaining_chunks.append(group)
    remaining = (
        np.concatenate(remaining_chunks) if remaining_chunks else np.empty(0, dtype=np.int64)
    )
    left = int(n_select) - len(chosen)
    if left > 0 and remaining.size > 0:
        rng.shuffle(remaining)
        chosen.extend(int(value) for value in remaining[:left])
    return np.sort(np.asarray(chosen, dtype=np.int64))


def select_smoke_positions(
    fold_df: pd.DataFrame,
    fold: str,
    target_rows: int,
    seed: int,
) -> np.ndarray:
    """Deterministically select smoke rows with sparse and label coverage.

    Guarantees that every available binary head has both classes present and
    every available regression head has at least two distinct target values,
    while including sparse Nav1.5/Cav1.2 rows in every fold.
    """
    n_total = len(fold_df)
    if n_total <= target_rows:
        return np.arange(n_total, dtype=np.int64)
    fold_offset = {"train": 11, "val": 23, "test": 37}.get(fold, 0)
    rng = np.random.default_rng(int(seed) * 1000003 + fold_offset)
    positions = np.arange(n_total, dtype=np.int64)

    forced: list[int] = []
    # Guarantee both classes for every binary head (when the fold has them).
    for column in BINARY_HEADS:
        if column not in fold_df.columns or f"mask_{column}" not in fold_df.columns:
            continue
        values = pd.to_numeric(fold_df[column], errors="coerce").to_numpy(
            dtype=np.float64
        )
        mask = (
            fold_df[f"mask_{column}"].fillna(False).to_numpy(dtype=bool)
            & np.isfinite(values)
        )
        for label in (0.0, 1.0):
            candidates = positions[mask & (values == label)]
            if candidates.size:
                forced.append(int(candidates[int(rng.integers(0, candidates.size))]))

    # Guarantee >= 2 distinct regression targets for every available pIC50 head.
    for column in REGRESSION_HEADS:
        if column not in fold_df.columns or f"mask_{column}" not in fold_df.columns:
            continue
        values = pd.to_numeric(fold_df[column], errors="coerce").to_numpy(
            dtype=np.float64
        )
        mask = (
            fold_df[f"mask_{column}"].fillna(False).to_numpy(dtype=bool)
            & np.isfinite(values)
        )
        candidates = positions[mask]
        if candidates.size >= 2:
            order = np.argsort(values[candidates], kind="mergesort")
            forced.append(int(candidates[order[0]]))
            forced.append(int(candidates[order[-1]]))

    forced = sorted(set(forced))[:target_rows]
    selected: set[int] = set(forced)

    # Sparse channel indicator: any row with a Nav1.5 or Cav1.2 blocker label.
    sparse_mask = np.zeros(n_total, dtype=bool)
    for column in ("nav15_blocker", "cav12_blocker"):
        if column in fold_df.columns and f"mask_{column}" in fold_df.columns:
            sparse_mask |= (
                fold_df[f"mask_{column}"].fillna(False).to_numpy(dtype=bool)
            )

    remaining_budget = int(target_rows) - len(selected)
    if remaining_budget > 0:
        unselected = ~np.isin(positions, forced)
        sparse_pool = positions[sparse_mask & unselected]
        dense_pool = positions[(~sparse_mask) & unselected]

        if fold == "train":
            sparse_target_total = min(
                int(sparse_mask.sum()), max(1, int(target_rows) // 2)
            )
            forced_sparse = sum(1 for pos in forced if sparse_mask[pos])
            need_sparse = min(
                int(sparse_pool.size),
                max(0, sparse_target_total - forced_sparse),
            )
        else:
            need_sparse = min(int(sparse_pool.size), remaining_budget)
        need_sparse = min(need_sparse, remaining_budget)
        need_dense = min(int(dense_pool.size), remaining_budget - need_sparse)
        leftover = remaining_budget - need_sparse - need_dense
        if leftover > 0:
            extra_sparse = min(int(sparse_pool.size) - need_sparse, leftover)
            need_sparse += extra_sparse
            leftover -= extra_sparse
            extra_dense = min(int(dense_pool.size) - need_dense, leftover)
            need_dense += extra_dense

        sparse_codes = _strata_codes(
            fold_df, ("nav15_blocker", "cav12_blocker")
        )[sparse_pool]
        dense_codes = _strata_codes(
            fold_df, ("herg_blocker_10um", "herg_blocker_1um")
        )[dense_pool]
        chosen_sparse = _stratified_pick(
            sparse_pool, sparse_codes, need_sparse, rng
        )
        chosen_dense = _stratified_pick(dense_pool, dense_codes, need_dense, rng)
        selected.update(int(pos) for pos in chosen_sparse.tolist())
        selected.update(int(pos) for pos in chosen_dense.tolist())

    if len(selected) < target_rows:
        leftover_pool = positions[~np.isin(positions, list(selected))]
        rng.shuffle(leftover_pool)
        selected.update(
            int(pos)
            for pos in leftover_pool[: target_rows - len(selected)].tolist()
        )
    return np.sort(np.asarray(sorted(selected), dtype=np.int64))


# ---------------------------------------------------------------------------
# Targets, losses, and epoch loops
# ---------------------------------------------------------------------------


def _prepare_dataset(
    df: pd.DataFrame,
    binary_heads: Sequence[str],
    regression_heads: Sequence[str],
    device: torch.device,
) -> dict[str, Any]:
    """Build CPU/device tensors and NumPy targets with strict masks."""
    n = len(df)
    binary_targets = np.zeros((n, len(binary_heads)), dtype=np.float32)
    binary_masks = np.zeros((n, len(binary_heads)), dtype=bool)
    for index, column in enumerate(binary_heads):
        if column not in df.columns:
            raise KeyError(f"Dataset is missing binary target column: {column}")
        values = pd.to_numeric(df[column], errors="coerce").to_numpy(
            dtype=np.float64
        )
        mask = np.isfinite(values)
        if f"mask_{column}" in df.columns:
            mask &= df[f"mask_{column}"].fillna(False).to_numpy(dtype=bool)
        safe_values = np.where(mask, values, 0.0).astype(np.float32)
        binary_targets[:, index] = np.nan_to_num(
            safe_values, nan=0.0, posinf=0.0, neginf=0.0
        )
        binary_masks[:, index] = mask

    regression_targets = np.zeros((n, len(regression_heads)), dtype=np.float32)
    regression_masks = np.zeros((n, len(regression_heads)), dtype=bool)
    for index, column in enumerate(regression_heads):
        if column not in df.columns:
            raise KeyError(f"Dataset is missing regression target column: {column}")
        values = pd.to_numeric(df[column], errors="coerce").to_numpy(
            dtype=np.float64
        )
        mask = np.isfinite(values)
        if f"mask_{column}" in df.columns:
            mask &= df[f"mask_{column}"].fillna(False).to_numpy(dtype=bool)
        safe_values = np.where(mask, values, 0.0).astype(np.float32)
        regression_targets[:, index] = np.nan_to_num(
            safe_values, nan=0.0, posinf=0.0, neginf=0.0
        )
        regression_masks[:, index] = mask

    return {
        "binary_targets_np": binary_targets,
        "binary_masks_np": binary_masks,
        "binary_targets": torch.from_numpy(binary_targets).to(device),
        "binary_masks": torch.from_numpy(binary_masks).to(device),
        "regression_targets": torch.from_numpy(regression_targets).to(device),
        "regression_masks": torch.from_numpy(regression_masks).to(device),
    }


def _compute_losses(
    model: torch.nn.Module,
    outputs: dict[str, torch.Tensor],
    batch_indices: torch.Tensor,
    dataset: dict[str, Any],
    binary_weights: torch.Tensor,
    regression_weights: torch.Tensor,
    lambda_logic: float,
    lambda_reg: float,
    is_ltn: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None]:
    binary_loss = masked_multitask_loss(
        outputs["binary_logits"],
        dataset["binary_targets"][batch_indices],
        dataset["binary_masks"][batch_indices],
        from_logits=True,
        task_weights=binary_weights,
    )
    regression_loss = masked_mse_loss(
        outputs["pic50_preds"],
        dataset["regression_targets"][batch_indices],
        dataset["regression_masks"][batch_indices],
        task_weights=regression_weights,
    )
    total_loss = binary_loss + float(lambda_reg) * regression_loss
    logic_outputs: dict[str, torch.Tensor] | None = None
    if is_ltn:
        if hasattr(model, "axiom_loss") and getattr(model.axiom_loss, "mask_pic50_axiom", False):
            logic_outputs = model.compute_logic_loss(
                outputs, pchembl_mask=dataset["regression_masks"][batch_indices]
            )
        else:
            logic_outputs = model.compute_logic_loss(outputs)
        total_loss = total_loss + float(lambda_logic) * logic_outputs["loss"]
    return total_loss, binary_loss, regression_loss, logic_outputs


def _epoch_permutation(n: int, seed: int, epoch: int) -> np.ndarray:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) * 100003 + int(epoch) * 7919 + 17)
    return torch.randperm(n, generator=generator).numpy()


def _run_train_epoch(
    model: torch.nn.Module,
    features: FeatureArrays,
    dataset: dict[str, Any],
    binary_weights: torch.Tensor,
    regression_weights: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    batch_size: int,
    seed: int,
    epoch: int,
    lambda_logic: float,
    lambda_reg: float,
    is_ltn: bool,
) -> dict[str, Any]:
    model.train()
    n = features.n_rows
    permutation = _epoch_permutation(n, seed, epoch)
    sums: dict[str, float] = {
        "loss": 0.0,
        "binary_loss": 0.0,
        "regression_loss": 0.0,
        "logic_loss": 0.0,
    }
    sat_sums: dict[str, float] = {}
    seen = 0
    for start in range(0, n, int(batch_size)):
        batch_idx = permutation[start : start + int(batch_size)]
        if batch_idx.size == 0:
            continue
        batch_tensor = torch.as_tensor(
            batch_idx, dtype=torch.long, device=device
        )
        batch_features = features.batch(batch_idx, device)
        outputs = model(batch_features)
        total_loss, binary_loss, regression_loss, logic_outputs = _compute_losses(
            model,
            outputs,
            batch_tensor,
            dataset,
            binary_weights,
            regression_weights,
            lambda_logic=lambda_logic,
            lambda_reg=lambda_reg,
            is_ltn=is_ltn,
        )
        optimizer.zero_grad(set_to_none=True)
        total_loss.backward()
        optimizer.step()

        batch_count = int(batch_idx.size)
        seen += batch_count
        sums["loss"] += float(total_loss.detach().item()) * batch_count
        sums["binary_loss"] += float(binary_loss.detach().item()) * batch_count
        sums["regression_loss"] += (
            float(regression_loss.detach().item()) * batch_count
        )
        if logic_outputs is not None:
            sums["logic_loss"] += (
                float(logic_outputs["loss"].detach().item()) * batch_count
            )
            for key, value in logic_outputs.items():
                if key == "loss":
                    continue
                sat_sums[key] = sat_sums.get(key, 0.0) + float(
                    value.detach().item()
                ) * batch_count

    if seen <= 0:
        raise RuntimeError("Training epoch had zero samples")
    return {
        "loss": sums["loss"] / seen,
        "binary_loss": sums["binary_loss"] / seen,
        "regression_loss": sums["regression_loss"] / seen,
        "logic_loss": (sums["logic_loss"] / seen) if is_ltn else None,
        "logic_sat": (
            {key: value / seen for key, value in sat_sums.items()}
            if is_ltn
            else None
        ),
    }


def _selection_score(model_name: str, auroc_map: dict[str, float | None]) -> float | None:
    if model_name in HERG_MODEL_NAMES:
        return auroc_map.get("herg_blocker_10um")
    values = [
        float(value)
        for value in auroc_map.values()
        if value is not None and math.isfinite(float(value))
    ]
    if not values:
        return None
    return float(np.mean(values))


def _run_eval_epoch(
    model: torch.nn.Module,
    features: FeatureArrays,
    dataset: dict[str, Any],
    binary_heads: Sequence[str],
    binary_weights: torch.Tensor,
    regression_weights: torch.Tensor,
    device: torch.device,
    batch_size: int,
    lambda_logic: float,
    lambda_reg: float,
    is_ltn: bool,
) -> dict[str, Any]:
    model.eval()
    n = features.n_rows
    sums: dict[str, float] = {
        "loss": 0.0,
        "binary_loss": 0.0,
        "regression_loss": 0.0,
        "logic_loss": 0.0,
    }
    sat_sums: dict[str, float] = {}
    probability_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n, int(batch_size)):
            batch_idx = np.arange(
                start, min(start + int(batch_size), n), dtype=np.int64
            )
            if batch_idx.size == 0:
                continue
            batch_tensor = torch.as_tensor(
                batch_idx, dtype=torch.long, device=device
            )
            batch_features = features.batch(batch_idx, device)
            outputs = model(batch_features)
            (
                total_loss,
                binary_loss,
                regression_loss,
                logic_outputs,
            ) = _compute_losses(
                model,
                outputs,
                batch_tensor,
                dataset,
                binary_weights,
                regression_weights,
                lambda_logic=lambda_logic,
                lambda_reg=lambda_reg,
                is_ltn=is_ltn,
            )
            batch_count = int(batch_idx.size)
            sums["loss"] += float(total_loss.detach().item()) * batch_count
            sums["binary_loss"] += (
                float(binary_loss.detach().item()) * batch_count
            )
            sums["regression_loss"] += (
                float(regression_loss.detach().item()) * batch_count
            )
            if logic_outputs is not None:
                sums["logic_loss"] += (
                    float(logic_outputs["loss"].detach().item()) * batch_count
                )
                for key, value in logic_outputs.items():
                    if key == "loss":
                        continue
                    sat_sums[key] = sat_sums.get(key, 0.0) + float(
                        value.detach().item()
                    ) * batch_count
            probability_chunks.append(
                outputs["binary_probs"]
                .detach()
                .cpu()
                .to(dtype=torch.float32)
                .numpy()
            )

    if not probability_chunks:
        raise RuntimeError("Validation epoch had zero samples")
    probabilities = np.concatenate(probability_chunks, axis=0)
    target_np = dataset["binary_targets_np"]
    mask_np = dataset["binary_masks_np"]
    auroc_map: dict[str, float | None] = {}
    for index, head in enumerate(binary_heads):
        mask = mask_np[:, index]
        auroc_map[head] = compute_auroc(
            target_np[mask, index], probabilities[mask, index]
        )
    return {
        "loss": sums["loss"] / n,
        "binary_loss": sums["binary_loss"] / n,
        "regression_loss": sums["regression_loss"] / n,
        "logic_loss": (sums["logic_loss"] / n) if is_ltn else None,
        "logic_sat": (
            {key: value / n for key, value in sat_sums.items()}
            if is_ltn
            else None
        ),
        "auroc": auroc_map,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train CiPA-LTN baselines / CiPA-LTN models with masked multi-task losses."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML config (default: configs/default.yaml).",
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_NAMES),
        help="Model architecture to train (required).",
    )
    parser.add_argument(
        "--split",
        type=str,
        choices=["tan70", "tan60"],
        default="tan70",
        help="Tanimoto split to train on (default: tan70).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument(
        "--epochs", type=int, default=25, help="Number of training epochs (default: 25)."
    )
    parser.add_argument(
        "--batch-size", type=int, default=256, help="Batch size (default: 256)."
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3).")
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="AdamW weight decay (default: 1e-4).",
    )
    parser.add_argument(
        "--hidden-dims",
        nargs="+",
        type=int,
        default=[512, 256],
        help="MLP hidden dimensions (default: 512 256).",
    )
    parser.add_argument(
        "--dropout", type=float, default=0.2, help="Dropout rate (default: 0.2)."
    )
    parser.add_argument(
        "--lambda-logic",
        type=float,
        default=0.2,
        help="Weight on LTN logic loss for LTN models (default: 0.2).",
    )
    parser.add_argument(
        "--lambda-reg",
        type=float,
        default=0.1,
        help="Weight on masked MSE regression loss (default: 0.1).",
    )
    parser.add_argument(
        "--axiom-slope",
        type=float,
        default=4.0,
        help="Logistic slope of pIC50-to-block axioms (default: 4.0).",
    )
    parser.add_argument(
        "--axiom-weights",
        nargs=3,
        type=float,
        default=[1.0, 1.0, 0.2],
        metavar=("W1", "W2", "W3"),
        help="Weights for CiPA axioms 1-3 (default: 1.0 1.0 0.2).",
    )
    parser.add_argument(
        "--detach-channels-for-tdp",
        action="store_true",
        help="Detach channel heads in CiPA Axioms 1-2 to train TdP only.",
    )
    parser.add_argument(
        "--use-negative-herg-axiom",
        action="store_true",
        help="Add CiPA Axiom 4: !hERG_10uM -> !TdP_Risk (closes vacuous implication).",
    )
    parser.add_argument(
        "--mask-pic50-axiom",
        action="store_true",
        help=(
            "Restrict Axiom 3 pIC50-to-probability consistency to rows where "
            "mask_pchembl == 1 while keeping binary 1uM -> 10uM monotonicity on all rows."
        ),
    )
    parser.add_argument(
        "--run-tag",
        type=str,
        default="",
        help="Optional tag inserted in the run directory name (default: empty).",
    )
    parser.add_argument(
        "--task-weight-strategy",
        type=str,
        choices=["uniform", "inv_sqrt", "inv_freq", "sqrt"],
        default="uniform",
        help="Per-task loss weighting strategy (default: uniform).",
    )
    parser.add_argument(
        "--use-chemberta",
        action="store_true",
        help="Concatenate cached ChemBERTa embeddings (chemberta_emb.npy) if present.",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Training device (default: auto).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Root directory for run artifacts (default: results).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run deterministic 2048/512/512 row, 2-epoch smoke test on CPU/device.",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if int(args.epochs) <= 0:
        raise ValueError("epochs must be positive")
    if int(args.batch_size) <= 0:
        raise ValueError("batch_size must be positive")
    if float(args.lr) <= 0.0:
        raise ValueError("lr must be positive")
    if float(args.weight_decay) < 0.0:
        raise ValueError("weight_decay must be non-negative")
    if float(args.dropout) < 0.0 or float(args.dropout) >= 1.0:
        raise ValueError("dropout must be in [0, 1)")
    if any(int(dim) <= 0 for dim in args.hidden_dims):
        raise ValueError(f"hidden_dims must be positive, got {args.hidden_dims}")
    if float(args.lambda_logic) < 0.0:
        raise ValueError("lambda_logic must be non-negative")
    if float(args.lambda_reg) < 0.0:
        raise ValueError("lambda_reg must be non-negative")
    if not math.isfinite(float(args.axiom_slope)) or float(args.axiom_slope) <= 0.0:
        raise ValueError("axiom_slope must be positive and finite")
    weights = [float(weight) for weight in args.axiom_weights]
    if len(weights) != 3:
        raise ValueError("axiom_weights must have length 3 (axioms 1, 2, 3)")
    if any((not math.isfinite(weight)) or weight < 0.0 for weight in weights):
        raise ValueError("axiom_weights must be finite and non-negative")
    if sum(weights) <= 0.0:
        raise ValueError("axiom_weights must have a positive sum")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    _validate_args(args)
    if args.smoke_test:
        args.epochs = SMOKE_EPOCHS

    t_start = time.time()
    set_seed(args.seed)
    device = resolve_device(args.device)

    cfg, config_file, processed_dir, features_dir = load_config_paths(args.config)
    del cfg
    split = str(args.split)
    split_path = processed_dir / f"cardiosafe_{split}.parquet"
    if not split_path.is_file():
        raise FileNotFoundError(f"Processed split dataset not found: {split_path}")
    split_df = pd.read_parquet(split_path)
    if "fold" not in split_df.columns:
        raise KeyError(f"{split_path} has no 'fold' column")

    train_full = split_df.loc[split_df["fold"] == "train"].reset_index(drop=True)
    val_full = split_df.loc[split_df["fold"] == "val"].reset_index(drop=True)
    test_full = split_df.loc[split_df["fold"] == "test"].reset_index(drop=True)
    if train_full.empty or val_full.empty or test_full.empty:
        raise ValueError(
            "Train/val/test folds must all be non-empty: "
            f"train={len(train_full)}, val={len(val_full)}, test={len(test_full)}"
        )
    if args.smoke_test:
        train_positions = select_smoke_positions(
            train_full, "train", SMOKE_TRAIN_ROWS, args.seed
        )
        val_positions = select_smoke_positions(
            val_full, "val", SMOKE_VAL_ROWS, args.seed
        )
        test_positions = select_smoke_positions(
            test_full, "test", SMOKE_TEST_ROWS, args.seed
        )
        train_df = train_full.iloc[train_positions].reset_index(drop=True)
        val_df = val_full.iloc[val_positions].reset_index(drop=True)
        test_df = test_full.iloc[test_positions].reset_index(drop=True)
        test_row_idx = [int(value) for value in test_df["row_idx"].astype(np.int64).tolist()]
    else:
        train_df = train_full
        val_df = val_full
        test_df = test_full
        test_row_idx = None

    cache = load_feature_cache(features_dir)
    embeddings = (
        load_chemberta_embeddings(features_dir, int(cache.rdkit_desc.shape[0]))
        if args.use_chemberta
        else None
    )
    # Fit scaler strictly on the full train fold (never val/test/CiPA 28).
    scaler_mean, scaler_std = fit_descriptor_scaler(train_full, cache)

    train_features = make_feature_arrays(
        train_df,
        cache,
        scaler_mean,
        scaler_std,
        use_chemberta=bool(args.use_chemberta),
        embeddings=embeddings,
    )
    val_features = make_feature_arrays(
        val_df,
        cache,
        scaler_mean,
        scaler_std,
        use_chemberta=bool(args.use_chemberta),
        embeddings=embeddings,
    )
    if train_features.in_dim != val_features.in_dim:
        raise RuntimeError("Train and validation feature dimensions differ")
    in_dim = int(train_features.in_dim)

    binary_heads, regression_heads, _ = get_model_heads(args.model)
    is_ltn = args.model in ("baseline_herg_ltn", "cipa_ltn")
    train_dataset = _prepare_dataset(train_df, binary_heads, regression_heads, device)
    val_dataset = _prepare_dataset(val_df, binary_heads, regression_heads, device)

    binary_weights = compute_task_weights(
        train_df,
        [f"mask_{head}" for head in binary_heads],
        strategy=args.task_weight_strategy,
    ).to(device=device, dtype=torch.float32)
    regression_weights = compute_task_weights(
        train_df,
        [f"mask_{head}" for head in regression_heads],
        strategy=args.task_weight_strategy,
    ).to(device=device, dtype=torch.float32)

    model_kwargs: dict[str, Any] = {
        "hidden_dims": tuple(int(dim) for dim in args.hidden_dims),
        "dropout": float(args.dropout),
    }
    if args.model == "baseline_herg_ltn":
        model_kwargs["slope"] = float(args.axiom_slope)
    elif args.model == "cipa_ltn":
        model_kwargs["slope"] = float(args.axiom_slope)
        model_kwargs["axiom_weights"] = tuple(
            float(weight) for weight in args.axiom_weights
        )
        model_kwargs["detach_channels_for_tdp"] = bool(
            args.detach_channels_for_tdp
        )
        model_kwargs["use_negative_herg_axiom"] = bool(
            args.use_negative_herg_axiom
        )
        model_kwargs["mask_pic50_axiom"] = bool(args.mask_pic50_axiom)
    model = build_model(args.model, in_dim, **model_kwargs).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )

    output_root = Path(args.output_dir).expanduser()
    run_tag = str(args.run_tag)
    run_stem = (
        f"{args.model}_{run_tag}_{split}" if run_tag else f"{args.model}_{split}"
    )
    run_dir = output_root / f"{run_stem}_seed{args.seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[train] model={args.model} split={split} seed={args.seed} "
        f"device={device} in_dim={in_dim} "
        f"rows(train/val/test)={len(train_df)}/{len(val_df)}/{len(test_df)}"
    )

    history: list[dict[str, Any]] = []
    best_score = float("-inf")
    best_epoch = 0
    best_val_score = 0.0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, int(args.epochs) + 1):
        train_stats = _run_train_epoch(
            model,
            train_features,
            train_dataset,
            binary_weights,
            regression_weights,
            optimizer,
            device,
            batch_size=int(args.batch_size),
            seed=int(args.seed),
            epoch=epoch,
            lambda_logic=float(args.lambda_logic),
            lambda_reg=float(args.lambda_reg),
            is_ltn=is_ltn,
        )
        val_stats = _run_eval_epoch(
            model,
            val_features,
            val_dataset,
            binary_heads,
            binary_weights,
            regression_weights,
            device,
            batch_size=int(args.batch_size),
            lambda_logic=float(args.lambda_logic),
            lambda_reg=float(args.lambda_reg),
            is_ltn=is_ltn,
        )
        auroc_map = val_stats["auroc"]
        selection_score = _selection_score(args.model, auroc_map)
        score_value = (
            float(selection_score)
            if selection_score is not None and math.isfinite(float(selection_score))
            else float("-inf")
        )
        if epoch == 1 or score_value > best_score:
            best_score = score_value
            best_epoch = epoch
            best_val_score = (
                float(selection_score)
                if selection_score is not None
                and math.isfinite(float(selection_score))
                else 0.0
            )
            best_state = {
                key: value.detach().clone()
                for key, value in model.state_dict().items()
            }

        record: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "train_binary_loss": train_stats["binary_loss"],
            "train_regression_loss": train_stats["regression_loss"],
            "train_logic_loss": train_stats["logic_loss"],
            "val_loss": val_stats["loss"],
            "val_binary_loss": val_stats["binary_loss"],
            "val_regression_loss": val_stats["regression_loss"],
            "val_logic_loss": val_stats["logic_loss"],
            "train_logic_sat": train_stats["logic_sat"],
            "val_logic_sat": val_stats["logic_sat"],
            "val_auroc": auroc_map,
            "val_selection_score": selection_score,
        }
        for key, value in (train_stats["logic_sat"] or {}).items():
            record[f"train_{key}"] = value
        for key, value in (val_stats["logic_sat"] or {}).items():
            record[f"val_{key}"] = value
        history.append(sanitize_json(record))
        print(
            f"[train] epoch {epoch}/{args.epochs} "
            f"train_loss={train_stats['loss']:.4f} val_loss={val_stats['loss']:.4f} "
            f"val_selection_score={selection_score}"
        )

    if best_state is None:
        best_state = {
            key: value.detach().clone() for key, value in model.state_dict().items()
        }

    history_path = run_dir / "history.json"
    history_path.write_text(
        json.dumps(history, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    state_dict_cpu = {
        key: value.detach().cpu().clone() for key, value in best_state.items()
    }
    axiom_weights_value = [float(weight) for weight in args.axiom_weights]
    args_dict = vars(args).copy()
    args_dict["hidden_dims"] = [int(dim) for dim in args.hidden_dims]
    args_dict["epochs"] = int(args.epochs)
    args_dict["axiom_slope"] = float(args.axiom_slope)
    args_dict["axiom_weights"] = list(axiom_weights_value)
    args_dict["detach_channels_for_tdp"] = bool(args.detach_channels_for_tdp)
    args_dict["use_negative_herg_axiom"] = bool(args.use_negative_herg_axiom)
    args_dict["mask_pic50_axiom"] = bool(args.mask_pic50_axiom)
    args_dict["run_tag"] = run_tag
    checkpoint: dict[str, Any] = {
        "model_state_dict": state_dict_cpu,
        "model_name": str(args.model),
        "split": split,
        "seed": int(args.seed),
        "in_dim": in_dim,
        "hidden_dims": tuple(int(dim) for dim in args.hidden_dims),
        "dropout": float(args.dropout),
        "use_chemberta": bool(args.use_chemberta),
        "scaler_mean": scaler_mean.detach().cpu().to(dtype=torch.float32),
        "scaler_std": scaler_std.detach().cpu().to(dtype=torch.float32),
        "best_epoch": int(best_epoch),
        "best_val_score": float(best_val_score),
        "args": args_dict,
        "smoke_test": bool(args.smoke_test),
        "test_row_idx": test_row_idx,
        "axiom_slope": float(args.axiom_slope),
        "axiom_weights": list(axiom_weights_value),
        "detach_channels_for_tdp": bool(args.detach_channels_for_tdp),
        "use_negative_herg_axiom": bool(args.use_negative_herg_axiom),
        "mask_pic50_axiom": bool(args.mask_pic50_axiom),
        "run_tag": run_tag,
    }
    checkpoint_path = run_dir / "checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)

    # Automatically evaluate the saved best checkpoint via src/evaluate.py.
    from src.evaluate import evaluate_checkpoint as run_evaluation

    run_evaluation(
        checkpoint_path,
        tdp_threshold=0.5,
        output_dir=run_dir,
        config_path=config_file,
        device=device,
        batch_size=max(256, int(args.batch_size)),
    )
    elapsed = time.time() - t_start
    print(
        f"[train] Finished in {elapsed:.1f}s. Artifacts saved to {run_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
