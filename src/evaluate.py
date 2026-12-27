#!/usr/bin/env python3
"""Evaluation utilities and CLI for CiPA-LTN (Phase 4).

Provides reusable helpers for:
  * train-fold-only descriptor scaling (``fit_descriptor_scaler``);
  * batched model inference (``predict_model``);
  * masked per-channel test metrics (AUROC, AUPRC, Brier, RMSE, Pearson r);
  * held-out FDA CiPA 28 clinical evaluation (learned TdP head plus post-hoc
    ``biophysical_risk`` baseline) and the 6-drug case study;
  * multi-run multi-seed aggregation into ``summary_table.csv`` / ``.md``
    grouped by ``(model, run_tag, split)``.

CLI examples:
    python src/evaluate.py --checkpoint results/cipa_ltn_tan70_seed42/checkpoint.pt
    python src/evaluate.py --results-dir results
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import featurize  # noqa: E402
from src.models.architectures import (  # noqa: E402
    BINARY_HEADS,
    REGRESSION_HEADS,
    build_model,
)

CASE_STUDY_DRUGS: tuple[str, ...] = (
    "verapamil",
    "ranolazine",
    "dofetilide",
    "sotalol",
    "quinidine",
    "mexiletine",
)
CASE_STUDY_COLUMNS: tuple[str, ...] = (
    "drug_name",
    "tdp_risk",
    "herg_blocker_10um",
    "herg_blocker_1um",
    "nav15_blocker",
    "cav12_blocker",
    "herg_pchembl",
    "nav15_pchembl",
    "cav12_pchembl",
    "tdp_risk_prob",
    "biophysical_risk",
)
CIPA28_PREDICTION_COLUMNS: tuple[str, ...] = CASE_STUDY_COLUMNS + (
    "predicted_tdp_positive",
)
CLINICAL_METRIC_KEYS: tuple[str, ...] = (
    "tdp_fpr_low_risk",
    "binary_macro_f1_high_vs_low",
    "binary_macro_f1_elevated_vs_low",
    "auroc_high_vs_low",
    "auroc_elevated_vs_low",
)
BIOPHYSICAL_METRIC_KEYS: tuple[str, ...] = tuple(
    f"bio_{key}" for key in CLINICAL_METRIC_KEYS
)
BINARY_METRIC_KEYS: tuple[str, ...] = ("auroc", "auprc", "brier")
REGRESSION_METRIC_KEYS: tuple[str, ...] = ("rmse", "pearson_r")
HERG_MODEL_NAMES = ("baseline_herg_mlp", "baseline_herg_ltn")
MULTITASK_MODEL_NAMES = ("baseline_multitask", "cipa_ltn")
MODEL_NAMES = HERG_MODEL_NAMES + MULTITASK_MODEL_NAMES


# ---------------------------------------------------------------------------
# Config, device, and feature helpers
# ---------------------------------------------------------------------------


def load_config_paths(
    config_path: str | Path = "configs/default.yaml",
) -> tuple[dict[str, Any], Path, Path, Path]:
    """Load YAML config and return ``(cfg, config_file, processed_dir, features_dir)``."""
    path = Path(config_path).expanduser()
    candidates = [path] if path.is_absolute() else [path, PROJECT_ROOT / path]
    config_file = next((candidate for candidate in candidates if candidate.exists()), None)
    if config_file is None:
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_file, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict) or "data" not in cfg:
        raise ValueError(f"Invalid config file: {config_file}")
    raw_processed = Path(
        str(cfg["data"].get("processed_dir", "data/processed"))
    ).expanduser()
    processed_dir = (
        raw_processed if raw_processed.is_absolute() else PROJECT_ROOT / raw_processed
    )
    processed_dir = processed_dir.resolve()
    features_dir = processed_dir / "features"
    return cfg, config_file.resolve(), processed_dir, features_dir


def resolve_device(device: str | torch.device = "auto") -> torch.device:
    """Resolve ``auto``/``cpu``/``cuda``/``mps`` to a concrete torch device."""
    if isinstance(device, torch.device):
        return device
    name = str(device).strip().lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but CUDA is not available")
        return torch.device("cuda")
    if name == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise RuntimeError("MPS device requested but MPS is not available")
        return torch.device("mps")
    raise ValueError(f"Unknown device {device!r}; expected auto, cpu, cuda, or mps")


def get_model_heads(
    model_name: str,
) -> tuple[tuple[str, ...], tuple[str, ...], bool]:
    """Return ``(binary_heads, regression_heads, has_tdp_head)`` for a model."""
    key = str(model_name).strip().lower()
    if key in HERG_MODEL_NAMES:
        return tuple(BINARY_HEADS[:2]), tuple(REGRESSION_HEADS[:1]), False
    if key in MULTITASK_MODEL_NAMES:
        return tuple(BINARY_HEADS), tuple(REGRESSION_HEADS), True
    raise ValueError(
        f"Unknown model_name {model_name!r}; expected one of {sorted(MODEL_NAMES)}"
    )


def load_feature_cache(features_dir: str | Path) -> featurize.FeatureCache:
    """Load the cached Morgan/RDKit feature index with a helpful error message."""
    features_dir = Path(features_dir)
    try:
        return featurize.load_feature_cache(features_dir)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"{exc}. Run: python src/data/featurize.py --config configs/default.yaml"
        ) from exc


def load_chemberta_embeddings(
    features_dir: str | Path,
    n_rows: int,
) -> np.ndarray:
    """Load and validate ``chemberta_emb.npy`` (shape ``(N, D)``)."""
    path = Path(features_dir) / "chemberta_emb.npy"
    if not path.exists():
        raise FileNotFoundError(
            f"ChemBERTa embeddings requested but not found: {path}. "
            "Run: python src/data/featurize.py --config configs/default.yaml "
            "--embeddings chemberta"
        )
    emb = np.load(path)
    if emb.ndim != 2 or int(emb.shape[0]) != int(n_rows) or int(emb.shape[1]) <= 0:
        raise ValueError(
            f"chemberta_emb.npy must have shape ({n_rows}, D) with D > 0, "
            f"got {emb.shape}"
        )
    emb = np.asarray(emb, dtype=np.float32)
    return np.nan_to_num(emb, copy=True, nan=0.0, posinf=0.0, neginf=0.0)


def _cache_indices(
    df: pd.DataFrame,
    cache: featurize.FeatureCache,
) -> np.ndarray:
    if "smiles" not in df.columns:
        raise KeyError("DataFrame must have a 'smiles' column")
    smiles_values = df["smiles"].astype(str).tolist()
    missing = sorted({s for s in smiles_values if s not in cache.smiles_to_idx})
    if missing:
        raise KeyError(
            f"{len(missing)} SMILES are missing from the feature cache "
            f"(examples: {missing[:5]})"
        )
    return np.fromiter(
        (cache.smiles_to_idx[s] for s in smiles_values),
        dtype=np.int64,
        count=len(smiles_values),
    )


def fit_descriptor_scaler(
    train_df: pd.DataFrame,
    cache: featurize.FeatureCache,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit mean/std on the 20 raw RDKit descriptors of the train fold only.

    Returns float32 tensors of shape ``(20,)``. Zero-variance (or near-zero)
    columns get ``std = 1.0`` as a guard.
    """
    idx = _cache_indices(train_df, cache)
    if idx.size == 0:
        raise ValueError("Cannot fit descriptor scaler on an empty training set")
    raw = np.asarray(cache.rdkit_desc[idx], dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 20:
        raise ValueError(f"Expected 20 RDKit descriptors, got shape {raw.shape}")
    if not np.isfinite(raw).all():
        raise ValueError("Raw RDKit descriptors contain non-finite values")
    mean = raw.mean(axis=0, dtype=np.float64)
    std = raw.std(axis=0, ddof=0, dtype=np.float64)
    std = np.where((~np.isfinite(std)) | (std <= 1e-8), 1.0, std)
    return (
        torch.tensor(mean, dtype=torch.float32),
        torch.tensor(std, dtype=torch.float32),
    )


def _scaler_to_numpy(value: Any, name: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        arr = value.detach().cpu().to(dtype=torch.float32).numpy()
    else:
        arr = np.asarray(value, dtype=np.float32)
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    if arr.shape != (20,):
        raise ValueError(f"{name} must have shape (20,), got {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


def scale_descriptors(
    raw_desc: np.ndarray,
    scaler_mean: Any,
    scaler_std: Any,
) -> np.ndarray:
    """Apply a fitted train-fold scaler to raw RDKit descriptors."""
    mean = _scaler_to_numpy(scaler_mean, "scaler_mean")
    std = _scaler_to_numpy(scaler_std, "scaler_std")
    if np.any(std <= 0.0):
        raise ValueError("scaler_std must be strictly positive")
    raw = np.asarray(raw_desc, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != 20:
        raise ValueError(f"raw_desc must have shape (N, 20), got {raw.shape}")
    return ((raw - mean.reshape(1, 20)) / std.reshape(1, 20)).astype(
        np.float32, copy=False
    )


@dataclass
class FeatureArrays:
    """Row-aligned features stored compactly for memory-efficient batching."""

    morgan: np.ndarray  # uint8 (N, 2048)
    descriptors: np.ndarray  # float32 (N, 20) already scaled
    embeddings: np.ndarray | None = None  # optional float32 (N, D)

    def __post_init__(self) -> None:
        self.morgan = np.asarray(self.morgan, dtype=np.uint8)
        self.descriptors = np.asarray(self.descriptors, dtype=np.float32)
        if self.morgan.ndim != 2 or self.descriptors.ndim != 2:
            raise ValueError("morgan and descriptors must be 2-D arrays")
        if self.morgan.shape[0] != self.descriptors.shape[0]:
            raise ValueError(
                "morgan and descriptors row counts differ: "
                f"{self.morgan.shape[0]} vs {self.descriptors.shape[0]}"
            )
        if self.descriptors.shape[1] != 20:
            raise ValueError(
                f"Expected 20 scaled descriptors, got {self.descriptors.shape[1]}"
            )
        if self.embeddings is not None:
            self.embeddings = np.asarray(self.embeddings, dtype=np.float32)
            if (
                self.embeddings.ndim != 2
                or self.embeddings.shape[0] != self.morgan.shape[0]
            ):
                raise ValueError(
                    "embeddings must be 2-D with the same row count as morgan, "
                    f"got {self.embeddings.shape}"
                )

    @property
    def n_rows(self) -> int:
        return int(self.morgan.shape[0])

    @property
    def in_dim(self) -> int:
        emb_dim = 0 if self.embeddings is None else int(self.embeddings.shape[1])
        return int(self.morgan.shape[1]) + int(self.descriptors.shape[1]) + emb_dim

    def batch(self, indices: Sequence[int] | np.ndarray, device: torch.device) -> torch.Tensor:
        idx = np.asarray(indices, dtype=np.int64)
        if idx.ndim != 1:
            raise ValueError(f"indices must be 1-D, got shape {idx.shape}")
        if idx.size == 0:
            return torch.empty((0, self.in_dim), dtype=torch.float32, device=device)
        parts = [
            torch.from_numpy(
                np.ascontiguousarray(self.morgan[idx], dtype=np.float32)
            ),
            torch.from_numpy(
                np.ascontiguousarray(self.descriptors[idx], dtype=np.float32)
            ),
        ]
        if self.embeddings is not None:
            parts.append(
                torch.from_numpy(
                    np.ascontiguousarray(self.embeddings[idx], dtype=np.float32)
                )
            )
        return torch.cat(parts, dim=1).to(device=device, dtype=torch.float32)


def make_feature_arrays(
    df: pd.DataFrame,
    cache: featurize.FeatureCache,
    scaler_mean: Any,
    scaler_std: Any,
    use_chemberta: bool = False,
    embeddings: np.ndarray | None = None,
) -> FeatureArrays:
    """Build compact feature arrays for ``df`` using saved train-fold scaling."""
    if "smiles" not in df.columns:
        raise KeyError("DataFrame must have a 'smiles' column")
    split_feats = featurize.get_split_features(df, cache, unpack_fp=True)
    morgan = np.asarray(split_feats.morgan, dtype=np.uint8)
    scaled = scale_descriptors(split_feats.rdkit_desc, scaler_mean, scaler_std)
    emb_rows: np.ndarray | None = None
    if use_chemberta:
        if embeddings is None:
            raise ValueError("use_chemberta=True requires embeddings")
        emb_rows = np.asarray(embeddings[split_feats.feat_idx], dtype=np.float32)
        if emb_rows.shape[0] != len(df):
            raise ValueError(
                f"Embedding rows {emb_rows.shape[0]} != DataFrame rows {len(df)}"
            )
    return FeatureArrays(morgan=morgan, descriptors=scaled, embeddings=emb_rows)


# ---------------------------------------------------------------------------
# Metric primitives (no scikit-learn dependency)
# ---------------------------------------------------------------------------


def _finite_mask(y_true: Any, y_score: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=np.float64).ravel()
    scores = np.asarray(y_score, dtype=np.float64).ravel()
    if y.shape != scores.shape:
        raise ValueError(
            f"y_true shape {y.shape} differs from y_score shape {scores.shape}"
        )
    mask = np.isfinite(y) & np.isfinite(scores)
    return y, scores, mask


def compute_auroc(y_true: Any, y_score: Any) -> float | None:
    """Rank-based AUROC with tie handling; ``None`` for single-class/empty data."""
    y, scores, mask = _finite_mask(y_true, y_score)
    y = y[mask]
    scores = scores[mask]
    if y.size == 0:
        return None
    pos = y > 0.5
    neg = ~pos
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    i = 0
    n = scores.size
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    auc = (ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(np.clip(auc, 0.0, 1.0))


def compute_auprc(y_true: Any, y_score: Any) -> float | None:
    """Step-wise average precision (AUPRC); ``None`` for single-class/empty data."""
    y, scores, mask = _finite_mask(y_true, y_score)
    y = y[mask]
    scores = scores[mask]
    if y.size == 0:
        return None
    is_pos = y > 0.5
    total_pos = int(is_pos.sum())
    total_neg = int((~is_pos).sum())
    if total_pos == 0 or total_neg == 0:
        return None

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_pos = is_pos[order]
    tp = 0
    fp = 0
    prev_recall = 0.0
    average_precision = 0.0
    i = 0
    n = scores.size
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        group_pos = int(sorted_pos[i:j].sum())
        group_size = j - i
        tp += group_pos
        fp += group_size - group_pos
        recall = tp / float(total_pos)
        precision = tp / float(tp + fp)
        average_precision += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
        if tp == total_pos:
            break
    return float(np.clip(average_precision, 0.0, 1.0))


def compute_brier(y_true: Any, y_score: Any) -> float | None:
    """Brier score (mean squared probability error); ``None`` if empty."""
    y, scores, mask = _finite_mask(y_true, y_score)
    if not mask.any():
        return None
    return float(np.mean((scores[mask] - y[mask]) ** 2))


def compute_binary_metrics(y_true: Any, y_prob: Any) -> dict[str, float | None]:
    """Return masked binary metrics ``auroc``, ``auprc``, and ``brier``."""
    y, scores, mask = _finite_mask(y_true, y_prob)
    y_valid = y[mask]
    p_valid = scores[mask]
    return {
        "auroc": compute_auroc(y_valid, p_valid),
        "auprc": compute_auprc(y_valid, p_valid),
        "brier": compute_brier(y_valid, p_valid),
    }


def compute_regression_metrics(
    y_true: Any,
    y_pred: Any,
) -> dict[str, float | None]:
    """Return ``rmse`` and ``pearson_r`` with graceful small/constant guards.

    RMSE is returned whenever at least one valid row exists. ``pearson_r`` is
    ``None`` when fewer than 2 valid rows exist or either target/prediction is
    constant; both values are ``None`` when no valid rows exist.
    """
    y, pred, mask = _finite_mask(y_true, y_pred)
    y_valid = y[mask]
    pred_valid = pred[mask]
    n = int(y_valid.size)
    if n == 0:
        return {"rmse": None, "pearson_r": None}
    rmse = float(np.sqrt(np.mean((pred_valid - y_valid) ** 2)))
    if n < 2:
        return {"rmse": rmse, "pearson_r": None}
    y_std = float(np.std(y_valid))
    p_std = float(np.std(pred_valid))
    if y_std <= 1e-12 or p_std <= 1e-12:
        return {"rmse": rmse, "pearson_r": None}
    denom = float(
        np.sqrt(np.sum((y_valid - y_valid.mean()) ** 2))
        * np.sqrt(np.sum((pred_valid - pred_valid.mean()) ** 2))
    )
    if denom <= 0.0 or not np.isfinite(denom):
        return {"rmse": rmse, "pearson_r": None}
    pearson = float(
        np.sum((y_valid - y_valid.mean()) * (pred_valid - pred_valid.mean()))
        / denom
    )
    if not np.isfinite(pearson):
        pearson_r: float | None = None
    else:
        pearson_r = float(np.clip(pearson, -1.0, 1.0))
    return {"rmse": rmse, "pearson_r": pearson_r}


def compute_macro_f1_binary(y_true: Any, y_pred: Any) -> float | None:
    """Macro-F1 over binary labels 0 and 1; ``None`` for empty input."""
    y = np.asarray(y_true).astype(int).ravel()
    pred = np.asarray(y_pred).astype(int).ravel()
    if y.shape != pred.shape:
        raise ValueError(
            f"y_true shape {y.shape} differs from y_pred shape {pred.shape}"
        )
    if y.size == 0:
        return None

    def _f1(label: int) -> float:
        tp = int(np.sum((y == label) & (pred == label)))
        fp = int(np.sum((y != label) & (pred == label)))
        fn = int(np.sum((y == label) & (pred != label)))
        denom = 2 * tp + fp + fn
        return 0.0 if denom == 0 else (2.0 * tp) / float(denom)

    return float(0.5 * (_f1(0) + _f1(1)))


# ---------------------------------------------------------------------------
# Model inference and CiPA 28 clinical evaluation
# ---------------------------------------------------------------------------


def predict_model(
    model: torch.nn.Module,
    features: FeatureArrays,
    device: str | torch.device = "auto",
    batch_size: int = 512,
) -> dict[str, np.ndarray]:
    """Run batched inference and return concatenated NumPy output arrays."""
    if int(batch_size) <= 0:
        raise ValueError("batch_size must be positive")
    if features.n_rows == 0:
        raise ValueError("Cannot predict on zero rows")
    resolved_device = resolve_device(device)
    model = model.to(resolved_device)
    model.eval()
    collected: dict[str, list[np.ndarray]] = {}
    with torch.no_grad():
        for start in range(0, features.n_rows, int(batch_size)):
            stop = min(start + int(batch_size), features.n_rows)
            idx = np.arange(start, stop, dtype=np.int64)
            batch = features.batch(idx, resolved_device)
            outputs = model(batch)
            for key, value in outputs.items():
                if not torch.is_tensor(value):
                    continue
                collected.setdefault(key, []).append(
                    value.detach().cpu().to(dtype=torch.float32).numpy()
                )
    result = {
        key: np.concatenate(chunks, axis=0)
        for key, chunks in collected.items()
    }
    for key in ("tdp_risk_prob", "tdp_risk_logit"):
        if key in result:
            result[key] = result[key].reshape(-1)
    return result


def _load_checkpoint(path: str | Path) -> dict[str, Any]:
    checkpoint_path = Path(path).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
    except TypeError:  # pragma: no cover - older torch compatibility
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Checkpoint must be a dict, got {type(checkpoint).__name__}")
    return checkpoint


def _checkpoint_meta(checkpoint: dict[str, Any], key: str, default: Any) -> Any:
    """Read top-level checkpoint metadata, falling back to ``checkpoint['args']``."""
    if key in checkpoint:
        return checkpoint[key]
    args_meta = checkpoint.get("args")
    if isinstance(args_meta, dict) and key in args_meta:
        return args_meta[key]
    return default


def load_trained_model(
    checkpoint: dict[str, Any],
    device: str | torch.device = "auto",
) -> torch.nn.Module:
    """Instantiate the model from checkpoint metadata and load its state dict."""
    required = {"model_state_dict", "model_name", "in_dim"}
    missing = sorted(required - set(checkpoint))
    if missing:
        raise ValueError(f"Checkpoint is missing required keys: {missing}")
    model_name = str(checkpoint["model_name"])
    in_dim = int(checkpoint["in_dim"])
    hidden_dims = checkpoint.get("hidden_dims", (512, 256))
    if isinstance(hidden_dims, int):
        hidden_dims = (hidden_dims,)
    hidden_dims = tuple(int(h) for h in hidden_dims)
    dropout = float(checkpoint.get("dropout", 0.2))

    model_kwargs: dict[str, Any] = {
        "hidden_dims": hidden_dims,
        "dropout": dropout,
    }
    model_key = model_name.strip().lower()
    if model_key in ("baseline_herg_ltn", "cipa_ltn"):
        # Old v1 checkpoints lack these keys; fall back to the v1 defaults.
        model_kwargs["slope"] = float(
            _checkpoint_meta(checkpoint, "axiom_slope", 1.0)
        )
    if model_key == "cipa_ltn":
        weights = _checkpoint_meta(checkpoint, "axiom_weights", None)
        if weights is not None:
            weights = tuple(float(weight) for weight in weights)
        model_kwargs["axiom_weights"] = weights
        model_kwargs["detach_channels_for_tdp"] = bool(
            _checkpoint_meta(checkpoint, "detach_channels_for_tdp", False)
        )
        model_kwargs["use_negative_herg_axiom"] = bool(
            _checkpoint_meta(checkpoint, "use_negative_herg_axiom", False)
        )
        model_kwargs["mask_pic50_axiom"] = bool(
            _checkpoint_meta(checkpoint, "mask_pic50_axiom", False)
        )
    model = build_model(model_name, in_dim, **model_kwargs)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(resolve_device(device))
    model.eval()
    return model


def _target_and_mask(
    df: pd.DataFrame,
    column: str,
) -> tuple[np.ndarray, np.ndarray]:
    if column not in df.columns:
        raise KeyError(f"Dataset is missing target column: {column}")
    mask_col = f"mask_{column}"
    values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=np.float64)
    if mask_col in df.columns:
        mask = df[mask_col].fillna(False).to_numpy(dtype=bool)
    else:
        mask = np.isfinite(values)
    return values, mask & np.isfinite(values)


def _select_test_rows(
    split_df: pd.DataFrame,
    checkpoint: dict[str, Any],
) -> pd.DataFrame:
    test_df = split_df.loc[split_df["fold"].astype(str) == "test"].reset_index(drop=True)
    if len(test_df) == 0:
        raise ValueError("No rows with fold == 'test' in the split dataset")
    if bool(checkpoint.get("smoke_test", False)):
        stored = checkpoint.get("test_row_idx")
        if stored is not None:
            if isinstance(stored, torch.Tensor):
                stored = stored.detach().cpu().tolist()
            stored_list = [int(v) for v in list(stored)]
            if stored_list:
                row_to_pos = {
                    int(row_id): pos
                    for pos, row_id in enumerate(
                        test_df["row_idx"].astype(np.int64).tolist()
                    )
                }
                positions = [
                    row_to_pos[row_id]
                    for row_id in stored_list
                    if row_id in row_to_pos
                ]
                if positions:
                    test_df = test_df.iloc[positions].reset_index(drop=True)
    return test_df


def build_cipa28_prediction_table(
    cipa_df: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    binary_heads: Sequence[str],
    regression_heads: Sequence[str],
    has_tdp_head: bool,
    threshold: float = 0.5,
) -> pd.DataFrame:
    """Assemble the 28-row prediction table with canonical channel columns."""
    out = pd.DataFrame(
        {
            "drug_name": cipa_df["drug_name"].astype(str).to_numpy(),
            "tdp_risk": cipa_df["tdp_risk"].astype(str).str.lower().to_numpy(),
        }
    )
    probs = np.asarray(predictions.get("binary_probs"), dtype=np.float64)
    pic50 = np.asarray(predictions.get("pic50_preds"), dtype=np.float64)
    if probs.ndim != 2 or probs.shape[0] != len(out):
        raise ValueError(
            f"binary_probs must have shape ({len(out)}, C), got {probs.shape}"
        )
    if pic50.ndim != 2 or pic50.shape[0] != len(out):
        raise ValueError(
            f"pic50_preds must have shape ({len(out)}, R), got {pic50.shape}"
        )
    binary_heads = tuple(binary_heads)
    regression_heads = tuple(regression_heads)

    for head in BINARY_HEADS:
        if head in binary_heads:
            out[head] = probs[:, binary_heads.index(head)].astype(np.float64)
        else:
            out[head] = np.nan
    for head in REGRESSION_HEADS:
        if head in regression_heads:
            out[head] = pic50[:, regression_heads.index(head)].astype(np.float64)
        else:
            out[head] = np.nan

    if has_tdp_head:
        tdp_prob = np.asarray(predictions.get("tdp_risk_prob"), dtype=np.float64)
        if tdp_prob.ndim == 2 and tdp_prob.shape[1] == 1:
            tdp_prob = tdp_prob[:, 0]
        if tdp_prob.shape != (len(out),):
            raise ValueError(
                f"tdp_risk_prob must have shape ({len(out)},), got {tdp_prob.shape}"
            )
        out["tdp_risk_prob"] = tdp_prob
    else:
        # hERG-only models: use hERG 10 uM block probability as the proxy TdP flag.
        out["tdp_risk_prob"] = out["herg_blocker_10um"].to_numpy(dtype=np.float64)

    if has_tdp_head:
        from src.logic.cipa_axioms import compute_biophysical_tdp_risk

        bio = compute_biophysical_tdp_risk(
            torch.as_tensor(out["herg_blocker_10um"].to_numpy(dtype=np.float32)),
            torch.as_tensor(out["nav15_blocker"].to_numpy(dtype=np.float32)),
            torch.as_tensor(out["cav12_blocker"].to_numpy(dtype=np.float32)),
        )
        if isinstance(bio, torch.Tensor):
            out["biophysical_risk"] = bio.detach().cpu().to(torch.float32).numpy()
        else:
            out["biophysical_risk"] = np.full(len(out), float(bio), dtype=np.float64)
    else:
        out["biophysical_risk"] = np.nan

    out["predicted_tdp_positive"] = (
        out["tdp_risk_prob"].to_numpy(dtype=np.float64) >= float(threshold)
    ).astype(int)
    return out.loc[:, list(CIPA28_PREDICTION_COLUMNS)].reset_index(drop=True)


def compute_cipa28_clinical_metrics(
    prediction_df: pd.DataFrame,
    threshold: float = 0.5,
) -> dict[str, float | None]:
    """Compute CiPA 28 TdP FPR, macro-F1s, and AUROCs at ``threshold``."""
    if "tdp_risk" not in prediction_df.columns or "tdp_risk_prob" not in prediction_df.columns:
        raise KeyError("prediction_df must contain 'tdp_risk' and 'tdp_risk_prob'")
    risk = prediction_df["tdp_risk"].astype(str).str.strip().str.lower().to_numpy()
    prob = pd.to_numeric(
        prediction_df["tdp_risk_prob"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    positive = np.isfinite(prob) & (prob >= float(threshold))

    low_mask = risk == "low"
    tdp_fpr_low_risk: float | None = (
        float(np.mean(positive[low_mask])) if bool(low_mask.any()) else None
    )

    high_low_mask = np.isin(risk, ["high", "low"])
    y_high_low = (risk[high_low_mask] == "high").astype(int)
    pred_high_low = positive[high_low_mask].astype(int)
    f1_high_low = compute_macro_f1_binary(y_high_low, pred_high_low)
    auroc_high_low = compute_auroc(y_high_low, prob[high_low_mask])

    elevated_low_mask = np.isin(risk, ["high", "intermediate", "low"])
    y_elevated_low = np.isin(risk[elevated_low_mask], ["high", "intermediate"]).astype(int)
    pred_elevated_low = positive[elevated_low_mask].astype(int)
    f1_elevated_low = compute_macro_f1_binary(y_elevated_low, pred_elevated_low)
    auroc_elevated_low = compute_auroc(y_elevated_low, prob[elevated_low_mask])

    return {
        "tdp_fpr_low_risk": tdp_fpr_low_risk,
        "binary_macro_f1_high_vs_low": f1_high_low,
        "binary_macro_f1_elevated_vs_low": f1_elevated_low,
        "auroc_high_vs_low": auroc_high_low,
        "auroc_elevated_vs_low": auroc_elevated_low,
    }


def build_case_study(prediction_df: pd.DataFrame) -> pd.DataFrame:
    """Select the six required case-study drugs in the documented column order."""
    lookup = prediction_df.drop_duplicates(subset=["drug_name"]).set_index("drug_name")
    missing = [drug for drug in CASE_STUDY_DRUGS if drug not in lookup.index]
    if missing:
        raise KeyError(f"CiPA 28 predictions missing case-study drugs: {missing}")
    case = lookup.loc[list(CASE_STUDY_DRUGS)].reset_index()
    return case.loc[:, list(CASE_STUDY_COLUMNS)].reset_index(drop=True)


def _format_md_value(value: Any) -> str:
    if value is None:
        return "NaN"
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if not math.isfinite(number):
            return "NaN"
        return f"{number:.4f}"
    try:
        if bool(pd.isna(value)):
            return "NaN"
    except (TypeError, ValueError):
        pass
    return str(value).replace("|", "\\|").replace("\n", " ")


def dataframe_to_markdown(
    df: pd.DataFrame,
    columns: Sequence[str] | None = None,
) -> str:
    """Render a DataFrame as a GitHub-style Markdown table without tabulate."""
    selected = list(columns) if columns is not None else list(df.columns)
    header = "| " + " | ".join(str(col) for col in selected) + " |"
    separator = "| " + " | ".join("---" for _ in selected) + " |"
    lines = [header, separator]
    for row in df.loc[:, selected].itertuples(index=False, name=None):
        lines.append(
            "| " + " | ".join(_format_md_value(value) for value in row) + " |"
        )
    return "\n".join(lines) + "\n"


def case_study_markdown(
    case_df: pd.DataFrame,
    model_name: str | None = None,
    split: str | None = None,
    threshold: float | None = None,
) -> str:
    """Render the 6-drug case study Markdown report."""
    lines: list[str] = []
    title = "CiPA 28 Case Study"
    if model_name is not None:
        title += f": {model_name}"
    if split is not None:
        title += f" ({split})"
    lines.append(f"# {title}")
    if threshold is not None:
        lines.append("")
        lines.append(f"TdP positivity threshold: {float(threshold):.2f}")
    lines.append("")
    lines.append(dataframe_to_markdown(case_df, list(CASE_STUDY_COLUMNS)).rstrip())
    return "\n".join(lines) + "\n"


def sanitize_json(value: Any) -> Any:
    """Recursively convert NumPy/Torch values and non-finite floats to JSON-safe data."""
    if isinstance(value, dict):
        return {str(key): sanitize_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_json(item) for item in value]
    if isinstance(value, torch.Tensor):
        if value.ndim == 0:
            return sanitize_json(value.detach().cpu().item())
        return sanitize_json(value.detach().cpu().tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if value is None:
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    *,
    tdp_threshold: float = 0.5,
    output_dir: str | Path | None = None,
    config_path: str | Path = "configs/default.yaml",
    device: str | torch.device = "auto",
    batch_size: int = 512,
) -> dict[str, Any]:
    """Evaluate one saved checkpoint and write metrics + clinical artifacts.

    Writes ``metrics.json``, ``cipa28_predictions.csv``, ``case_study.csv``,
    and ``case_study.md`` into ``output_dir`` (default: checkpoint directory).
    """
    threshold = float(tdp_threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"tdp_threshold must be in [0, 1], got {tdp_threshold}")
    checkpoint_path = Path(checkpoint_path).expanduser()
    checkpoint = _load_checkpoint(checkpoint_path)
    required = {
        "model_name",
        "split",
        "in_dim",
        "scaler_mean",
        "scaler_std",
        "model_state_dict",
    }
    missing = sorted(required - set(checkpoint))
    if missing:
        raise ValueError(f"Checkpoint is missing required keys: {missing}")

    model_name = str(checkpoint["model_name"])
    split = str(checkpoint["split"])
    seed = int(checkpoint.get("seed", 0))
    binary_heads, regression_heads, has_tdp_head = get_model_heads(model_name)
    _, _, processed_dir, features_dir = load_config_paths(config_path)
    cache = load_feature_cache(features_dir)

    scaler_mean = checkpoint["scaler_mean"]
    scaler_std = checkpoint["scaler_std"]
    # Validate scaler shape/finiteness up front and enforce positive std.
    std_value = _scaler_to_numpy(scaler_std, "scaler_std")
    if np.any(std_value <= 0.0):
        raise ValueError("Checkpoint scaler_std must be strictly positive")
    _scaler_to_numpy(scaler_mean, "scaler_mean")

    use_chemberta = bool(checkpoint.get("use_chemberta", False))
    embeddings = (
        load_chemberta_embeddings(features_dir, int(cache.rdkit_desc.shape[0]))
        if use_chemberta
        else None
    )

    split_path = processed_dir / f"cardiosafe_{split}.parquet"
    if not split_path.is_file():
        raise FileNotFoundError(f"Processed split dataset not found: {split_path}")
    split_df = pd.read_parquet(split_path)
    test_df = _select_test_rows(split_df, checkpoint)

    resolved_device = resolve_device(device)
    model = load_trained_model(checkpoint, resolved_device)
    expected_in_dim = int(checkpoint["in_dim"])

    test_features = make_feature_arrays(
        test_df,
        cache,
        scaler_mean,
        scaler_std,
        use_chemberta=use_chemberta,
        embeddings=embeddings,
    )
    if test_features.in_dim != expected_in_dim:
        raise ValueError(
            f"Feature dimension mismatch: checkpoint in_dim={expected_in_dim}, "
            f"built features in_dim={test_features.in_dim}"
        )
    test_predictions = predict_model(
        model, test_features, resolved_device, batch_size=batch_size
    )
    test_probs = np.asarray(test_predictions["binary_probs"], dtype=np.float64)
    test_pic50 = np.asarray(test_predictions["pic50_preds"], dtype=np.float64)
    if test_probs.shape != (len(test_df), len(binary_heads)):
        raise ValueError(
            f"binary_probs shape {test_probs.shape} does not match "
            f"({len(test_df)}, {len(binary_heads)})"
        )
    if test_pic50.shape != (len(test_df), len(regression_heads)):
        raise ValueError(
            f"pic50_preds shape {test_pic50.shape} does not match "
            f"({len(test_df)}, {len(regression_heads)})"
        )

    test_binary_metrics: dict[str, dict[str, float | None]] = {}
    for index, head in enumerate(binary_heads):
        targets, mask = _target_and_mask(test_df, head)
        metrics = compute_binary_metrics(
            targets[mask], test_probs[mask, index]
        )
        test_binary_metrics[head] = metrics

    test_regression_metrics: dict[str, dict[str, float | None]] = {}
    for index, head in enumerate(regression_heads):
        targets, mask = _target_and_mask(test_df, head)
        metrics = compute_regression_metrics(
            targets[mask], test_pic50[mask, index]
        )
        test_regression_metrics[head] = metrics

    cipa_path = processed_dir / "cipa28.parquet"
    if not cipa_path.is_file():
        raise FileNotFoundError(f"CiPA 28 dataset not found: {cipa_path}")
    cipa_df = pd.read_parquet(cipa_path)
    cipa_features = make_feature_arrays(
        cipa_df,
        cache,
        scaler_mean,
        scaler_std,
        use_chemberta=use_chemberta,
        embeddings=embeddings,
    )
    if cipa_features.in_dim != expected_in_dim:
        raise ValueError(
            f"CiPA 28 feature dimension {cipa_features.in_dim} != in_dim {expected_in_dim}"
        )
    cipa_predictions_raw = predict_model(
        model, cipa_features, resolved_device, batch_size=batch_size
    )
    cipa_predictions = build_cipa28_prediction_table(
        cipa_df,
        cipa_predictions_raw,
        binary_heads,
        regression_heads,
        has_tdp_head,
        threshold=threshold,
    )
    cipa_metrics = compute_cipa28_clinical_metrics(
        cipa_predictions, threshold=threshold
    )
    biophysical_metrics: dict[str, float | None] | None = None
    if has_tdp_head:
        biophysical_frame = cipa_predictions.loc[
            :, ["tdp_risk", "tdp_risk_prob"]
        ].copy()
        biophysical_frame["tdp_risk_prob"] = pd.to_numeric(
            cipa_predictions["biophysical_risk"], errors="coerce"
        ).to_numpy(dtype=np.float64)
        raw_bio = compute_cipa28_clinical_metrics(
            biophysical_frame, threshold=threshold
        )
        biophysical_metrics = {
            f"bio_{key}": raw_bio[key] for key in CLINICAL_METRIC_KEYS
        }
    case_study = build_case_study(cipa_predictions)

    out_dir = (
        Path(output_dir).expanduser()
        if output_dir is not None
        else checkpoint_path.parent
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    cipa_predictions.to_csv(
        out_dir / "cipa28_predictions.csv", index=False, na_rep="NaN"
    )
    case_study.to_csv(out_dir / "case_study.csv", index=False, na_rep="NaN")
    (out_dir / "case_study.md").write_text(
        case_study_markdown(
            case_study,
            model_name=model_name,
            split=split,
            threshold=threshold,
        ),
        encoding="utf-8",
    )

    test_auroc = {
        head: test_binary_metrics[head]["auroc"] for head in binary_heads
    }
    test_auprc = {
        head: test_binary_metrics[head]["auprc"] for head in binary_heads
    }
    test_brier = {
        head: test_binary_metrics[head]["brier"] for head in binary_heads
    }
    test_rmse = {
        head: test_regression_metrics[head]["rmse"] for head in regression_heads
    }
    test_pearson = {
        head: test_regression_metrics[head]["pearson_r"]
        for head in regression_heads
    }

    metrics: dict[str, Any] = {
        "model": model_name,
        "split": split,
        "seed": seed,
        "run_tag": str(
            _checkpoint_meta(checkpoint, "run_tag", "") or ""
        ),
        "axiom_slope": sanitize_json(
            _checkpoint_meta(checkpoint, "axiom_slope", None)
        ),
        "axiom_weights": sanitize_json(
            _checkpoint_meta(checkpoint, "axiom_weights", None)
        ),
        "detach_channels_for_tdp": bool(
            _checkpoint_meta(checkpoint, "detach_channels_for_tdp", False)
        ),
        "use_negative_herg_axiom": bool(
            _checkpoint_meta(checkpoint, "use_negative_herg_axiom", False)
        ),
        "threshold": threshold,
        "tdp_threshold": threshold,
        "checkpoint": str(checkpoint_path),
        "smoke_test": bool(checkpoint.get("smoke_test", False)),
        "best_epoch": sanitize_json(checkpoint.get("best_epoch")),
        "best_val_score": sanitize_json(checkpoint.get("best_val_score")),
        "tdp_prob_source": (
            "tdp_risk_prob_head"
            if has_tdp_head
            else "herg_blocker_10um_proxy"
        ),
        "test": {
            "binary": test_binary_metrics,
            "regression": test_regression_metrics,
        },
        "test_binary": test_binary_metrics,
        "test_regression": test_regression_metrics,
        "test_auroc": test_auroc,
        "test_auprc": test_auprc,
        "test_brier": test_brier,
        "test_rmse": test_rmse,
        "test_pearson_r": test_pearson,
        "cipa28": cipa_metrics,
        "tdp_fpr_low_risk": cipa_metrics["tdp_fpr_low_risk"],
        "binary_macro_f1_high_vs_low": cipa_metrics[
            "binary_macro_f1_high_vs_low"
        ],
        "binary_macro_f1_elevated_vs_low": cipa_metrics[
            "binary_macro_f1_elevated_vs_low"
        ],
        "auroc_high_vs_low": cipa_metrics["auroc_high_vs_low"],
        "auroc_elevated_vs_low": cipa_metrics["auroc_elevated_vs_low"],
    }
    if biophysical_metrics is not None:
        metrics["biophysical_cipa28"] = biophysical_metrics
    metrics["mask_pic50_axiom"] = bool(
        _checkpoint_meta(checkpoint, "mask_pic50_axiom", False)
    )
    metrics = sanitize_json(metrics)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return metrics


# ---------------------------------------------------------------------------
# Multi-run aggregation
# ---------------------------------------------------------------------------


def _maybe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _metric_value(metrics: dict[str, Any], head: str, metric: str) -> float | None:
    test_binary = metrics.get("test_binary")
    if not isinstance(test_binary, dict):
        test = metrics.get("test")
        test_binary = test.get("binary") if isinstance(test, dict) else None
    if isinstance(test_binary, dict):
        head_metrics = test_binary.get(head)
        if isinstance(head_metrics, dict) and metric in head_metrics:
            value = _maybe_float(head_metrics.get(metric))
            if value is not None:
                return value
    flat_key = f"test_{metric}"
    flat = metrics.get(flat_key)
    if isinstance(flat, dict):
        return _maybe_float(flat.get(head))
    return None


def _regression_value(metrics: dict[str, Any], head: str, metric: str) -> float | None:
    test_reg = metrics.get("test_regression")
    if not isinstance(test_reg, dict):
        test = metrics.get("test")
        test_reg = test.get("regression") if isinstance(test, dict) else None
    if isinstance(test_reg, dict):
        head_metrics = test_reg.get(head)
        if isinstance(head_metrics, dict) and metric in head_metrics:
            value = _maybe_float(head_metrics.get(metric))
            if value is not None:
                return value
    flat_key = f"test_{metric}"
    flat = metrics.get(flat_key)
    if isinstance(flat, dict):
        return _maybe_float(flat.get(head))
    return None


def _clinical_value(metrics: dict[str, Any], key: str) -> float | None:
    cipa = metrics.get("cipa28")
    if isinstance(cipa, dict):
        value = _maybe_float(cipa.get(key))
        if value is not None:
            return value
    return _maybe_float(metrics.get(key))


def _biophysical_value(metrics: dict[str, Any], key: str) -> float | None:
    bio = metrics.get("biophysical_cipa28")
    if isinstance(bio, dict):
        value = _maybe_float(bio.get(key))
        if value is not None:
            return value
    return _maybe_float(metrics.get(key))


def _load_metrics_record(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    model = data.get("model")
    split = data.get("split")
    seed = data.get("seed")
    if model is None or split is None:
        # Fallback to run-directory naming: <model>_<split>_seed<seed>
        name = path.parent.name
        parts = name.rsplit("_", 2)
        if len(parts) == 3 and parts[1] in ("tan70", "tan60"):
            model = model or parts[0]
            split = split or parts[1]
            if seed is None and parts[2].startswith("seed"):
                seed = parts[2][4:]
    if model is None or split is None:
        return None
    try:
        seed_int = int(seed) if seed is not None else 0
    except (TypeError, ValueError):
        seed_int = 0
    run_tag = data.get("run_tag", "")
    if run_tag is None:
        run_tag = ""
    return {
        "metrics": data,
        "model": str(model),
        "run_tag": str(run_tag),
        "split": str(split),
        "seed": seed_int,
    }


def aggregate_results(
    results_dir: str | Path,
    *,
    print_markdown: bool = False,
) -> pd.DataFrame:
    """Aggregate ``<results-dir>/*/metrics.json`` into summary tables."""
    results_path = Path(results_dir).expanduser()
    metric_files = sorted(results_path.glob("*/metrics.json"))
    records: list[dict[str, Any]] = []
    has_run_tag_key = False
    for metrics_path in metric_files:
        loaded = _load_metrics_record(metrics_path)
        if loaded is None:
            continue
        metrics = loaded["metrics"]
        if "run_tag" in metrics:
            has_run_tag_key = True
        row: dict[str, Any] = {
            "model": loaded["model"],
            "run_tag": loaded["run_tag"],
            "split": loaded["split"],
            "seed": loaded["seed"],
        }
        for head in BINARY_HEADS:
            for metric in BINARY_METRIC_KEYS:
                row[f"{head}_{metric}"] = _metric_value(metrics, head, metric)
        for head in REGRESSION_HEADS:
            for metric in REGRESSION_METRIC_KEYS:
                row[f"{head}_{metric}"] = _regression_value(metrics, head, metric)
        for key in CLINICAL_METRIC_KEYS:
            row[key] = _clinical_value(metrics, key)
        for key in BIOPHYSICAL_METRIC_KEYS:
            row[key] = _biophysical_value(metrics, key)
        records.append(row)

    metric_columns = (
        [f"{head}_{metric}" for head in BINARY_HEADS for metric in BINARY_METRIC_KEYS]
        + [
            f"{head}_{metric}"
            for head in REGRESSION_HEADS
            for metric in REGRESSION_METRIC_KEYS
        ]
        + list(CLINICAL_METRIC_KEYS)
        + list(BIOPHYSICAL_METRIC_KEYS)
    )
    key_columns = (
        ["model", "run_tag", "split", "n_seeds", "seeds"]
        if has_run_tag_key
        else ["model", "split", "n_seeds", "seeds"]
    )
    base_columns = key_columns + metric_columns

    summary_rows: list[dict[str, Any]] = []
    if records:
        raw_df = pd.DataFrame(records)
        grouped = raw_df.groupby(["model", "run_tag", "split"], sort=False)
        model_order = {name: index for index, name in enumerate(MODEL_NAMES)}
        group_items = sorted(
            grouped,
            key=lambda item: (
                model_order.get(str(item[0][0]), len(model_order)),
                str(item[0][0]),
                str(item[0][1]),
                str(item[0][2]),
            ),
        )
        for (model, run_tag, split), group in group_items:
            seeds = sorted({int(value) for value in group["seed"].tolist()})
            row: dict[str, Any] = {
                "model": str(model),
                "run_tag": str(run_tag),
                "split": str(split),
                "n_seeds": len(seeds),
                "seeds": ",".join(str(seed) for seed in seeds),
            }
            for column in metric_columns:
                values = pd.to_numeric(group[column], errors="coerce").to_numpy(
                    dtype=np.float64
                )
                values = values[np.isfinite(values)]
                if values.size == 0:
                    row[column] = "NaN"
                else:
                    mean = float(np.mean(values))
                    std = float(np.std(values, ddof=0)) if values.size > 1 else 0.0
                    row[column] = f"{mean:.4f} ± {std:.4f}"
            summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows, columns=base_columns)
    results_path.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(results_path / "summary_table.csv", index=False)
    markdown = dataframe_to_markdown(summary_df, base_columns)
    (results_path / "summary_table.md").write_text(markdown, encoding="utf-8")
    if print_markdown:
        print(markdown, end="")
    return summary_df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate CiPA-LTN checkpoints and aggregate multi-seed runs."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to a saved checkpoint.pt to evaluate.",
    )
    group.add_argument(
        "--results-dir",
        type=str,
        default=None,
        help="Directory containing <run>/metrics.json subdirectories to aggregate.",
    )
    parser.add_argument(
        "--tdp-threshold",
        type=float,
        default=0.5,
        help="Probability threshold for a positive TdP flag (default: 0.5).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML config (default: configs/default.yaml).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Inference device (default: auto).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Inference batch size (default: 512).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional output directory for single-checkpoint artifacts "
        "(default: checkpoint directory).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.checkpoint is not None:
        metrics = evaluate_checkpoint(
            args.checkpoint,
            tdp_threshold=args.tdp_threshold,
            output_dir=args.output_dir,
            config_path=args.config,
            device=args.device,
            batch_size=args.batch_size,
        )
        output_dir = (
            Path(args.output_dir).expanduser()
            if args.output_dir is not None
            else Path(args.checkpoint).expanduser().parent
        )
        print(
            f"[evaluate] {metrics['model']} ({metrics['split']}, seed {metrics['seed']}): "
            f"wrote metrics to {output_dir}"
        )
        print(
            "[evaluate] CiPA 28 metrics: "
            f"tdp_fpr_low_risk={metrics['cipa28']['tdp_fpr_low_risk']}, "
            "binary_macro_f1_high_vs_low="
            f"{metrics['cipa28']['binary_macro_f1_high_vs_low']}, "
            "binary_macro_f1_elevated_vs_low="
            f"{metrics['cipa28']['binary_macro_f1_elevated_vs_low']}"
        )
    else:
        summary = aggregate_results(args.results_dir, print_markdown=True)
        print(
            f"[evaluate] Aggregated {len(summary)} model/split group(s) into "
            f"{Path(args.results_dir).expanduser() / 'summary_table.md'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
