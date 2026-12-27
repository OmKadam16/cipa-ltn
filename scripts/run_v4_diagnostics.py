#!/usr/bin/env python3
"""Audit diagnostics, bootstrap 95% CIs, RESULTS_V4.md, and polished Figures 1-3.

Reads real per-seed ``cipa28_predictions.csv``, ``metrics.json``, and
``history.json`` artifacts from ``--results-dir`` (default: ``results``),
computes:
  1. Per-drug predictions across ALL 28 FDA CiPA drugs (mean across 3 seeds)
     for ``baseline_herg_mlp``, ``baseline_herg_ltn`` (v2),
     ``baseline_multitask`` (post-hoc ``biophysical_risk``), ``cipa_ltn`` v3,
     and ``cipa_ltn`` v4 (if present) on both ``tan70`` and ``tan60``.
  2. Exact 3/9 low-risk false positives on ``baseline_herg_mlp`` and
     ``baseline_herg_ltn`` v2 at threshold 0.50.
  3. High-Risk Recall (TPR) alongside Low-Risk FPR at 0.50, PLUS
     threshold-free metrics: AUROC, AUPRC (with 1,000-resample stratified
     bootstrap 95% CIs), FPR @ 75% TPR, and TPR @ 10% FPR on both splits.
  4. Full ``RESULTS_V4.md`` report containing all tables and v3 -> v4 RMSE
     comparisons.
  5. Polished Figures 1-3 (300-DPI PNG + vector PDF):
       - Fig 1: Removes untrained MultiTask (raw head); tight_layout(rect=[0,0,1,0.92])
       - Fig 2: v1 -> v2 -> v3 -> v4 pIC50 RMSE & axiom satisfaction; rect=[0,0,1,0.92]
       - Fig 3: Expanded 10-drug rescue heatmap (verapamil, ranolazine,
         mexiletine, the 2 other low-risk drugs misflagged by hERG-MLP,
         dofetilide, quinidine, sotalol, bepridil, ibutilide).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluate import compute_auprc, compute_auroc, dataframe_to_markdown  # noqa: E402

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    }
)


# ---------------------------------------------------------------------------
# Metric & bootstrap helpers
# ---------------------------------------------------------------------------


def _bootstrap_metric_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float | None, float | None, float | None]:
    """Stratified bootstrap point estimate + 95% percentile CI."""
    y = np.asarray(y_true, dtype=int).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    valid = np.isfinite(s)
    y, s = y[valid], s[valid]
    point = metric_fn(y, s)
    if point is None:
        return None, None, None
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    if pos_idx.size == 0 or neg_idx.size == 0:
        return point, None, None

    rng = np.random.default_rng(seed)
    boot_vals: list[float] = []
    for _ in range(int(n_boot)):
        bp = rng.choice(pos_idx, size=pos_idx.size, replace=True)
        bn = rng.choice(neg_idx, size=neg_idx.size, replace=True)
        idx = np.concatenate([bp, bn])
        val = metric_fn(y[idx], s[idx])
        if val is not None and math.isfinite(val):
            boot_vals.append(float(val))
    if not boot_vals:
        return point, None, None
    lo, hi = np.percentile(boot_vals, [2.5, 97.5])
    return float(point), float(lo), float(hi)


def _fpr_at_tpr(y_true: np.ndarray, y_score: np.ndarray, target_tpr: float = 0.75) -> float | None:
    """Minimum FPR achieved when TPR >= target_tpr across unique score thresholds."""
    y = np.asarray(y_true, dtype=int).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    pos = y == 1
    neg = y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return None
    thresholds = np.unique(s)[::-1]
    for thr in thresholds:
        pred = s >= thr
        tpr = float((pred & pos).sum()) / float(pos.sum())
        if tpr >= target_tpr:
            return float((pred & neg).sum()) / float(neg.sum())
    return 1.0


def _tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float = 0.10) -> float | None:
    """Maximum TPR achieved while keeping FPR <= max_fpr across unique thresholds."""
    y = np.asarray(y_true, dtype=int).ravel()
    s = np.asarray(y_score, dtype=np.float64).ravel()
    pos = y == 1
    neg = y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return None
    thresholds = np.unique(s)[::-1]
    best_tpr = 0.0
    for thr in thresholds:
        pred = s >= thr
        fpr = float((pred & neg).sum()) / float(neg.sum())
        if fpr <= max_fpr:
            tpr = float((pred & pos).sum()) / float(pos.sum())
            if tpr > best_tpr:
                best_tpr = tpr
    return float(best_tpr)


def _fmt(v: float | None, digits: int = 4) -> str:
    if v is None or not math.isfinite(float(v)):
        return "NaN"
    return f"{float(v):.{digits}f}"


def _fmt_ci(pt: float | None, lo: float | None, hi: float | None) -> str:
    if pt is None:
        return "NaN"
    if lo is None or hi is None:
        return f"{pt:.4f}"
    return f"{pt:.4f} [{lo:.4f}, {hi:.4f}]"


# ---------------------------------------------------------------------------
# Run discovery & mean CiPA 28 prediction loading
# ---------------------------------------------------------------------------


MODEL_SPECS: list[tuple[str, str, str]] = [
    # (display_name, glob_prefix, score_column)
    ("baseline_herg_mlp", "baseline_herg_mlp", "tdp_risk_prob"),
    ("baseline_herg_ltn_v2", "baseline_herg_ltn_v2", "tdp_risk_prob"),
    ("baseline_multitask_bio", "baseline_multitask", "biophysical_risk"),
    ("cipa_ltn_v1", "cipa_ltn", "tdp_risk_prob"),
    ("cipa_ltn_v2", "cipa_ltn_v2", "tdp_risk_prob"),
    ("cipa_ltn_v3", "cipa_ltn_v3", "tdp_risk_prob"),
    ("cipa_ltn_v4", "cipa_ltn_v4", "tdp_risk_prob"),
]


def load_mean_cipa_predictions(
    results_dir: Path, prefix: str, split: str
) -> tuple[pd.DataFrame | None, int]:
    """Load and average ``cipa28_predictions.csv`` across seeds for ``prefix_<split>_seed*``."""
    pattern = str(results_dir / f"{prefix}_{split}_seed*" / "cipa28_predictions.csv")
    paths = sorted(glob.glob(pattern))
    if not paths:
        return None, 0
    frames = [pd.read_csv(p) for p in paths]
    combined = pd.concat(frames, ignore_index=True)
    num_cols = [c for c in combined.columns if c not in ("drug_name", "tdp_risk")]
    avg = (
        combined.groupby(["drug_name", "tdp_risk"], sort=False)[num_cols]
        .mean()
        .reset_index()
    )
    risk_order = {"high": 0, "intermediate": 1, "low": 2}
    avg["_ro"] = avg["tdp_risk"].str.lower().map(risk_order).fillna(3)
    avg = avg.sort_values(["_ro", "drug_name"]).drop(columns=["_ro"]).reset_index(drop=True)
    return avg, len(paths)


def load_metrics_group(results_dir: Path, prefix: str, split: str) -> list[dict[str, Any]]:
    pattern = str(results_dir / f"{prefix}_{split}_seed*" / "metrics.json")
    return [json.loads(Path(p).read_text()) for p in sorted(glob.glob(pattern))]


def load_best_epoch_sats(results_dir: Path, prefix: str, split: str) -> list[dict[str, float]]:
    pattern = str(results_dir / f"{prefix}_{split}_seed*" / "history.json")
    out: list[dict[str, float]] = []
    for p in sorted(glob.glob(pattern)):
        hist = json.loads(Path(p).read_text())
        best = max(hist, key=lambda r: r.get("val_selection_score") or -1.0)
        sats = {k: float(v) for k, v in best.items() if k.startswith("val_sat") and v is not None}
        out.append(sats)
    return out


def compute_threshold_and_free_metrics(
    avg_df: pd.DataFrame, score_col: str, threshold: float = 0.5, n_boot: int = 1000
) -> dict[str, Any]:
    risk = avg_df["tdp_risk"].str.lower().to_numpy()
    score = pd.to_numeric(avg_df[score_col], errors="coerce").to_numpy(dtype=np.float64)

    low = risk == "low"
    high = risk == "high"
    hl_mask = high | low
    y_hl = high[hl_mask].astype(int)
    s_hl = score[hl_mask]

    y_el = np.isin(risk, ["high", "intermediate"]).astype(int)
    s_el = score

    low_fp_drugs = avg_df.loc[low & (score >= threshold), "drug_name"].tolist()
    high_tp_drugs = avg_df.loc[high & (score >= threshold), "drug_name"].tolist()

    hl_auroc = _bootstrap_metric_ci(y_hl, s_hl, compute_auroc, n_boot=n_boot, seed=42)
    hl_auprc = _bootstrap_metric_ci(y_hl, s_hl, compute_auprc, n_boot=n_boot, seed=43)
    el_auroc = _bootstrap_metric_ci(y_el, s_el, compute_auroc, n_boot=n_boot, seed=44)
    el_auprc = _bootstrap_metric_ci(y_el, s_el, compute_auprc, n_boot=n_boot, seed=45)

    return {
        "fpr_low": float((score[low] >= threshold).mean()),
        "tpr_high": float((score[high] >= threshold).mean()),
        "low_fp_drugs": low_fp_drugs,
        "high_tp_drugs": high_tp_drugs,
        "hl_auroc": hl_auroc,
        "hl_auprc": hl_auprc,
        "hl_fpr_at_75tpr": _fpr_at_tpr(y_hl, s_hl, 0.75),
        "hl_tpr_at_10fpr": _tpr_at_fpr(y_hl, s_hl, 0.10),
        "el_auroc": el_auroc,
        "el_auprc": el_auprc,
        "el_fpr_at_75tpr": _fpr_at_tpr(y_el, s_el, 0.75),
        "el_tpr_at_10fpr": _tpr_at_fpr(y_el, s_el, 0.10),
    }


def _mean_std_metric(records: list[dict[str, Any]], section: str, key: str, subkey: str) -> tuple[float | None, float | None]:
    vals: list[float] = []
    for rec in records:
        sec = rec.get(section)
        if not isinstance(sec, dict):
            continue
        item = sec.get(key)
        if isinstance(item, dict) and item.get(subkey) is not None:
            v = float(item[subkey])
            if math.isfinite(v):
                vals.append(v)
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals, ddof=0)) if len(vals) > 1 else 0.0


# ---------------------------------------------------------------------------
# Figure generation (polished, no raw head, rect=[0,0,1,0.92])
# ---------------------------------------------------------------------------


def make_figures(results_dir: Path, fig_dir: Path, pred_cache: dict[tuple[str, str], pd.DataFrame], metric_cache: dict[tuple[str, str], list[dict[str, Any]]]) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    c_tan70 = "#1f6aa5"
    c_tan60 = "#e68a00"

    # ---- Figure 1: Clinical CiPA 28 (MultiTask raw head REMOVED!) ----
    fig1_specs = [
        ("hERG-MLP", "baseline_herg_mlp", "cipa28", "tdp_fpr_low_risk", "auroc_elevated_vs_low"),
        ("hERG-LTN v2", "baseline_herg_ltn_v2", "cipa28", "tdp_fpr_low_risk", "auroc_elevated_vs_low"),
        ("MultiTask\n(bio_*)", "baseline_multitask", "biophysical_cipa28", "bio_tdp_fpr_low_risk", "bio_auroc_elevated_vs_low"),
        ("CiPA-LTN\nv1", "cipa_ltn", "cipa28", "tdp_fpr_low_risk", "auroc_elevated_vs_low"),
        ("CiPA-LTN\nv2", "cipa_ltn_v2", "cipa28", "tdp_fpr_low_risk", "auroc_elevated_vs_low"),
        ("CiPA-LTN\nv3 (+Ax4)", "cipa_ltn_v3", "cipa28", "tdp_fpr_low_risk", "auroc_elevated_vs_low"),
    ]
    if metric_cache.get(("cipa_ltn_v4", "tan70")):
        fig1_specs.append(
            ("CiPA-LTN\nv4 (masked)", "cipa_ltn_v4", "cipa28", "tdp_fpr_low_risk", "auroc_elevated_vs_low")
        )

    def _collect(specs, split, sec, k):
        means, sds = [], []
        for _, prefix, s_override, fk, ak in specs:
            recs = metric_cache.get((prefix, split), [])
            key = fk if k == "fpr" else ak
            vals = [
                float(r[s_override][key])
                for r in recs
                if isinstance(r.get(s_override), dict) and r[s_override].get(key) is not None
            ]
            means.append(float(np.mean(vals)) if vals else np.nan)
            sds.append(float(np.std(vals, ddof=0)) if len(vals) > 1 else 0.0)
        return np.array(means), np.array(sds)

    labels = [s[0] for s in fig1_specs]
    x = np.arange(len(labels))
    w = 0.36
    fpr70, fpr70_sd = _collect(fig1_specs, "tan70", "cipa28", "fpr")
    fpr60, fpr60_sd = _collect(fig1_specs, "tan60", "cipa28", "fpr")
    auc70, auc70_sd = _collect(fig1_specs, "tan70", "cipa28", "auc")
    auc60, auc60_sd = _collect(fig1_specs, "tan60", "cipa28", "auc")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2))
    b1 = ax1.bar(x - w / 2, fpr70, w, yerr=fpr70_sd, capsize=3, color=c_tan70, label="tan70", error_kw={"lw": 1.0})
    b2 = ax1.bar(x + w / 2, fpr60, w, yerr=fpr60_sd, capsize=3, color=c_tan60, label="tan60", error_kw={"lw": 1.0})
    ax1.set_title("A. Low-Risk TdP False-Positive Rate (↓ Better)")
    ax1.set_ylabel("FPR on Low-Risk CiPA Drugs (n = 9)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 0.62)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, loc="upper right")
    for bars, sds in ((b1, fpr70_sd), (b2, fpr60_sd)):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            if not math.isfinite(h):
                continue
            if h == 0.0:
                ax1.text(bar.get_x() + bar.get_width() / 2, 0.015, "0.00", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1a7f37")
            else:
                ax1.text(bar.get_x() + bar.get_width() / 2, h + sd + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.4, color="#333333")

    a1 = ax2.bar(x - w / 2, auc70, w, yerr=auc70_sd, capsize=3, color=c_tan70, label="tan70", error_kw={"lw": 1.0})
    a2 = ax2.bar(x + w / 2, auc60, w, yerr=auc60_sd, capsize=3, color=c_tan60, label="tan60", error_kw={"lw": 1.0})
    ax2.set_title("B. Clinical TdP AUROC — Elevated vs. Low (↑ Better)")
    ax2.set_ylabel("AUROC on Held-Out FDA CiPA 28")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0.45, 1.02)
    ax2.axhline(0.5, color="#888888", linestyle=":", linewidth=1.0, label="Chance (0.50)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper left")
    for bars, sds in ((a1, auc70_sd), (a2, auc60_sd)):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            if math.isfinite(h):
                ax2.text(bar.get_x() + bar.get_width() / 2, h + sd + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.4, color="#333333")

    fig.suptitle(
        "FDA CiPA 28 Clinical TdP Evaluation (Mean ± SD across 3 Fixed Seeds: 42, 1337, 2026)",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig1_clinical_cipa28.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 2: v1 -> v2 -> v3 -> (v4) Ablation (rect=[0,0,1,0.92]) ----
    stages = [
        ("MultiTask\n(no logic)", "baseline_multitask"),
        ("CiPA-LTN v1\n(slope=1,\nattached)", "cipa_ltn"),
        ("CiPA-LTN v2\n(slope=4,\ndetached)", "cipa_ltn_v2"),
        ("CiPA-LTN v3\n(+Axiom 4)", "cipa_ltn_v3"),
    ]
    if metric_cache.get(("cipa_ltn_v4", "tan70")):
        stages.append(("CiPA-LTN v4\n(+masked\npIC50 Ax3)", "cipa_ltn_v4"))

    xs = np.arange(len(stages))
    wb = 0.25
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    for i, (head, color, label) in enumerate(
        [("herg_pchembl", "#1f6aa5", "hERG pIC50"), ("nav15_pchembl", "#2a9d8f", "Nav1.5 pIC50"), ("cav12_pchembl", "#d95f02", "Cav1.2 pIC50")]
    ):
        ms, ss = [], []
        for _, prefix in stages:
            m, s = _mean_std_metric(metric_cache.get((prefix, "tan70"), []), "test_regression", head, "rmse")
            ms.append(m if m is not None else np.nan)
            ss.append(s if s is not None else 0.0)
        offset = (i - 1) * wb
        ax1.bar(xs + offset, ms, wb, yerr=ss, capsize=3, color=color, label=label, error_kw={"lw": 1.0})
        for xi, v, sd in zip(xs, ms, ss):
            if math.isfinite(v):
                ax1.text(xi + offset, v + sd + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, color="#333333")
    ax1.set_title("A. Potency Regression Error on tan70 (↓ Better)")
    ax1.set_ylabel("pIC50 RMSE (log₁₀ M)")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([s[0] for s in stages])
    ax1.set_ylim(0, 2.9)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, loc="upper right")

    ltn_stages = [s for s in stages if s[1] != "baseline_multitask"]
    xl = np.arange(len(ltn_stages))
    def _sat_series(key: str) -> list[float]:
        vals = []
        for _, prefix in ltn_stages:
            sats = load_best_epoch_sats(results_dir, prefix, "tan70")
            vs = [d[key] for d in sats if key in d]
            vals.append(float(np.mean(vs)) if vs else np.nan)
        return vals

    s_tot = _sat_series("val_sat_total")
    s_a1 = _sat_series("val_sat_axiom1")
    s_a2 = _sat_series("val_sat_axiom2")
    s_a3 = _sat_series("val_sat_axiom3")
    s_a4 = _sat_series("val_sat_axiom4")

    ax2.plot(xl, s_tot, marker="o", lw=2.3, color="#111111", label="Total SatAgg")
    ax2.plot(xl, s_a1, marker="s", lw=1.7, linestyle="--", color="#1f6aa5", label="Axiom 1: Pure hERG → TdP")
    ax2.plot(xl, s_a2, marker="^", lw=1.7, linestyle="--", color="#2a9d8f", label="Axiom 2: Cancellation → ¬TdP")
    ax2.plot(xl, s_a3, marker="D", lw=1.9, color="#d95f02", label="Axiom 3: Monotonicity / pIC50")
    for xi, v in zip(xl, s_a4):
        if math.isfinite(v):
            ax2.scatter([xi], [v], s=95, marker="*", zorder=5, color="#8e44ad", label="Axiom 4: ¬hERG → ¬TdP" if xi == next(i for i, z in enumerate(s_a4) if math.isfinite(z)) else None)
            ax2.text(xi, v + 0.025, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, color="#6c3483")
    for idx, (xi, v) in enumerate(zip(xl, s_tot)):
        if math.isfinite(v):
            if idx == 0:
                ax2.text(xi, v + 0.028, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#111111")
            else:
                ax2.text(xi, v - 0.032, f"{v:.3f}", ha="center", va="top", fontsize=7.5, fontweight="bold", color="#111111")
    for xi, v in zip(xl, s_a3):
        if math.isfinite(v):
            ax2.text(xi, v - 0.044, f"{v:.3f}", ha="center", va="top", fontsize=7.3, color="#b54d00")

    ax2.set_title("B. Validation Axiom Satisfaction Across Ablations (tan70)")
    ax2.set_ylabel("Fuzzy Truth Value (0–1)")
    ax2.set_xticks(xl)
    ax2.set_xticklabels([s[0] for s in ltn_stages])
    ax2.set_ylim(0.32, 1.09)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, loc="lower right", fontsize=7.9)

    fig.suptitle(
        "CiPA-LTN Ablation Progression (tan70, Mean Across Seeds 42, 1337, 2026)",
        fontsize=12.6,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig2_ablation_v1_v2_v3.{ext}", bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 3: Expanded 10-drug rescue heatmap ----
    mlp_df = pred_cache.get(("baseline_herg_mlp", "tan70"))
    cipa_key = "cipa_ltn_v4" if ("cipa_ltn_v4", "tan70") in pred_cache else "cipa_ltn_v3"
    cipa_df = pred_cache.get((cipa_key, "tan70"))
    if mlp_df is None or cipa_df is None:
        return

    mlp_idx = mlp_df.set_index("drug_name")
    cipa_idx = cipa_df.set_index("drug_name")

    # Auto-detect the other 2 low-risk false positives on hERG-MLP alongside verapamil
    low_fps = (
        mlp_df.loc[(mlp_df["tdp_risk"] == "low") & (mlp_df["tdp_risk_prob"] >= 0.5)]
        .sort_values("tdp_risk_prob", ascending=False)["drug_name"]
        .tolist()
    )
    low_panel = ["verapamil"]
    for d in low_fps:
        if d not in low_panel and len(low_panel) < 3:
            low_panel.append(d)
    for d in ("ranolazine", "mexiletine"):
        if d not in low_panel:
            low_panel.append(d)
    high_panel = ["dofetilide", "bepridil", "ibutilide", "quinidine", "sotalol"]
    panel = low_panel + high_panel

    rows = []
    ylabels = []
    for d in panel:
        risk = str(cipa_idx.loc[d, "tdp_risk"])
        ylabels.append(f"{d} ({risk})")
        rows.append(
            [
                float(mlp_idx.loc[d, "tdp_risk_prob"]),
                float(cipa_idx.loc[d, "herg_blocker_10um"]),
                float(cipa_idx.loc[d, "herg_blocker_1um"]),
                float(cipa_idx.loc[d, "nav15_blocker"]),
                float(cipa_idx.loc[d, "cav12_blocker"]),
                float(cipa_idx.loc[d, "tdp_risk_prob"]),
                float(cipa_idx.loc[d, "biophysical_risk"]),
            ]
        )
    data = np.array(rows, dtype=np.float64)
    model_lbl = "CiPA-LTN v4" if cipa_key == "cipa_ltn_v4" else "CiPA-LTN v3"
    cols = [
        "hERG-MLP\nTdP proxy",
        f"{model_lbl}\nhERG 10µM",
        f"{model_lbl}\nhERG 1µM",
        f"{model_lbl}\nNav1.5",
        f"{model_lbl}\nCav1.2",
        f"{model_lbl}\nLearned TdP",
        f"{model_lbl}\nBiophys. Risk",
    ]

    fig, ax = plt.subplots(figsize=(10.8, 6.4))
    im = ax.imshow(data, cmap="RdYlGn_r", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, fontsize=8.8)
    ax.set_yticks(np.arange(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=9.6, fontweight="bold")
    ax.axhline(len(low_panel) - 0.5, color="#111111", linewidth=2.2)
    ax.axvline(0.5, color="#111111", linewidth=1.6, linestyle="--")
    ax.axvline(4.5, color="#111111", linewidth=1.6, linestyle="--")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            tc = "white" if (val > 0.78 or val < 0.08) else "#111111"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8.5, fontweight="bold" if j in (0, 5, 6) else "normal", color=tc)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Predicted Probability / Risk Score", fontsize=9.5)
    fig.suptitle(
        f"Expanded 10-Drug FDA CiPA Rescue Case Study — {model_lbl} vs hERG-MLP (tan70, 3-Seed Mean)",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"fig3_case_study_heatmap.{ext}", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main report builder
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run v4 diagnostics and regenerate figures.")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--figures-dir", type=str, default="figures")
    parser.add_argument("--output-md", type=str, default="RESULTS_V4.md")
    parser.add_argument("--threshold", type=float, default=0.50)
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args(argv)

    results_dir = Path(args.results_dir).expanduser().resolve()
    fig_dir = Path(args.figures_dir).expanduser().resolve()
    out_md = Path(args.output_md).expanduser().resolve()

    pred_cache: dict[tuple[str, str], pd.DataFrame] = {}
    metric_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for _, prefix, _ in MODEL_SPECS:
        for split in ("tan70", "tan60"):
            df, n = load_mean_cipa_predictions(results_dir, prefix, split)
            if df is not None and n > 0:
                pred_cache[(prefix, split)] = df
            recs = load_metrics_group(results_dir, prefix, split)
            if recs:
                metric_cache[(prefix, split)] = recs

    if not pred_cache:
        raise FileNotFoundError(
            f"No cipa28_predictions.csv files found under {results_dir}. "
            "Run this script where your Colab/Kaggle results/ checkpoints reside."
        )

    lines: list[str] = [
        "# RESULTS_V4.md — Full 28-Drug FDA CiPA Audit, Bootstrap CIs & v4 Masked-Axiom-3 Ablation",
        "",
        f"Evaluated at threshold `{args.threshold:.2f}` with `{args.n_boot:,}` stratified bootstrap resamples for 95% CIs.",
        "Untrained `MultiTask (raw head)` is omitted from Table 1 and Figure 1 in favor of the fair post-hoc `MultiTask (bio_*)` baseline.",
        "",
    ]

    # 1. Thresholded + threshold-free clinical summary table
    lines.append("## 1. Clinical CiPA 28 Diagnostics (Threshold + Threshold-Free Metrics)")
    lines.append("")
    diag_rows: list[dict[str, Any]] = []
    fp_report_lines: list[str] = []
    for split in ("tan70", "tan60"):
        for disp, prefix, score_col in MODEL_SPECS:
            avg = pred_cache.get((prefix, split))
            if avg is None or score_col not in avg.columns:
                continue
            d = compute_threshold_and_free_metrics(avg, score_col, threshold=args.threshold, n_boot=args.n_boot)
            diag_rows.append(
                {
                    "split": split,
                    "model": disp,
                    "FPR_low@0.50": _fmt(d["fpr_low"]),
                    "TPR_high@0.50": _fmt(d["tpr_high"]),
                    "HL_AUROC [95% CI]": _fmt_ci(*d["hl_auroc"]),
                    "HL_AUPRC [95% CI]": _fmt_ci(*d["hl_auprc"]),
                    "HL_FPR@75%TPR": _fmt(d["hl_fpr_at_75tpr"]),
                    "HL_TPR@10%FPR": _fmt(d["hl_tpr_at_10fpr"]),
                    "EL_AUROC [95% CI]": _fmt_ci(*d["el_auroc"]),
                    "EL_AUPRC [95% CI]": _fmt_ci(*d["el_auprc"]),
                    "EL_FPR@75%TPR": _fmt(d["el_fpr_at_75tpr"]),
                    "EL_TPR@10%FPR": _fmt(d["el_tpr_at_10fpr"]),
                }
            )
            if disp in ("baseline_herg_mlp", "baseline_herg_ltn_v2", "baseline_multitask_bio", "cipa_ltn_v3", "cipa_ltn_v4"):
                fp_report_lines.append(
                    f"- **{disp} ({split})** — Low-risk FPs ({len(d['low_fp_drugs'])}/9): "
                    f"`{', '.join(d['low_fp_drugs']) if d['low_fp_drugs'] else 'NONE'}` | "
                    f"High-risk TPs ({len(d['high_tp_drugs'])}/8): "
                    f"`{', '.join(d['high_tp_drugs']) if d['high_tp_drugs'] else 'NONE'}`"
                )
    lines.append(dataframe_to_markdown(pd.DataFrame(diag_rows)))
    lines.append("### Exact Low-Risk False Positives & High-Risk True Positives (@ 0.50)")
    lines.extend(fp_report_lines)
    lines.append("")

    # 2. v3 -> v4 regression & channel comparison
    lines.append("## 2. Multi-Channel & pIC50 RMSE Comparison (v1 → v2 → v3 → v4)")
    lines.append("")
    reg_rows: list[dict[str, Any]] = []
    for split in ("tan70", "tan60"):
        for disp, prefix in [
            ("baseline_multitask", "baseline_multitask"),
            ("cipa_ltn_v1", "cipa_ltn"),
            ("cipa_ltn_v2", "cipa_ltn_v2"),
            ("cipa_ltn_v3", "cipa_ltn_v3"),
            ("cipa_ltn_v4", "cipa_ltn_v4"),
        ]:
            recs = metric_cache.get((prefix, split), [])
            if not recs:
                continue
            row: dict[str, Any] = {"split": split, "model": disp}
            for head in ("herg_blocker_10um", "nav15_blocker", "cav12_blocker"):
                m, s = _mean_std_metric(recs, "test_binary", head, "auroc")
                row[f"{head.replace('_blocker', '')}_auroc"] = f"{m:.4f} ± {s:.4f}" if m is not None else "NaN"
            for head in ("herg_pchembl", "nav15_pchembl", "cav12_pchembl"):
                m, s = _mean_std_metric(recs, "test_regression", head, "rmse")
                row[f"{head.replace('_pchembl', '')}_rmse"] = f"{m:.4f} ± {s:.4f}" if m is not None else "NaN"
            reg_rows.append(row)
    lines.append(dataframe_to_markdown(pd.DataFrame(reg_rows)))

    # 3. Full 28-drug per-drug tables for both splits
    for split in ("tan70", "tan60"):
        lines.append(f"## 3. Full 28-Drug FDA CiPA Predictions — `{split}` (Mean Across 3 Seeds)")
        lines.append("")
        base = pred_cache.get(("baseline_herg_mlp", split))
        if base is None:
            continue
        merged = base[["drug_name", "tdp_risk"]].copy()
        mlp = base.set_index("drug_name")
        merged["hERG_MLP_TdP"] = merged["drug_name"].map(mlp["tdp_risk_prob"])

        mt = pred_cache.get(("baseline_multitask", split))
        if mt is not None:
            mt_i = mt.set_index("drug_name")
            merged["MT_bio_risk"] = merged["drug_name"].map(mt_i["biophysical_risk"])

        for lbl, prefix in [("v3", "cipa_ltn_v3"), ("v4", "cipa_ltn_v4")]:
            df = pred_cache.get((prefix, split))
            if df is None:
                continue
            di = df.set_index("drug_name")
            merged[f"{lbl}_hERG10"] = merged["drug_name"].map(di["herg_blocker_10um"])
            merged[f"{lbl}_Nav15"] = merged["drug_name"].map(di["nav15_blocker"])
            merged[f"{lbl}_Cav12"] = merged["drug_name"].map(di["cav12_blocker"])
            merged[f"{lbl}_TdP"] = merged["drug_name"].map(di["tdp_risk_prob"])
            merged[f"{lbl}_bio"] = merged["drug_name"].map(di["biophysical_risk"])
        lines.append(dataframe_to_markdown(merged))

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    make_figures(results_dir, fig_dir, pred_cache, metric_cache)

    print(f"Wrote {out_md} and regenerated figures in {fig_dir}")
    print("\n" + "\n".join(lines[:60]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
