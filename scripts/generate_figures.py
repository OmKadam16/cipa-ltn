#!/usr/bin/env python3
"""Generate final v4 publication-grade figures from verified RESULTS.md & RESULTS_V4.md.

Saves 300-DPI PNG (and vector PDF) figures to ``figures/``:
  1. fig1_clinical_cipa28.{png,pdf}   -- CiPA 28 low-risk FPR & Elev-vs-Low AUROC (no raw head)
  2. fig2_ablation_v1_v2_v3.{png,pdf} -- MultiTask vs v1 -> v2 -> v3 -> v4 pIC50 RMSE & axioms
  3. fig3_case_study_heatmap.{png,pdf}-- Expanded 10-drug rescue heatmap (hERG-MLP vs CiPA-LTN v4)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_ROOT / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "xtick.labelsize": 8.9,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 300,
    }
)


def make_fig1_clinical_cipa28() -> None:
    """Low-risk TdP FPR (↓) & Elevated-vs-Low AUROC (↑), MultiTask (raw head) removed."""
    labels = [
        "hERG-MLP",
        "hERG-LTN\nv2",
        "MultiTask\n(bio_*)",
        "CiPA-LTN\nv1",
        "CiPA-LTN\nv2",
        "CiPA-LTN\nv3 (+Ax4)",
        "CiPA-LTN\nv4 (masked)",
    ]

    # Exact mean-prediction CiPA 28 FPR@0.50 and EL_AUROC (from RESULTS_V4.md & RESULTS.md)
    # Note: v1/v2 EL_AUROC are per-seed means from RESULTS.md; v3/v4/baselines from RESULTS_V4.md.
    fpr_tan70 = np.array([0.3333, 0.3333, 0.0000, 0.1111, 0.4074, 0.0000, 0.0000])
    fpr_tan70_sd = np.array([0.0000, 0.0000, 0.0000, 0.1571, 0.0524, 0.0000, 0.0000])
    fpr_tan60 = np.array([0.3333, 0.3333, 0.0000, 0.1852, 0.2222, 0.0000, 0.0000])
    fpr_tan60_sd = np.array([0.0000, 0.0000, 0.0000, 0.0524, 0.0907, 0.0000, 0.0000])

    auc_tan70 = np.array([0.7310, 0.7251, 0.8713, 0.7817, 0.7310, 0.8363, 0.8538])
    auc_tan60 = np.array([0.7427, 0.7719, 0.8538, 0.7758, 0.7622, 0.8363, 0.8713])

    x = np.arange(len(labels))
    w = 0.36
    c_tan70 = "#1f6aa5"
    c_tan60 = "#e68a00"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Panel A: Low-Risk TdP FPR (lower is better)
    b1 = ax1.bar(x - w / 2, fpr_tan70, w, yerr=fpr_tan70_sd, capsize=3, color=c_tan70, label="tan70", error_kw={"lw": 1.0})
    b2 = ax1.bar(x + w / 2, fpr_tan60, w, yerr=fpr_tan60_sd, capsize=3, color=c_tan60, label="tan60", error_kw={"lw": 1.0})
    ax1.set_title("A. Low-Risk TdP False-Positive Rate (↓ Better)")
    ax1.set_ylabel("FPR on Low-Risk CiPA Drugs (n = 9)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 0.58)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, loc="upper right")

    for bars, sds in ((b1, fpr_tan70_sd), (b2, fpr_tan60_sd)):
        for bar, sd in zip(bars, sds):
            h = bar.get_height()
            if h == 0.0:
                ax1.text(bar.get_x() + bar.get_width() / 2, 0.015, "0.00", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1a7f37")
            else:
                ax1.text(bar.get_x() + bar.get_width() / 2, h + sd + 0.014, f"{h:.2f}", ha="center", va="bottom", fontsize=7.3, color="#333333")

    # Panel B: Elevated-vs-Low AUROC (higher is better)
    a1 = ax2.bar(x - w / 2, auc_tan70, w, color=c_tan70, label="tan70")
    a2 = ax2.bar(x + w / 2, auc_tan60, w, color=c_tan60, label="tan60")
    ax2.set_title("B. Clinical TdP AUROC — Elevated vs. Low (↑ Better)")
    ax2.set_ylabel("AUROC on Held-Out FDA CiPA 28")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0.45, 1.02)
    ax2.axhline(0.5, color="#888888", linestyle=":", linewidth=1.0, label="Chance (0.50)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", loc="upper left")

    for bars in (a1, a2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.3, color="#333333")

    fig.suptitle(
        "FDA CiPA 28 Clinical TdP Evaluation (3-Seed Mean Predictions: Seeds 42, 1337, 2026)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig1_clinical_cipa28.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig2_ablation_v1_v2_v3() -> None:
    """Two-panel ablation: pIC50 RMSE recovery (v1->v4) & axiom satisfaction (v1->v3)."""
    stages = [
        "MultiTask\n(no logic)",
        "CiPA-LTN v1\n(slope=1,\nattached)",
        "CiPA-LTN v2\n(slope=4,\ndetached)",
        "CiPA-LTN v3\n(+Axiom 4)",
        "CiPA-LTN v4\n(+masked\npIC50 Ax3)",
    ]

    rmse_herg = np.array([0.7074, 0.9246, 0.8613, 0.8278, 0.7036])
    rmse_herg_sd = np.array([0.0030, 0.1064, 0.0152, 0.0192, 0.0055])
    rmse_nav = np.array([0.6480, 1.0064, 0.7391, 0.7069, 0.6675])
    rmse_nav_sd = np.array([0.0397, 0.4324, 0.0336, 0.0300, 0.0042])
    rmse_cav = np.array([0.8300, 1.7965, 1.0320, 0.9599, 0.8360])
    rmse_cav_sd = np.array([0.0117, 0.8344, 0.0500, 0.0302, 0.0111])

    x = np.arange(len(stages))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2))

    ax1.bar(x - w, rmse_herg, w, yerr=rmse_herg_sd, capsize=3, color="#1f6aa5", label="hERG pIC50", error_kw={"lw": 1.0})
    ax1.bar(x, rmse_nav, w, yerr=rmse_nav_sd, capsize=3, color="#2a9d8f", label="Nav1.5 pIC50", error_kw={"lw": 1.0})
    ax1.bar(x + w, rmse_cav, w, yerr=rmse_cav_sd, capsize=3, color="#d95f02", label="Cav1.2 pIC50", error_kw={"lw": 1.0})
    ax1.set_title("A. Potency Regression Error on tan70 (↓ Better)")
    ax1.set_ylabel("pIC50 RMSE (log₁₀ M)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages)
    ax1.set_ylim(0, 2.90)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, loc="upper right")

    for i, vals in enumerate((rmse_herg, rmse_nav, rmse_cav)):
        offset = (i - 1) * w
        sds = (rmse_herg_sd, rmse_nav_sd, rmse_cav_sd)[i]
        for xi, v, sd in zip(x, vals, sds):
            ax1.text(xi + offset, v + sd + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=6.9, color="#333333")

    # Panel B: Validation axiom satisfaction (v1 -> v2 -> v3 logged from Colab/Kaggle)
    ltn_versions = ["v1\n(slope=1,\nattached)", "v2\n(slope=4,\ndetached)", "v3\n(+Axiom 4)"]
    xl = np.arange(len(ltn_versions))

    sat_total = np.array([
        np.mean([0.7881, 0.5943, 0.6958]),
        np.mean([0.9442, 0.9456, 0.9459]),
        np.mean([0.9438, 0.9439, 0.9470]),
    ])
    sat_ax1 = np.array([
        np.mean([0.9912, 0.9908, 0.9883]),
        np.mean([0.9944, 0.9932, 0.9945]),
        np.mean([0.9775, 0.9761, 0.9804]),
    ])
    sat_ax2 = np.array([
        np.mean([0.9943, 0.9944, 0.9904]),
        np.mean([0.9933, 0.9953, 0.9954]),
        np.mean([0.9962, 0.9966, 0.9976]),
    ])
    sat_ax3 = np.array([
        np.mean([0.6333, 0.2975, 0.4735]),
        np.mean([0.8171, 0.8213, 0.8223]),
        np.mean([0.7860, 0.7861, 0.7963]),
    ])
    sat_ax4_v3 = np.mean([0.9874, 0.9910, 0.9912])

    ax2.plot(xl, sat_total, marker="o", lw=2.3, color="#111111", label="Total SatAgg")
    ax2.plot(xl, sat_ax1, marker="s", lw=1.7, linestyle="--", color="#1f6aa5", label="Axiom 1: Pure hERG → TdP")
    ax2.plot(xl, sat_ax2, marker="^", lw=1.7, linestyle="--", color="#2a9d8f", label="Axiom 2: Cancellation → ¬TdP")
    ax2.plot(xl, sat_ax3, marker="D", lw=1.9, color="#d95f02", label="Axiom 3: Monotonicity / pIC50")
    ax2.scatter([2], [sat_ax4_v3], s=95, marker="*", zorder=5, color="#8e44ad", label="Axiom 4: ¬hERG → ¬TdP (v3)")

    for idx, (xi, v) in enumerate(zip(xl, sat_total)):
        if idx == 0:
            ax2.text(xi, v + 0.028, f"{v:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#111111")
        else:
            ax2.text(xi, v - 0.032, f"{v:.3f}", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#111111")
    for xi, v in zip(xl, sat_ax3):
        ax2.text(xi, v - 0.044, f"{v:.3f}", ha="center", va="top", fontsize=7.4, color="#b54d00")
    ax2.text(2.0, sat_ax4_v3 + 0.025, f"{sat_ax4_v3:.3f}", ha="center", va="bottom", fontsize=7.4, color="#6c3483")

    ax2.set_title("B. Validation Axiom Satisfaction (tan70, v1–v3)")
    ax2.set_ylabel("Fuzzy Truth Value (0–1)")
    ax2.set_xticks(xl)
    ax2.set_xticklabels(ltn_versions)
    ax2.set_ylim(0.32, 1.09)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, loc="lower right", fontsize=8.0)

    fig.suptitle(
        "CiPA-LTN Ablation Progression (tan70, Mean ± SD Across Seeds 42, 1337, 2026)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig2_ablation_v1_v2_v3.{ext}", bbox_inches="tight")
    plt.close(fig)


def make_fig3_case_study_heatmap() -> None:
    """Expanded 10-drug clinical rescue heatmap (exact RESULTS_V4.md tan70 values)."""
    drugs = [
        "verapamil (low)*",
        "loratadine (low)*",
        "tamoxifen (low)*",
        "ranolazine (low)",
        "mexiletine (low)",
        "dofetilide (high)",
        "ibutilide (high)",
        "vandetanib (high)",
        "quinidine (high)",
        "sotalol (high)",
    ]
    cols = [
        "hERG-MLP\nTdP proxy",
        "CiPA-LTN v4\nhERG 10µM",
        "CiPA-LTN v4\nNav1.5",
        "CiPA-LTN v4\nCav1.2",
        "CiPA-LTN v4\nLearned TdP",
        "CiPA-LTN v4\nBiophys. Risk",
    ]
    # Exact values from RESULTS_V4.md Section 3 (tan70, mean across seeds 42, 1337, 2026)
    data = np.array(
        [
            [0.9451, 0.9427, 0.8064, 0.9986, 0.0000, 0.0004],  # verapamil (FP -> rescued!)
            [0.9126, 0.6503, 0.5693, 0.1159, 0.0668, 0.2455],  # loratadine (FP -> rescued!)
            [0.7768, 0.7646, 0.8567, 0.2515, 0.0223, 0.0842],  # tamoxifen (FP -> rescued!)
            [0.0015, 0.0046, 0.0148, 0.2702, 0.0000, 0.0029],  # ranolazine
            [0.0027, 0.0011, 0.1691, 0.1543, 0.0000, 0.0009],  # mexiletine
            [0.9914, 0.9901, 0.0065, 0.1808, 0.8911, 0.8055],  # dofetilide
            [0.9128, 0.9766, 0.0880, 0.3702, 0.5257, 0.5791],  # ibutilide
            [0.7592, 0.9167, 0.0720, 0.0522, 0.7128, 0.8050],  # vandetanib
            [0.2099, 0.2195, 0.0048, 0.1504, 0.0643, 0.1778],  # quinidine
            [0.0090, 0.0142, 0.0032, 0.0101, 0.0010, 0.0140],  # sotalol
        ]
    )

    fig, ax = plt.subplots(figsize=(10.2, 6.2))
    im = ax.imshow(data, cmap="RdYlGn_r", vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, fontsize=9.0)
    ax.set_yticks(np.arange(len(drugs)))
    ax.set_yticklabels(drugs, fontsize=9.6, fontweight="bold")

    ax.axhline(4.5, color="#111111", linewidth=2.2)
    ax.axvline(0.5, color="#111111", linewidth=1.6, linestyle="--")
    ax.axvline(3.5, color="#111111", linewidth=1.6, linestyle="--")

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            text_color = "white" if (val > 0.78 or val < 0.08) else "#111111"
            ax.text(
                j, i, f"{val:.3f}",
                ha="center", va="center",
                fontsize=8.6,
                fontweight="bold" if j in (0, 4, 5) else "normal",
                color=text_color,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Predicted Probability / Risk Score", fontsize=9.5)

    fig.suptitle(
        "10-Drug FDA CiPA Rescue Case Study — CiPA-LTN v4 vs. hERG-MLP (tan70, 3-Seed Mean)",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    ax.set_xlabel("* = All 3 low-risk false positives on hERG-MLP / hERG-LTN v2 (3/9 → 0/9 rescued by CiPA-LTN v4)", fontsize=8.8, labelpad=8)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"fig3_case_study_heatmap.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    make_fig1_clinical_cipa28()
    make_fig2_ablation_v1_v2_v3()
    make_fig3_case_study_heatmap()
    print(f"Generated polished v4 figures in {FIG_DIR}:")
    for path in sorted(FIG_DIR.glob("*")):
        print(f"  - {path.name} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
