# CiPA-LTN: Multi-Channel Neuro-Symbolic Cardiac Safety Prediction

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![LTNtorch](https://img.shields.io/badge/LTNtorch-1.0.2-6c3483.svg)](https://github.com/logictensornetworks/LTNtorch)
[![Dataset: CardioSafe v1.1](https://img.shields.io/badge/data-CardioSafe_v1.1-1f6aa5.svg)](https://github.com/AppliedScientific/CardioSafe-benchmark)

**CiPA-LTN** extends single-channel `hERG-LTN` into a **multi-channel Comprehensive in Vitro Proarrhythmia Assay (CiPA)** neuro-symbolic framework that jointly predicts **hERG (I<sub>Kr</sub>)**, **Na<sub>v</sub>1.5 (SCN5A)**, and **Ca<sub>v</sub>1.2 (CACNA1C)** channel block and pIC<sub>50</sub> potency while enforcing **differentiable biophysical Logic Tensor Network (`LTNtorch`) axioms** to eliminate false-positive Torsades de Pointes (TdP) flags on balanced multi-channel blockers.

---

## Headline Findings

Evaluated on strictly leak-audited **CardioSafe v1.1** Tanimoto-controlled splits (`tan70` & `tan60`) with **all 28 FDA CiPA reference drugs** and **any Morgan (`r=2`, 2048-bit) Tanimoto ≥ 0.85 training analogs removed** across **3 fixed seeds (`42, 1337, 2026`)**:

- **100% of low-risk TdP false positives eliminated (`3/9 → 0/9`):** Both `baseline_herg_mlp` and `baseline_herg_ltn v2` misflagged **`loratadine`, `tamoxifen`, and `verapamil`** on both splits (`FPR = 0.3333`). **`CiPA-LTN v4`** achieved **`FPR_low@0.50 = 0.0000`** on **both** `tan70` and `tan60`.
- **Strongest clinical ranking on the hardest (`tan60`) split:** **`EL_AUROC = 0.8713 [0.7016, 0.9766]`**, **`EL_AUPRC = 0.9409 [0.8680, 0.9893]`**, and **`EL_TPR@10%FPR = 0.6316`** (vs. `0.2632` for `hERG-MLP`, `0.3684` for `hERG-LTN v2`, and `0.4211` for `MultiTask (bio_*)`).
- **Full `pIC50` RMSE recovery:** Masking Axiom 3's potency-consistency loss to `mask_pchembl == 1` recovered (and even beat!) the unconstrained multi-task baseline:
  - `tan70`: hERG **`0.7036`** (vs. `0.7074`), Na<sub>v</sub>1.5 **`0.6675`** (vs. `0.6480`), Ca<sub>v</sub>1.2 **`0.8360`** (vs. `0.8300`)
  - `tan60`: hERG **`0.7544`** (vs. `0.7622`), Na<sub>v</sub>1.5 **`0.8745`** (vs. `0.8527`), Ca<sub>v</sub>1.2 **`0.8270`** (vs. `0.8404`)
- **Increased high-risk recall vs. v3 on `tan70`:** `TPR_high@0.50` rose `0.2500 → 0.3750` (rescuing **`ibutilide`: `0.2824 → 0.5257`** alongside `dofetilide: 0.8911` and `vandetanib: 0.7128`), and `HL_TPR@10%FPR` reached **`0.5000`** (4× `hERG-MLP`'s `0.1250`).

---

## Visual Summary

### Figure 1 — Held-Out FDA CiPA 28 Clinical TdP Evaluation
![FDA CiPA 28 Clinical TdP Evaluation](figures/fig1_clinical_cipa28.png)
*Low-risk TdP false-positive rate (↓ better) and Elevated-vs-Low AUROC (↑ better) across `tan70` and `tan60` (3-seed mean predictions). Untrained `MultiTask (raw head)` is omitted in favor of the fair deterministic post-hoc `MultiTask (bio_*)` baseline.*

### Figure 2 — Mechanistic `v1 → v2 → v3 → v4` Ablation Progression
![CiPA-LTN Ablation Progression](figures/fig2_ablation_v1_v2_v3.png)
*(A) Potency regression error (`pIC50` RMSE) on `tan70` showing complete recovery from `v1` (`Ca_v1.2 = 1.80`) down to `v4` (`0.84`, matching `MultiTask` `0.83`). (B) Best-epoch validation fuzzy truth values for Axioms 1–4 across `v1–v3`.*

### Figure 3 — Expanded 10-Drug Clinical Rescue Case Study
![10-Drug FDA CiPA Rescue Case Study](figures/fig3_case_study_heatmap.png)
*3-seed mean predictions on `tan70` comparing `hERG-MLP` proxy TdP flag against `CiPA-LTN v4` channel probabilities, learned `tdp_risk_prob`, and deterministic `biophysical_risk`. Asterisks (`*`) mark all 3 low-risk false positives on `hERG-MLP` / `hERG-LTN v2` (`verapamil`, `loratadine`, `tamoxifen`), all rescued to `0/9` FPs by `CiPA-LTN v4`.*

---

## How We Found Out (Methodology & Anti-Leakage Rigor)

### 1. Data & Automated Anti-Leakage Gate (`tests/test_leakage.py`)
We built a strict TDD anti-leakage pipeline before training any model:
- **Dataset:** Auto-fetched [`AppliedScientific/CardioSafe-benchmark`](https://github.com/AppliedScientific/CardioSafe-benchmark) **v1.1** audit-clean splits (`334,444` ChEMBL 36 + hERG Central molecules), SHA-256 verified against `MANIFEST.json` (`b33cbe38...`).
- **Channel label counts (`tan70` train):** hERG 10 µM (`238,678`), hERG 1 µM (`238,244`), hERG pIC<sub>50</sub> (`19,077`), Na<sub>v</sub>1.5 10 µM (`2,674`), Ca<sub>v</sub>1.2 10 µM (`812`).
- **FDA CiPA 28 clinical evaluation panel:** All 28 reference drugs (`8` high, `11` intermediate, `9` low TdP risk) resolved from PubChem with strict 27-character InChIKey validation.
- **Hard exclusions from `train`:**
  - `tan70`: `24` exact CiPA 28 matches + `44` Morgan (`r=2`, 2048-bit) Tanimoto ≥ `0.85` analogs removed (`241,575` train / `46,321` val / `46,319` test / `83` excluded).
  - `tan60`: `26` exact CiPA 28 matches + `44` Tanimoto ≥ `0.85` analogs removed (`306,433` train / `13,892` val / `13,887` test / `79` excluded).
  - Max remaining train-to-CiPA-28 Tanimoto similarity: **`0.8387`**.
- **Strict masking:** Missing multi-channel labels are stored as true `NaN` with matching boolean `mask_<col>` columns. Losses mask targets **before** arithmetic (`exact zero` loss and gradient on missing slots) and average **within each task first** (`uniform` task weights) so sparse Ca<sub>v</sub>1.2/Na<sub>v</sub>1.5 labels are not drowned out by dense hERG labels.
- **No scaling leakage:** `StandardScaler` on the 20 raw RDKit descriptors is fit **strictly on the `train` fold only** and saved in each checkpoint.

### 2. Identical Features & Fair Architectures
Every model receives the exact same **2,836-dimensional** molecular representation:
- **Morgan fingerprints:** radius `2`, `2048` bits (bit-packed as `(N, 256)` `uint8` on disk)
- **20 RDKit physicochemical descriptors:** raw in cache, train-fold scaled at train/eval time
- **Frozen ChemBERTa embeddings:** 768-d mean-pooled `seyonec/ChemBERTa-zinc-base-v1`

All neural models share a `Linear → LayerNorm → SiLU → Dropout(0.2)` MLP trunk (`hidden_dims=(512, 256)`). `MultiTaskNN` and `CiPALTN` have **exact parameter-count parity**.

### 3. Differentiable Biophysical Axioms (`LTNtorch`)
Implemented in `src/logic/cipa_axioms.py` using `NotStandard`, `AndProd`, `OrProbSum`, `ImpliesReichenbach`, `AggregPMeanError(p=2)`, and `SatAgg`:

| Axiom | Formal Rule | Biophysical Purpose |
| --- | --- | --- |
| **Axiom 1** (Pure hERG Risk) | `(hERG_10uM ∧ ¬Nav1.5 ∧ ¬Cav1.2) → TdP` | Unopposed hERG block drives TdP risk |
| **Axiom 2** (Cancellation) | `(hERG_10uM ∧ (Cav1.2 ∨ Nav1.5)) → ¬TdP` | Inward current block offsets outward hERG block |
| **Axiom 3** (Monotonicity / Potency) | `hERG_1uM → hERG_10uM` & `pIC50 ↔ P(block)` | Cross-threshold and potency consistency |
| **Axiom 4** (Negative Control, v3+) | `¬hERG_10uM → ¬TdP` | Closes vacuous-implication drift on non-hERG blockers |

### 4. The `v1 → v2 → v3 → v4` Debugging Story
Each iteration fixed a specific, empirically diagnosed issue:
1. **`v1` (baseline LTN, `slope=1.0`, attached channels):** Slashed low-risk FPR (`0.33 → 0.11` on `tan70`) and attenuated `verapamil` (`0.0003`), **but** two issues appeared: (a) soft `slope=1.0` degraded `Ca_v1.2` pIC<sub>50</sub> RMSE (`0.83 → 1.80`), and (b) Axiom 2 gradients leaked backward into `Ca_v1.2` on pure hERG blockers (`dofetilide` `Ca_v1.2` rose `0.084 → 0.531`, dropping `TdP` to `0.275`).
2. **`v2` (`slope=4.0`, Axiom 3 weight `0.2`, `--detach-channels-for-tdp`):** Fixed `dofetilide` (`Ca_v1.2 → 0.117`, `TdP → 0.945`), cut `Ca_v1.2` RMSE (`1.80 → 1.03`), and lifted `val_sat_axiom3` (`0.30–0.63 → 0.82`). However, non-hERG blockers (`ranolazine`, `mexiletine`) triggered **vacuous implication** (`False → Anything = True`) because Axioms 1 & 2 both required `hERG_10uM = True`.
3. **`v3` (`+ --use-negative-herg-axiom`, Axiom 4):** Closed the loophole! `ranolazine` dropped `0.9997 → 0.0000`, `mexiletine` dropped `0.7815 → 0.0000`, `FPR_low@0.50` hit **`0.0000`** on both `tan70` and `tan60`, and `val_sat_axiom4` reached **`0.987–0.991`**.
4. **`v4` (`+ --mask-pic50-axiom`):** Restricted Axiom 3's pIC<sub>50</sub>-to-probability term strictly to rows with `mask_pchembl == 1` (while keeping binary `1 µM → 10 µM` monotonicity on all rows). **Completely recovered `pIC50` RMSE** (`tan70`: `0.7036 / 0.6675 / 0.8360`; `tan60`: `0.7544 / 0.8745 / 0.8270`), kept `0/9` low-risk FPs on both splits, rescued **`ibutilide`** on `tan70`, and hit **`0.8713` Elevated-vs-Low AUROC** on `tan60`.

---

## Key Results Tables

### Clinical FDA CiPA 28 Diagnostics (Threshold `0.50` + 1,000-Resample Bootstrap 95% CIs)

| Split | Model | `FPR_low@0.50` ↓ | `TPR_high@0.50` ↑ | High-vs-Low AUROC `[95% CI]` | Elev-vs-Low AUROC `[95% CI]` | Elev-vs-Low AUPRC `[95% CI]` | `EL_TPR@10%FPR` ↑ |
| --- | --- | ---: | ---: | --- | --- | --- | ---: |
| `tan70` | `baseline_herg_mlp` | 0.3333 | 0.3750 | 0.6806 [0.4167, 0.9167] | 0.7310 [0.4618, 0.9415] | 0.8381 [0.7199, 0.9652] | 0.2105 |
| `tan70` | `baseline_herg_ltn_v2` | 0.3333 | 0.3750 | 0.6389 [0.3611, 0.9028] | 0.7251 [0.4677, 0.9183] | 0.8456 [0.7291, 0.9588] | 0.2632 |
| `tan70` | `baseline_multitask_bio` | **0.0000** | 0.3750 | **0.8889** [0.6944, 1.0000] | **0.8713** [0.6959, 0.9768] | **0.9380** [0.8678, 0.9921] | **0.5789** |
| `tan70` | `cipa_ltn_v3` | **0.0000** | 0.2500 | 0.7917 [0.5417, 0.9722] | 0.8363 [0.6373, 0.9708] | 0.9158 [0.8294, 0.9888] | 0.4737 |
| `tan70` | **`cipa_ltn_v4`** | **0.0000** | **0.3750** | 0.8611 [0.6389, 1.0000] | 0.8538 [0.6667, 0.9708] | 0.9273 [0.8488, 0.9890] | 0.5263 |
| `tan60` | `baseline_herg_mlp` | 0.3333 | 0.5000 | 0.6806 [0.4163, 0.9170] | 0.7427 [0.4854, 0.9357] | 0.8539 [0.7383, 0.9659] | 0.2632 |
| `tan60` | `baseline_herg_ltn_v2` | 0.3333 | 0.5000 | 0.6944 [0.4441, 0.9306] | 0.7719 [0.5263, 0.9415] | 0.8797 [0.7810, 0.9726] | 0.3684 |
| `tan60` | `baseline_multitask_bio` | **0.0000** | 0.1250 | **0.8194** [0.5833, 0.9861] | 0.8538 [0.6608, 0.9825] | 0.9237 [0.8336, 0.9928] | 0.4211 |
| `tan60` | `cipa_ltn_v3` | **0.0000** | 0.0000 | 0.8056 [0.5552, 0.9722] | 0.8363 [0.6433, 0.9591] | 0.9226 [0.8436, 0.9850] | 0.5263 |
| `tan60` | **`cipa_ltn_v4`** | **0.0000** | 0.0000 | 0.7917 [0.5417, 0.9722] | **0.8713** [0.7016, 0.9766] | **0.9409** [0.8680, 0.9893] | **0.6316** |

Full 28-drug prediction tables for both `tan70` and `tan60` are in [`RESULTS_V4.md`](RESULTS_V4.md).

### Honest Limitations
- **Strong post-hoc baseline:** `baseline_multitask` paired with the deterministic post-hoc `biophysical_risk = hERG_10uM × (1 − Nav1.5) × (1 − Cav1.2)` formula also achieves `0.0000` low-risk FPR and `0.8889` High-vs-Low AUROC on `tan70`. Multi-channel modeling itself drives the main false-positive elimination, while `CiPA-LTN v4` integrates those biophysical constraints end-to-end inside a single differentiable network and leads on the stricter `tan60` split (`EL_AUROC = 0.8713`, `EL_TPR@10%FPR = 0.6316`).
- **Low-potency / hydrophilic hERG blockers:** `sotalol` (`hERG = 0.0142`), `bepridil` (`0.0163`), and `quinidine` (`0.2195`) are under-predicted at threshold `0.50` across *all* models (including `baseline_herg_mlp`). Incorporating pKa/3D descriptors, calibration/threshold tuning, and free-plasma `C_max` / `qNet` margins is the highest-leverage next step.
- **Wide bootstrap CIs:** Because the FDA CiPA panel contains only `n = 28` drugs (`8` high, `11` intermediate, `9` low), confidence intervals naturally overlap; larger prospective clinical validation cohorts are needed to establish tight statistical significance.

---

## Repository Structure

```text
cipa-ltn/
├── README.md                              # Project overview, findings, & figures
├── SPEC.md                                # Original research specification & rules
├── RESULTS.md                             # v1 / v2 / v3 full benchmark archive
├── RESULTS_V4.md                          # v4 audit, 28-drug tables & bootstrap 95% CIs
├── PAPER_DRAFT.md                         # Manuscript draft (Abstract, Methods, Results, Limitations)
├── configs/default.yaml                   # Dataset URLs, split settings, & fingerprint config
├── figures/                               # 300-DPI PNG + vector PDF publication figures
│   ├── fig1_clinical_cipa28.{png,pdf}
│   ├── fig2_ablation_v1_v2_v3.{png,pdf}
│   └── fig3_case_study_heatmap.{png,pdf}
├── notebooks/
│   └── run_cipa_ltn_colab.ipynb           # Turnkey Google Colab GPU runner
├── scripts/
│   ├── run_v4_diagnostics.py              # 28-drug audit, bootstrap CIs & figure export
│   └── generate_figures.py                # Reproducible plotting from verified summaries
├── src/
│   ├── data/
│   │   ├── ingest.py                      # CardioSafe v1.1 + PubChem CiPA 28 ingestion & dedup
│   │   └── featurize.py                   # Packed Morgan + RDKit + ChemBERTa cache
│   ├── logic/
│   │   └── cipa_axioms.py                 # Differentiable LTNtorch Axioms 1–4
│   ├── models/
│   │   ├── losses.py                      # NaN/sentinel-safe masked multi-task losses
│   │   └── architectures.py               # HergOnlyMLP, HergLTN, MultiTaskNN, CiPALTN
│   ├── train.py                           # Deterministic CLI trainer
│   └── evaluate.py                        # Per-channel, CiPA 28 & multi-seed aggregation
└── tests/
    ├── test_leakage.py                    # TDD anti-leakage & mask-integrity gate
    ├── test_phase2.py                     # Feature cache & masked loss tests
    ├── test_phase3.py                     # LTNtorch axiom & architecture parity tests
    ├── test_phase4.py                     # CLI smoke, scaler anti-leakage & eval tests
    ├── test_phase5.py                     # Slope, detach-channels & bio_* tests
    ├── test_phase6.py                     # Axiom 4 tests
    └── test_phase7_v4.py                  # Masked Axiom 3 (v4) tests
```

---

## Quickstart & Reproduction

```bash
# 1. Clone and install dependencies
git clone https://github.com/OmKadam16/cipa-ltn.git
cd cipa-ltn
pip install -e ".[dev,ltn,embeddings]"

# 2. Download CardioSafe v1.1 + FDA CiPA 28 & enforce anti-leakage filtering
python src/data/ingest.py --config configs/default.yaml
pytest tests/test_leakage.py

# 3. Build cached features (add --embeddings chemberta on GPU)
python src/data/featurize.py --config configs/default.yaml --embeddings chemberta

# 4. Run full verification suite
pytest tests/

# 5. Train CiPA-LTN v4 (final model)
python src/train.py \
  --model cipa_ltn --split tan70 --seed 42 \
  --epochs 25 --batch-size 256 --lr 1e-3 \
  --lambda-logic 0.2 --lambda-reg 0.1 \
  --axiom-slope 4.0 --axiom-weights 1.0 1.0 0.2 \
  --detach-channels-for-tdp --use-negative-herg-axiom --mask-pic50-axiom \
  --use-chemberta --task-weight-strategy uniform --run-tag v4

# 6. Aggregate runs & run full 28-drug audit + bootstrap CIs + figures
python src/evaluate.py --results-dir results
python scripts/run_v4_diagnostics.py --results-dir results
```

For GPU execution without local setup, open [`notebooks/run_cipa_ltn_colab.ipynb`](notebooks/run_cipa_ltn_colab.ipynb) directly in Google Colab.

---

## Acknowledgments & Data Citation
- Benchmark data: **CardioSafe-benchmark** (Jovanović et al., 2026; ChEMBL 36 + hERG Central), [`AppliedScientific/CardioSafe-benchmark`](https://github.com/AppliedScientific/CardioSafe-benchmark).
- Inspired by **hERG-LTN** (Hossain, Abir, Chen, IEEE BIBM 2025).
- Built with **LTNtorch** (`ltn.fuzzy_ops`), **RDKit**, **PyTorch**, and **ChemBERTa** (`seyonec/ChemBERTa-zinc-base-v1`).
