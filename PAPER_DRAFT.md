# CiPA-LTN: Differentiable Multi-Channel Biophysical Logic for Leak-Audited Cardiac Safety Prediction

## Abstract
Single-channel hERG (I_Kr) inhibition models systematically generate false-positive Torsades de Pointes (TdP) flags on balanced multi-channel blockers such as verapamil, whose inward Ca_v1.2 and Na_v1.5 block offsets outward hERG block. We extend single-channel `hERG-LTN` to **CiPA-LTN**, a multi-task neuro-symbolic framework that jointly predicts hERG, Na_v1.5, and Ca_v1.2 block probabilities and pIC₅₀ potencies while enforcing four differentiable biophysical Logic Tensor Network (`LTNtorch`) axioms: (1) pure hERG risk, (2) inward–outward current cancellation, (3) cross-threshold potency monotonicity, and (4) a non-hERG negative-control axiom preventing vacuous-implication drift. Evaluated on reverse-leak-audited **CardioSafe v1.1** Tanimoto-controlled splits (`tan70`, `tan60`) with strict removal of all 28 FDA CiPA reference drugs and any Morgan (`r = 2`, 2048-bit) Tanimoto ≥ 0.85 training analogs across three fixed seeds (42, 1337, 2026), **CiPA-LTN v3** eliminates **100% of low-risk TdP false positives** (`0.0000 ± 0.0000` FPR on both `tan70` and `tan60`, vs. `0.3333 ± 0.0000` for single-channel hERG-MLP and hERG-LTN v2), achieves **`0.8674 ± 0.0236` Elevated-vs-Low AUROC** on the strictest `tan60` split, attenuates verapamil from `0.9451` to `0.0001`, and reaches `0.9438–0.9470` overall fuzzy axiom satisfaction.

---

## 1. Methods

### 1.1 Dataset, Standardization, and Strict Anti-Leakage Protocol
We use the **CardioSafe v1.1** audit-clean benchmark (`AppliedScientific/CardioSafe-benchmark`), containing 334,444 ChEMBL 36 + hERG Central compounds with NaN-sparse multi-channel labels:
- **hERG**: 331,127 labeled at 10 µM (`11,881` blockers), 330,541 at 1 µM, 23,787 `pIC50`
- **Na_v1.5**: 3,160 labeled at 10 µM (`1,240` blockers), 2,855 `pIC50`
- **Ca_v1.2**: 1,138 labeled at 10 µM (`548` blockers), 997 `pIC50`

File integrity was verified via SHA-256 against `MANIFEST.json`. All molecules and the **FDA CiPA 28 reference drug panel** (`8` high, `11` intermediate, `9` low TdP risk; resolved via PubChem with strict 27-character InChIKey validation) were standardized via RDKit (`LargestFragmentChooser` → `Uncharger` → `SanitizeMol` → canonical SMILES). Prior to model training, we enforced automated TDD anti-leakage checks (`tests/test_leakage.py`):
1. Zero canonical SMILES overlap between `train` and `val`/`test`.
2. Complete exclusion from `train` of all exact FDA CiPA 28 matches (`24` rows in `tan70`, `26` in `tan60`) and all structural analogs with Morgan (`r = 2`, 2048-bit) Tanimoto ≥ `0.85` (`44` additional rows in each split). Maximum remaining train-to-CiPA-28 Tanimoto similarity was `0.8387`.
3. True `NaN` missingness with matching boolean `mask_<col>` arrays, verified to contribute exact zero loss and zero gradient in masked multi-task losses.

Final split sizes after deduplication and anti-leakage filtering:
- **`tan70`**: `241,575` train / `46,321` val / `46,319` test / `83` excluded
- **`tan60`**: `306,433` train / `13,892` val / `13,887` test / `79` excluded

### 1.2 Shared Molecular Features & Architectures
All four compared models receive identical 2,836-dimensional feature vectors:
- **Morgan fingerprints**: radius `2`, `2048` bits (bit-packed in cache for fast I/O)
- **20 RDKit physicochemical descriptors**: raw unscaled in cache; `StandardScaler` fitted **strictly on the `train` fold** only
- **Frozen ChemBERTa embeddings**: 768-d mean-pooled representations from `seyonec/ChemBERTa-zinc-base-v1`

All neural architectures share an identical `Linear → LayerNorm → SiLU → Dropout(0.2)` MLP trunk (`hidden_dims = (512, 256)`). `LayerNorm` ensures identical behavior at arbitrary batch sizes (including single-drug clinical evaluation). `MultiTaskNN` and `CiPALTN` have **exact parameter-count parity** for an apples-to-apples comparison.

- **`baseline_herg_mlp`**: hERG-only binary (`10 µM`, `1 µM`) + `pIC50` heads
- **`baseline_herg_ltn`**: `hERG-MLP` + single-channel hERG threshold/potency LTN axioms
- **`baseline_multitask`**: shared trunk predicting all 4 binary heads, 3 `pIC50` heads, and an auxiliary `tdp_risk_prob` head (evaluated both via its raw head and via a strong post-hoc deterministic cancellation score `biophysical_risk = hERG_10µM × (1 − Na_v1.5) × (1 − Ca_v1.2)`)
- **`cipa_ltn` (Ours)**: identical backbone to `MultiTaskNN` trained end-to-end with differentiable `LTNtorch` biophysical axioms

### 1.3 Masked Multi-Task Loss & Differentiable Biophysical Axioms
Missing multi-channel labels are masked **before** arithmetic (`safe_targets = where(mask > 0, targets, 0)`), and losses are averaged **within each task first** (`uniform` task weights across active heads) so sparse Ca_v1.2 and Na_v1.5 labels are not drowned out by dense hERG labels. The total objective is:

$$\mathcal{L} = \mathcal{L}_{\text{BCE}}^{\text{masked}} + \lambda_{\text{reg}}\mathcal{L}_{\text{MSE}}^{\text{masked}} + \lambda_{\text{logic}}(1 - \text{SatAgg}(\mathcal{A}))$$

with $\lambda_{\text{reg}} = 0.1$, $\lambda_{\text{logic}} = 0.2$, `AndProd`, `OrProbSum`, `NotStandard`, `ImpliesReichenbach`, and `AggregPMeanError(p=2)` in `LTNtorch`:

- **Axiom 1 (Pure hERG Risk):** $\forall x:\; (\text{hERG}_{10\mu M}(x) \land \neg \text{Na}_{v}1.5(x) \land \neg \text{Ca}_{v}1.2(x)) \rightarrow \text{TdP}(x)$
- **Axiom 2 (Inward–Outward Cancellation):** $\forall x:\; (\text{hERG}_{10\mu M}(x) \land (\text{Ca}_{v}1.2(x) \lor \text{Na}_{v}1.5(x))) \rightarrow \neg \text{TdP}(x)$
- **Axiom 3 (Potency / Threshold Monotonicity):** $\forall x:\; (\text{hERG}_{1\mu M}(x) \rightarrow \text{hERG}_{10\mu M}(x))$ plus per-channel equivalence between block probability and $\sigma(s \cdot (\text{pIC}_{50} - c))$ ($c = 5.0$ for 10 µM, $6.0$ for hERG 1 µM)
- **Axiom 4 (Negative hERG Control, v3):** $\forall x:\; \neg \text{hERG}_{10\mu M}(x) \rightarrow \neg \text{TdP}(x)$

Training used AdamW (`lr = 1e-3`, `weight_decay = 1e-4`, `batch_size = 256`, `25` epochs), selecting the best checkpoint by mean active-channel validation AUROC across fixed seeds `{42, 1337, 2026}`.

---

## 2. Results

### 2.1 Clinical TdP Risk Stratification on Held-Out FDA CiPA 28
Across 3 seeds (`Figure 1`), **CiPA-LTN v3** eliminates **all low-risk TdP false positives** on both Tanimoto-controlled splits (`tdp_fpr_low_risk = 0.0000 ± 0.0000`), compared to `0.3333 ± 0.0000` (3/9 low-risk drugs misflagged) for both `baseline_herg_mlp` and `baseline_herg_ltn v2`. On the stricter, harder **`tan60`** split, `cipa_ltn v3` achieves the **highest Elevated-vs-Low AUROC overall (`0.8674 ± 0.0236`)**, outperforming `hERG-MLP` (`0.7505`), `hERG-LTN v2` (`0.7641`), and `MultiTaskNN + post-hoc biophysical_risk` (`0.8265`).

### 2.2 Per-Channel Predictive Performance & Calibration
On `tan70`, `cipa_ltn v3` maintains strong multi-channel discrimination and delivers the **best probability calibration** on hERG and Na_v1.5:
- `herg_blocker_10um`: AUROC `0.9053 ± 0.0011`, Brier **`0.0147 ± 0.0002`**
- `herg_blocker_1um`: AUROC `0.9418 ± 0.0036`, Brier **`0.0038 ± 0.0000`**
- `nav15_blocker`: AUROC `0.8267 ± 0.0037`, AUPRC **`0.6838 ± 0.0065`**, Brier **`0.1680 ± 0.0151`**
- `cav12_blocker`: AUROC `0.8411 ± 0.0050`, Brier `0.1519 ± 0.0066` (vs. `0.1730` for `baseline_multitask`)

On the harder `tan60` split, `cipa_ltn v3` achieves the best secondary-channel AUROCs (`nav15 = 0.7840 ± 0.0204`, `cav12 = 0.7518 ± 0.0385`).

### 2.3 Mechanistic `v1 → v2 → v3` Ablation (`Figure 2`)
Each iteration targeted an empirically diagnosed failure mode:
1. **`v1 → v2` (Sharper sigmoid `slope: 1.0 → 4.0`, Axiom 3 weight `0.2`, detached channel probabilities in Axioms 1 & 2):**
   - `cav12_pchembl` RMSE dropped from **`1.7965 → 1.0320`**, `nav15_pchembl` from `1.0064 → 0.7391`, `herg_pchembl` from `0.9246 → 0.8613`, and `val_sat_axiom3` rose from `0.298–0.633` to **`0.817–0.822`**.
   - Detaching channel probabilities stopped inward-current gradient leakage from inflating `Cav1.2` on pure hERG blockers, restoring **dofetilide** from `Cav1.2 = 0.5314 / TdP = 0.2746` (`v1`) to `Cav1.2 = 0.1169 / TdP = 0.9452` (`v2`).
2. **`v2 → v3` (Adding Axiom 4: `¬hERG_10µM → ¬TdP`):**
   - In `v2`, non-hERG blockers satisfied Axioms 1 & 2 vacuously (`False → Anything = True`), causing `ranolazine` (`TdP = 0.9997`) and `mexiletine` (`TdP = 0.7815`) to drift upward.
   - Adding Axiom 4 achieved `val_sat_axiom4 = 0.9874–0.9912`, collapsed `ranolazine` and `mexiletine` to **`TdP = 0.0000`**, reduced low-risk FPR from `0.4074 → 0.0000` (`tan70`) and `0.2222 → 0.0000` (`tan60`), and further improved all three `pIC50` RMSEs (`hERG = 0.8278`, `Na_v1.5 = 0.7069`, `Ca_v1.2 = 0.9599`).

### 2.4 Six-Drug Clinical Case Study (`Figure 3`)
On `tan70` (mean across 3 seeds), `cipa_ltn v3` correctly separates balanced/low-risk drugs (`verapamil`: `0.0001`, `ranolazine`: `0.0000`, `mexiletine`: `0.0000`) from the prototypical pure hERG blocker (`dofetilide`: `0.9481`). In contrast, `hERG-MLP` misflags `verapamil` at `0.9451`.

---

## 3. Discussion & Limitations
- **Strong post-hoc baseline:** `baseline_multitask` combined with the deterministic post-hoc `biophysical_risk` score also achieves `0.0000` low-risk FPR and strong `tan70` AUROC (`0.8704` High-vs-Low). This demonstrates that multi-channel modeling itself drives the primary false-positive reduction, while `CiPA-LTN` provides a unified, end-to-end differentiable neuro-symbolic architecture that outperforms the post-hoc baseline on the stricter `tan60` split (`0.8674` vs. `0.8265`).
- **Upstream hERG sensitivity on hydrophilic/low-potency drugs:** Both `sotalol` (`hERG = 0.0144`) and `quinidine` (`hERG = 0.1418`) are under-predicted at the `0.50` threshold across *all* models (including `baseline_herg_mlp`: `0.0090` and `0.2099`). Future work should combine `CiPA-LTN` with pKa/3D conformer descriptors, calibration/threshold optimization, and clinical free-plasma exposure margins (`C_max` / `qNet`).
- **Exploratory I_Ks head:** `iks_blocker` (`n = 115`) was excluded from primary multi-task training and logic rules due to extreme sparsity; incorporating larger KCNQ1 assays is a natural extension.

---

## Figure Captions
- **Figure 1 (`figures/fig1_clinical_cipa28.png`):** Held-out FDA CiPA 28 clinical evaluation across `tan70` and `tan60` splits (mean ± SD across 3 fixed seeds). (A) Low-risk TdP false-positive rate (lower is better); (B) Elevated-vs-Low AUROC (higher is better).
- **Figure 2 (`figures/fig2_ablation_v1_v2_v3.png`):** `v1 → v2 → v3` ablation progression on `tan70`. (A) `pIC50` RMSE across hERG, Na_v1.5, and Ca_v1.2 relative to the unconstrained multi-task baseline; (B) Best-epoch validation fuzzy truth values for each biophysical axiom.
- **Figure 3 (`figures/fig3_case_study_heatmap.png`):** Six-drug clinical case study heatmap (`tan70`, mean across 3 seeds) comparing `hERG-MLP` proxy TdP flag against `CiPA-LTN v3` channel block probabilities, learned `tdp_risk_prob`, and deterministic `biophysical_risk`.
