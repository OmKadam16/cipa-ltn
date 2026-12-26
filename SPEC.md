# SPEC.md — CiPA-LTN: Multi-Channel Neuro-Symbolic Cardiac Safety

## 1. Research Objective
Extend AI.MED Lab's single-channel `hERG-LTN` (Hossain, Abir, Chen, IEEE BIBM 2025)
into a multi-channel CiPA neuro-symbolic framework (`CiPA-LTN`) predicting hERG (IKr),
Nav1.5 (SCN5A), and Cav1.2 (CACNA1C) block with differentiable biophysical logic rules
to eliminate false-positive Torsades de Pointes (TdP) flags on balanced multi-channel
drugs (e.g., verapamil, ranolazine).

## 2. Data & Strict Anti-Leakage Rules
- Primary multi-channel dataset: Auto-fetch `AppliedScientific/CardioSafe-benchmark`
  (hERG, Nav1.5, Cav1.2 labels with Tanimoto-controlled splits: `tan70` and `tan60`).
- Clinical clinical-risk evaluation set: FDA CiPA 28 reference drugs (High / Intermediate /
  Low TdP clinical risk) mapped to canonical RDKit SMILES.
- HARD RULE: Deduplicate all CiPA 28 drugs (and Tanimoto >= 0.85 analogs) from the
  training set before training any model. Log exact molecule counts before/after filtering.
- HARD RULE: Never report random-split numbers as primary results. All primary metrics
  must use `tan70` / `tan60` (or Bemis-Murcko scaffold) splits across 3 fixed seeds (42, 1337, 2026).

## 3. Models to Compare (Identical Features & Splits)
1. `Baseline-1 (hERG-Only MLP / GBDT)`: Single-channel hERG classifier on Morgan + RDKit
   physicochemical descriptors + ChemBERTa/MolFormer frozen embeddings.
2. `Baseline-2 (hERG-LTN Reproduction)`: Single-channel Logic Tensor Network (`LTNtorch`)
   trained only on hERG labels + basic chemical/threshold axioms.
3. `Baseline-3 (Multi-Task NN, No Logic)`: Shared-trunk multi-task network jointly predicting
   pIC50 / binary block for hERG, Nav1.5, and Cav1.2 (masked loss for missing channel labels).
4. `CiPA-LTN (Ours)`: Multi-task backbone + differentiable `LTNtorch` biophysical rules:
   - Axiom 1 (Pure hERG Risk): High hERG block AND low Nav1.5/Cav1.2 block -> High TdP risk.
   - Axiom 2 (Inward-Outward Cancellation): High hERG block AND strong Cav1.2 or Nav1.5
     block -> Attenuated TdP risk (prevents false positives on verapamil/ranolazine).
   - Axiom 3 (Monotonicity / Potency Consistency): Higher predicted pIC50 implies higher
     block probability across potency thresholds (1 uM vs. 10 uM).

## 4. Required Deliverables & Metrics
- Per-channel AUROC, AUPRC, and Brier calibration score on `tan70` and `tan60` splits.
- Clinical TdP False-Positive Rate (FPR) and Macro-F1 on the held-out CiPA 28 drugs.
- Explicit case-study table showing predicted channel blocks + TdP risk for:
  verapamil, ranolazine, dofetilide, sotalol, quinidine, and mexiletine.
- All training scripts must run via CLI (`python src/train.py --model cipa_ltn --seed 42`)
  and save metrics/checkpoints to `results/` (syncable to Google Drive or GitHub).