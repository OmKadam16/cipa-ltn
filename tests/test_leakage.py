"""Anti-leakage and label-masking test suite for CiPA-LTN (TDD).

These tests MUST pass after `src/data/ingest.py` generates the processed
Parquet datasets and MUST fail if:
  1. Any canonical SMILES appears in both `train` and `test` (or `train` and
     `val`) splits.
  2. Any of the FDA CiPA 28 reference drugs—or any structural analog with
     Morgan (radius=2, 2048-bit) Tanimoto similarity >= 0.85—appears in
     the `train` fold.
  3. Missing multi-channel labels can leak into loss computation without
     masking (sentinel values, missing/mismatched `mask_<col>` columns, or
     loss/gradient sensitivity to unmasked missing slots).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TAN70_PATH = PROCESSED_DIR / "cardiosafe_tan70.parquet"
TAN60_PATH = PROCESSED_DIR / "cardiosafe_tan60.parquet"
CIPA28_PATH = PROCESSED_DIR / "cipa28.parquet"

BINARY_LABEL_COLS = (
    "herg_blocker_10um",
    "herg_blocker_1um",
    "nav15_blocker",
    "cav12_blocker",
)
REGRESSION_LABEL_COLS = (
    "herg_pchembl",
    "nav15_pchembl",
    "cav12_pchembl",
)
ALL_LABEL_COLS = REGRESSION_LABEL_COLS + BINARY_LABEL_COLS

CIPA_TANIMOTO_CUTOFF = 0.85
MORGAN_RADIUS = 2
MORGAN_NBITS = 2048


# ---------------------------------------------------------------------------
# Reusable anti-leakage verification helpers
# ---------------------------------------------------------------------------


def find_smiles_overlap(df: pd.DataFrame, fold_a: str, fold_b: str) -> set[str]:
    """Return canonical SMILES present in both `fold_a` and `fold_b`."""
    smiles_a = set(df.loc[df["fold"] == fold_a, "smiles"].dropna().astype(str))
    smiles_b = set(df.loc[df["fold"] == fold_b, "smiles"].dropna().astype(str))
    return smiles_a & smiles_b


def _morgan_fingerprint(smiles: str):
    """Compute Morgan r=2, 2048-bit fingerprint using RDKit."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(
        mol, radius=MORGAN_RADIUS, nBits=MORGAN_NBITS
    )


def find_cipa_analog_leaks(
    train_smiles: Iterable[str],
    cipa_smiles: Iterable[str],
    cutoff: float = CIPA_TANIMOTO_CUTOFF,
) -> list[tuple[str, str, float]]:
    """Return `(train_smi, cipa_smi, tanimoto)` for any pair with Tanimoto >= cutoff."""
    from rdkit import DataStructs

    cipa_fps: list[tuple[str, object]] = []
    for smi in cipa_smiles:
        fp = _morgan_fingerprint(smi)
        if fp is None:
            raise ValueError(f"Invalid CiPA 28 SMILES: {smi!r}")
        cipa_fps.append((smi, fp))

    leaks: list[tuple[str, str, float]] = []
    cipa_fp_only = [fp for _, fp in cipa_fps]

    for tr_smi in train_smiles:
        tr_fp = _morgan_fingerprint(tr_smi)
        if tr_fp is None:
            continue
        sims = DataStructs.BulkTanimotoSimilarity(tr_fp, cipa_fp_only)
        max_idx = int(np.argmax(sims))
        max_sim = float(sims[max_idx])
        if max_sim >= cutoff:
            leaks.append((tr_smi, cipa_fps[max_idx][0], max_sim))
    return leaks


def check_label_mask_integrity(df: pd.DataFrame) -> list[str]:
    """Validate label domains and matching `mask_<col>` boolean columns."""
    errors: list[str] = []
    for col in ALL_LABEL_COLS:
        if col not in df.columns:
            errors.append(f"Missing label column: {col}")
            continue
        mask_col = f"mask_{col}"
        if mask_col not in df.columns:
            errors.append(f"Missing mask column: {mask_col}")
            continue

        expected_mask = (~df[col].isna()).to_numpy(dtype=bool)
        actual_mask = df[mask_col].to_numpy()
        if actual_mask.dtype != bool:
            errors.append(f"Mask column {mask_col} must have bool dtype, got {actual_mask.dtype}")
        elif not np.array_equal(expected_mask, actual_mask):
            n_bad = int(np.sum(expected_mask != actual_mask))
            errors.append(f"Mask column {mask_col} disagrees with ~isna({col}) on {n_bad} rows")

        valid = df.loc[expected_mask, col].to_numpy(dtype=float)
        if not np.all(np.isfinite(valid)):
            errors.append(f"Non-finite values found in valid entries of {col}")

        if col in BINARY_LABEL_COLS and len(valid) > 0:
            unique_vals = set(np.unique(valid).tolist())
            if not unique_vals.issubset({0.0, 1.0}):
                errors.append(
                    f"Binary column {col} contains non-binary values {sorted(unique_vals)} "
                    "(possible unmasked sentinel value)"
                )
    return errors


def assert_masked_loss_invariance(
    loss_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], float],
) -> None:
    """Assert that a masked loss ignores missing slots regardless of sentinel value."""
    preds = np.array(
        [
            [0.8, 0.2, 0.9],
            [0.1, 0.7, 0.3],
            [0.5, 0.5, 0.5],
        ],
        dtype=np.float32,
    )
    mask = np.array(
        [
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    targets_clean = np.array(
        [
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    targets_nan = targets_clean.copy()
    targets_nan[mask == 0.0] = np.nan

    targets_poison = targets_clean.copy()
    targets_poison[mask == 0.0] = -999.0

    loss_clean = float(loss_fn(preds, targets_clean, mask))
    loss_nan = float(loss_fn(preds, targets_nan, mask))
    loss_poison = float(loss_fn(preds, targets_poison, mask))

    assert np.isfinite(loss_clean), f"Clean masked loss is non-finite: {loss_clean}"
    assert np.isfinite(loss_nan), f"NaN-target masked loss is non-finite: {loss_nan}"
    assert np.isfinite(loss_poison), f"Poison-target masked loss is non-finite: {loss_poison}"
    assert np.isclose(loss_clean, loss_nan, atol=1e-6), (
        f"NaN missing label leaked into loss: clean={loss_clean} vs nan={loss_nan}"
    )
    assert np.isclose(loss_clean, loss_poison, atol=1e-6), (
        f"Poisoned missing label leaked into loss: clean={loss_clean} vs poison={loss_poison}"
    )

    # All-masked batch must return finite 0.0 instead of NaN (div-by-zero guard)
    zero_loss = float(loss_fn(preds, targets_nan, np.zeros_like(mask)))
    assert np.isfinite(zero_loss) and np.isclose(zero_loss, 0.0, atol=1e-6), (
        f"All-masked loss must be 0.0, got {zero_loss}"
    )


def _reference_masked_bce(
    preds: np.ndarray, targets: np.ndarray, mask: np.ndarray
) -> float:
    """Reference numerically safe masked BCE loss in NumPy."""
    eps = 1e-7
    p = np.clip(preds, eps, 1.0 - eps)
    m = mask.astype(np.float64)
    denom = float(m.sum())
    if denom == 0.0:
        return 0.0
    safe_t = np.where(m > 0.0, targets, 0.0)
    bce = -(safe_t * np.log(p) + (1.0 - safe_t) * np.log(1.0 - p))
    return float((bce * m).sum() / denom)


# ---------------------------------------------------------------------------
# 1. Self-tests on synthetic fixtures (proves detectors catch real leaks)
# ---------------------------------------------------------------------------


def test_detector_catches_smiles_overlap() -> None:
    df = pd.DataFrame(
        {
            "smiles": ["CCO", "CCN", "c1ccccc1", "CCN"],
            "fold": ["train", "train", "test", "test"],
        }
    )
    assert find_smiles_overlap(df, "train", "test") == {"CCN"}


def test_detector_catches_cipa_analog_leak() -> None:
    pytest.importorskip("rdkit")
    # Aspirin vs. itself (Tanimoto = 1.0) and close methyl-ester analog
    cipa_smi = ["CC(=O)Oc1ccccc1C(=O)O"]
    train_smi = ["CCO", "CC(=O)Oc1ccccc1C(=O)O"]
    leaks = find_cipa_analog_leaks(train_smi, cipa_smi, cutoff=0.85)
    assert len(leaks) == 1
    assert leaks[0][2] == pytest.approx(1.0)


def test_detector_catches_unmasked_loss_leak() -> None:
    def leaky_bce(preds: np.ndarray, targets: np.ndarray, mask: np.ndarray) -> float:
        p = np.clip(preds, 1e-7, 1.0 - 1e-7)
        bce = -(targets * np.log(p) + (1.0 - targets) * np.log(1.0 - p))
        return float(bce.mean())

    with pytest.raises(AssertionError):
        assert_masked_loss_invariance(leaky_bce)


def test_reference_masked_bce_is_invariant() -> None:
    assert_masked_loss_invariance(_reference_masked_bce)


def test_detector_catches_sentinel_and_mask_mismatch() -> None:
    bad_df = pd.DataFrame(
        {
            "herg_pchembl": [5.5, np.nan],
            "mask_herg_pchembl": [True, True],  # wrong mask on row 1
            "herg_blocker_10um": [1.0, -1.0],  # sentinel value
            "mask_herg_blocker_10um": [True, True],
            "herg_blocker_1um": [0.0, np.nan],
            "mask_herg_blocker_1um": [True, False],
            "nav15_pchembl": [np.nan, np.nan],
            "mask_nav15_pchembl": [False, False],
            "nav15_blocker": [np.nan, 1.0],
            "mask_nav15_blocker": [False, True],
            "cav12_pchembl": [np.nan, np.nan],
            "mask_cav12_pchembl": [False, False],
            "cav12_blocker": [0.0, np.nan],
            "mask_cav12_blocker": [True, False],
        }
    )
    errs = check_label_mask_integrity(bad_df)
    assert any("mask_herg_pchembl" in e for e in errs)
    assert any("herg_blocker_10um" in e and "sentinel" in e for e in errs)


# ---------------------------------------------------------------------------
# 2. Processed dataset anti-leakage integration tests (TDD targets)
# ---------------------------------------------------------------------------


def _load_required_parquet(path: Path) -> pd.DataFrame:
    if not path.exists():
        pytest.fail(
            f"Required processed dataset not found: {path}. "
            "Run `python src/data/ingest.py` first."
        )
    return pd.read_parquet(path)


def test_cipa28_manifest_valid() -> None:
    cipa = _load_required_parquet(CIPA28_PATH)
    required_cols = {"drug_name", "tdp_risk", "smiles", "inchikey"}
    missing = required_cols - set(cipa.columns)
    assert not missing, f"cipa28.parquet missing columns: {sorted(missing)}"
    assert len(cipa) == 28, f"Expected 28 FDA CiPA drugs, got {len(cipa)}"
    assert cipa["smiles"].nunique() == 28, "Duplicate canonical SMILES in cipa28.parquet"
    valid_risks = {"high", "intermediate", "low"}
    actual_risks = set(cipa["tdp_risk"].str.lower().unique())
    assert actual_risks == valid_risks, (
        f"Expected tdp_risk values {valid_risks}, got {actual_risks}"
    )


@pytest.mark.parametrize("split_path", [TAN70_PATH, TAN60_PATH], ids=["tan70", "tan60"])
def test_no_smiles_overlap_between_splits(split_path: Path) -> None:
    df = _load_required_parquet(split_path)
    required_cols = {"row_idx", "smiles", "inchikey", "fold"}
    missing = required_cols - set(df.columns)
    assert not missing, f"{split_path.name} missing columns: {sorted(missing)}"

    train_test = find_smiles_overlap(df, "train", "test")
    assert not train_test, (
        f"LEAKAGE in {split_path.name}: {len(train_test)} canonical SMILES appear in "
        f"both train and test (examples: {sorted(train_test)[:5]})"
    )
    train_val = find_smiles_overlap(df, "train", "val")
    assert not train_val, (
        f"LEAKAGE in {split_path.name}: {len(train_val)} canonical SMILES appear in "
        f"both train and val (examples: {sorted(train_val)[:5]})"
    )


@pytest.mark.parametrize("split_path", [TAN70_PATH, TAN60_PATH], ids=["tan70", "tan60"])
def test_no_cipa28_or_analog_in_train(split_path: Path) -> None:
    pytest.importorskip("rdkit")
    df = _load_required_parquet(split_path)
    cipa = _load_required_parquet(CIPA28_PATH)

    train_df = df.loc[df["fold"] == "train"]
    train_smiles = train_df["smiles"].dropna().astype(str).unique().tolist()
    cipa_smiles = cipa["smiles"].dropna().astype(str).tolist()

    # Fast exact match check first
    exact_overlap = set(train_smiles) & set(cipa_smiles)
    assert not exact_overlap, (
        f"EXACT CiPA 28 LEAKAGE in {split_path.name} train fold: {sorted(exact_overlap)}"
    )

    # Full Morgan r=2, 2048-bit Tanimoto >= 0.85 analog check
    leaks = find_cipa_analog_leaks(train_smiles, cipa_smiles, cutoff=CIPA_TANIMOTO_CUTOFF)
    assert not leaks, (
        f"ANALOG CiPA 28 LEAKAGE in {split_path.name} train fold: "
        f"{len(leaks)} train molecules have Tanimoto >= {CIPA_TANIMOTO_CUTOFF} to CiPA 28 "
        f"(top examples: {sorted(leaks, key=lambda x: -x[2])[:5]})"
    )


@pytest.mark.parametrize("split_path", [TAN70_PATH, TAN60_PATH], ids=["tan70", "tan60"])
def test_processed_label_masks_prevent_leakage(split_path: Path) -> None:
    df = _load_required_parquet(split_path)
    errors = check_label_mask_integrity(df)
    assert not errors, (
        f"Label/mask integrity failures in {split_path.name}:\n- " + "\n- ".join(errors)
    )


def test_project_masked_loss_if_implemented() -> None:
    """If `src.models.losses.masked_multitask_loss` exists, enforce mask invariance."""
    losses_path = PROJECT_ROOT / "src" / "models" / "losses.py"
    if not losses_path.exists():
        pytest.skip("src/models/losses.py not implemented yet (Phase 2+)")

    spec = importlib.util.spec_from_file_location("cipa_losses", losses_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "masked_multitask_loss"):
        pytest.skip("masked_multitask_loss not yet defined in src/models/losses.py")

    import torch

    def _wrapper(preds: np.ndarray, targets: np.ndarray, mask: np.ndarray) -> float:
        out = mod.masked_multitask_loss(
            torch.tensor(preds, dtype=torch.float32),
            torch.tensor(targets, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.float32),
        )
        return float(out.item())

    assert_masked_loss_invariance(_wrapper)
