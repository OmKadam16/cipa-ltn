"""Phase 2 tests: masked multi-task losses and cached molecular features."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import featurize  # noqa: E402
from src.models import losses  # noqa: E402

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
FEATURES_DIR = PROCESSED_DIR / "features"
CIPA28_PATH = PROCESSED_DIR / "cipa28.parquet"
TAN70_PATH = PROCESSED_DIR / "cardiosafe_tan70.parquet"
TAN60_PATH = PROCESSED_DIR / "cardiosafe_tan60.parquet"


def _make_batch(fill_missing: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    probs = torch.tensor(
        [[0.8, 0.2, 0.9], [0.1, 0.7, 0.3], [0.5, 0.5, 0.5], [0.95, 0.05, 0.6]],
        dtype=torch.float32,
        requires_grad=True,
    )
    mask = torch.tensor(
        [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    targets = torch.tensor(
        [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        dtype=torch.float32,
    )
    targets = targets.masked_fill(mask == 0, fill_missing)
    return probs, targets, mask


def _make_mse_batch(
    fill_missing: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    preds = torch.tensor(
        [[5.5, 4.0, 6.1], [3.2, 7.4, 5.0], [8.3, 4.8, 5.2], [6.6, 9.0, 4.4]],
        dtype=torch.float32,
        requires_grad=True,
    )
    mask = torch.tensor(
        [[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    )
    targets = torch.tensor(
        [[6.0, 4.5, 6.0], [3.0, 7.0, 5.5], [8.0, 5.0, 5.0], [6.5, 9.5, 4.5]],
        dtype=torch.float32,
    )
    targets = targets.masked_fill(mask == 0, fill_missing)
    return preds, targets, mask


@pytest.mark.parametrize("fill_missing", [float("nan"), -999.0, -1.0])
def test_masked_multitask_loss_zero_grad_on_missing_slots(fill_missing: float) -> None:
    preds, targets, mask = _make_batch(fill_missing)
    loss = losses.masked_multitask_loss(preds, targets, mask)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()

    assert preds.grad is not None
    assert torch.isfinite(preds.grad).all()
    missing_slots = mask == 0
    assert torch.equal(
        preds.grad[missing_slots], torch.zeros_like(preds.grad[missing_slots])
    ), "Gradient leaked into masked-out slots"
    assert preds.grad[~missing_slots].abs().sum() > 0

    # Loss value must equal the same batch with clean zero-filled masked targets.
    clean_targets = torch.where(mask > 0, targets, torch.zeros_like(targets))
    clean_preds = preds.detach().clone().requires_grad_(True)
    clean_loss = losses.masked_multitask_loss(clean_preds, clean_targets, mask)
    assert torch.allclose(loss.detach(), clean_loss.detach(), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("fill_missing", [float("nan"), -999.0, -1.0])
def test_masked_mse_loss_zero_grad_on_missing_slots(fill_missing: float) -> None:
    preds, targets, mask = _make_mse_batch(fill_missing)
    loss = losses.masked_mse_loss(preds, targets, mask)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()

    assert preds.grad is not None
    assert torch.isfinite(preds.grad).all()
    missing_slots = mask == 0
    assert torch.equal(
        preds.grad[missing_slots], torch.zeros_like(preds.grad[missing_slots])
    ), "Gradient leaked into masked-out slots"
    assert preds.grad[~missing_slots].abs().sum() > 0

    clean_targets = torch.where(mask > 0, targets, torch.zeros_like(targets))
    clean_preds = preds.detach().clone().requires_grad_(True)
    clean_loss = losses.masked_mse_loss(clean_preds, clean_targets, mask)
    assert torch.allclose(loss.detach(), clean_loss.detach(), atol=1e-6, rtol=1e-6)


def test_all_masked_losses_are_differentiable_zero() -> None:
    probs, targets, _ = _make_batch(float("nan"))
    zero_mask = torch.zeros_like(probs)
    loss = losses.masked_multitask_loss(probs, targets, zero_mask)
    assert torch.isfinite(loss)
    assert float(loss.item()) == 0.0
    loss.backward()
    assert probs.grad is not None
    assert torch.equal(probs.grad, torch.zeros_like(probs.grad))

    mse_preds, mse_targets, _ = _make_mse_batch(float("nan"))
    mse_loss = losses.masked_mse_loss(mse_preds, mse_targets, zero_mask)
    assert torch.isfinite(mse_loss)
    assert float(mse_loss.item()) == 0.0
    mse_loss.backward()
    assert mse_preds.grad is not None
    assert torch.equal(mse_preds.grad, torch.zeros_like(mse_preds.grad))


def _manual_per_task_bce(
    probs: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    task_weights: torch.Tensor | None = None,
    pos_weight: torch.Tensor | None = None,
    eps: float = 1e-7,
) -> float:
    p = probs.detach().clamp(eps, 1.0 - eps)
    m = (mask > 0).to(torch.float64)
    t = torch.where(mask > 0, targets, torch.zeros_like(targets)).to(torch.float64)
    if pos_weight is None:
        bce = -(t * torch.log(p.double()) + (1 - t) * torch.log1p(-p.double()))
    else:
        pw = pos_weight.double().unsqueeze(0)
        bce = -(pw * t * torch.log(p.double()) + (1 - t) * torch.log1p(-p.double()))
    counts = m.sum(dim=0)
    active = counts > 0
    means = torch.where(
        active,
        (bce * m).sum(dim=0) / counts.clamp(min=1.0),
        torch.zeros_like(counts),
    )
    if task_weights is None:
        w = active.to(torch.float64)
    else:
        w = task_weights.double() * active.to(torch.float64)
    return float((means * w).sum() / w.sum())


def test_task_weights_and_pos_weight_are_supported() -> None:
    probs, targets, mask = _make_batch(float("nan"))
    task_weights = torch.tensor([1.0, 2.0, 0.5], dtype=torch.float32)
    pos_weight = torch.tensor([1.0, 2.0, 1.0], dtype=torch.float32)
    loss = losses.masked_multitask_loss(
        probs, targets, mask, task_weights=task_weights, pos_weight=pos_weight
    )
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(
        _manual_per_task_bce(probs, targets, mask, task_weights, pos_weight),
        rel=1e-5,
        abs=1e-6,
    )
    loss.backward()
    assert preds_grad_safe(probs.grad, mask)

    no_pos = losses.masked_multitask_loss(
        probs.detach(), targets, mask, task_weights=task_weights
    )
    assert not torch.isclose(no_pos, loss.detach(), atol=1e-6, rtol=1e-6)

    uniform = losses.masked_multitask_loss(
        probs.detach(),
        targets,
        mask,
        task_weights=torch.ones(3),
    )
    unweighted = losses.masked_multitask_loss(probs.detach(), targets, mask)
    assert torch.allclose(uniform, unweighted, atol=1e-6, rtol=1e-6)

    nonuniform = losses.masked_multitask_loss(
        probs.detach(), targets, mask, task_weights=task_weights
    )
    assert not torch.isclose(nonuniform, unweighted, atol=1e-6, rtol=1e-6)

    mse_preds, mse_targets, mse_mask = _make_mse_batch(0.0)
    mse_loss = losses.masked_mse_loss(
        mse_preds.detach(), mse_targets, mse_mask, task_weights=task_weights
    )
    assert torch.isfinite(mse_loss)
    p = mse_preds.detach().double()
    t = torch.where(mse_mask > 0, mse_targets, torch.zeros_like(mse_targets)).double()
    m = (mse_mask > 0).double()
    counts = m.sum(dim=0)
    active = counts > 0
    sq = (p - t) ** 2
    means = torch.where(
        active,
        (sq * m).sum(dim=0) / counts.clamp(min=1.0),
        torch.zeros_like(counts),
    )
    w = task_weights.double() * active.double()
    expected_mse = float((means * w).sum() / w.sum())
    assert mse_loss.item() == pytest.approx(expected_mse, rel=1e-5, abs=1e-6)


def test_per_task_weighting_with_real_tan70_counts() -> None:
    counts = (238678, 2674, 812)  # tan70 train: hERG, Nav1.5, Cav1.2
    n = counts[0]
    train_df = pd.DataFrame(
        {
            "mask_herg": [True] * counts[0],
            "mask_nav15": [True] * counts[1] + [False] * (n - counts[1]),
            "mask_cav12": [True] * counts[2] + [False] * (n - counts[2]),
        }
    )
    weights = losses.compute_task_weights(
        train_df,
        ["mask_herg", "mask_nav15", "mask_cav12"],
        strategy="inv_sqrt",
    )
    shares = weights / weights.sum()
    assert shares[0].item() < 0.10, f"hERG still dominates: share={shares[0]:.3f}"
    assert shares[1].item() > shares[0].item() * 5
    assert shares[2].item() > shares[0].item() * 10
    assert shares.sum().item() == pytest.approx(1.0, abs=1e-5)

    # Equal per-task losses must give each channel a count-independent share.
    probs = torch.full((4, 3), 0.5, dtype=torch.float32)
    targets = torch.zeros((4, 3), dtype=torch.float32)
    mask = torch.ones((4, 3), dtype=torch.float32)
    loss_uniform = losses.masked_multitask_loss(probs, targets, mask)
    loss_weighted = losses.masked_multitask_loss(
        probs, targets, mask, task_weights=weights
    )
    assert torch.allclose(loss_uniform, loss_weighted, atol=1e-6, rtol=1e-6)


def preds_grad_safe(grad: torch.Tensor | None, mask: torch.Tensor) -> bool:
    if grad is None or not torch.isfinite(grad).all():
        return False
    missing = mask == 0
    return bool(torch.equal(grad[missing], torch.zeros_like(grad[missing])))


def test_mask_before_arithmetic_with_poisoned_targets() -> None:
    # Raw reference: exact same as mask-safe implementation.
    probs, targets_nan, mask = _make_batch(float("nan"))
    _, targets_poison, _ = _make_batch(-999.0)
    loss_nan = losses.masked_multitask_loss(probs.detach(), targets_nan, mask)
    loss_poison = losses.masked_multitask_loss(probs.detach(), targets_poison, mask)
    assert torch.isfinite(loss_nan) and torch.isfinite(loss_poison)
    assert torch.allclose(loss_nan, loss_poison, atol=1e-6, rtol=1e-6)


def test_from_logits_matches_sigmoid_probabilities() -> None:
    torch.manual_seed(0)
    logits = torch.randn(5, 4, dtype=torch.float32, requires_grad=True)
    probs = torch.sigmoid(logits)
    mask = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    targets = torch.randint(0, 2, (5, 4)).to(torch.float32)
    targets = targets.masked_fill(mask == 0, float("nan"))

    loss_logits = losses.masked_multitask_loss(
        logits, targets, mask, from_logits=True
    )
    loss_probs = losses.masked_multitask_loss(
        probs, targets, mask, from_logits=False
    )
    assert torch.isfinite(loss_logits) and torch.isfinite(loss_probs)
    assert torch.allclose(loss_logits, loss_probs, atol=1e-6, rtol=1e-6)


def test_packbits_unpack_morgan_roundtrip() -> None:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    sample_smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "COc1ccc(CCN(C)CCCC(C#N)(c2ccc(OC)c(OC)c2)C(C)C)cc1OC",
    ]
    packed_rows = []
    bit_rows = []
    for smi in sample_smiles:
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
        bits = np.frombuffer(fp.ToBitString().encode("ascii"), dtype=np.uint8) - 48
        bits = bits.astype(np.uint8)
        packed = featurize.pack_morgan_bits(bits)
        assert packed.shape == (256,)
        assert packed.dtype == np.uint8
        assert np.array_equal(featurize.unpack_morgan(packed, 2048), bits)
        assert np.array_equal(featurize.unpack_morgan(packed), bits)
        packed_rows.append(packed)
        bit_rows.append(bits)

    stacked_packed = np.stack(packed_rows, axis=0)
    stacked_bits = np.stack(bit_rows, axis=0)
    unpacked = featurize.unpack_morgan(stacked_packed, n_bits=2048)
    assert unpacked.shape == (len(sample_smiles), 2048)
    assert np.array_equal(unpacked, stacked_bits)


def _require_feature_cache_files() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    index_path = FEATURES_DIR / "smiles_index.parquet"
    packed_path = FEATURES_DIR / "morgan_r2_2048_packed.npy"
    desc_path = FEATURES_DIR / "rdkit_desc.npy"
    for path in (index_path, packed_path, desc_path):
        if not path.exists():
            pytest.fail(
                f"Feature cache file missing: {path}. "
                "Run `.venv/bin/python src/data/featurize.py --config configs/default.yaml`."
            )
    index_df = pd.read_parquet(index_path)
    packed = np.load(packed_path)
    desc = np.load(desc_path)
    return index_df, packed, desc


def test_feature_cache_shapes_dtypes_and_finiteness() -> None:
    index_df, packed, desc = _require_feature_cache_files()
    assert {"feat_idx", "smiles"} <= set(index_df.columns)
    n = len(index_df)
    assert n > 0

    feat_idx = index_df["feat_idx"].to_numpy()
    assert np.issubdtype(feat_idx.dtype, np.integer)
    assert feat_idx.dtype == np.int64
    assert np.array_equal(feat_idx, np.arange(n, dtype=np.int64))
    assert index_df["smiles"].nunique() == n
    assert index_df["smiles"].notna().all()

    assert packed.shape == (n, 256)
    assert packed.dtype == np.uint8
    assert desc.shape == (n, 20)
    assert desc.dtype == np.float32
    assert np.isfinite(desc).all(), "Descriptors contain NaN/Inf"
    assert not np.isnan(desc).any() and not np.isinf(desc).any()

    meta_path = FEATURES_DIR / "rdkit_desc_meta.json"
    assert meta_path.exists(), "rdkit_desc_meta.json is missing"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["feature_names"] == list(featurize.DESCRIPTOR_NAMES)
    assert len(meta["feature_names"]) == 20
    assert meta["dtype"] == "float32"
    assert meta["shape"] == [n, 20]
    assert meta["n_unique_smiles"] == n
    assert isinstance(meta["n_replaced_nonfinite"], int)
    assert meta["n_replaced_nonfinite"] >= 0
    assert "scaling" in meta and "unscaled" in meta["scaling"].lower()


def test_feature_cache_covers_cipa28_and_nonexcluded_splits() -> None:
    index_df, _, _ = _require_feature_cache_files()
    cached_smiles = set(index_df["smiles"].astype(str))
    n = len(index_df)

    cipa = pd.read_parquet(CIPA28_PATH)
    assert set(cipa["smiles"].astype(str)) <= cached_smiles

    for split_path in (TAN70_PATH, TAN60_PATH):
        df = pd.read_parquet(split_path)
        non_excluded = df.loc[df["fold"] != "excluded", "smiles"].astype(str)
        missing = set(non_excluded) - cached_smiles
        assert not missing, (
            f"{split_path.name}: {len(missing)} non-excluded SMILES missing from cache"
        )
        # Cache intentionally excludes nothing, including excluded-fold molecules.
        assert set(df["smiles"].astype(str)) <= cached_smiles

    cache = featurize.load_feature_cache(FEATURES_DIR)
    assert len(cache.smiles_to_idx) == n
    assert cache.morgan_packed.shape == (n, 256)
    assert cache.rdkit_desc.shape == (n, 20)

    split_feats = featurize.get_split_features(cipa, cache, unpack_fp=True)
    assert split_feats.feat_idx.shape == (len(cipa),)
    assert split_feats.morgan.shape == (len(cipa), 2048)
    assert split_feats.morgan.dtype == np.uint8
    assert split_feats.rdkit_desc.shape == (len(cipa), 20)
    assert np.isfinite(split_feats.rdkit_desc).all()

    packed_feats = featurize.get_split_features(cipa, cache, unpack_fp=False)
    assert packed_feats.morgan.shape == (len(cipa), 256)
    assert np.array_equal(
        featurize.unpack_morgan(packed_feats.morgan, n_bits=2048),
        split_feats.morgan,
    )


def test_compute_task_weights_balances_rare_channels() -> None:
    n = 100
    train_df = pd.DataFrame(
        {
            "mask_herg": [True] * n,
            "mask_nav15": [True] * 10 + [False] * (n - 10),
            "mask_cav12": [True] * 1 + [False] * (n - 1),
        }
    )
    weights = losses.compute_task_weights(
        train_df, ["mask_herg", "mask_nav15", "mask_cav12"], strategy="inv_sqrt"
    )
    assert isinstance(weights, torch.Tensor)
    assert weights.shape == (3,)
    assert torch.isfinite(weights).all()
    assert (weights > 0).all()
    assert torch.allclose(weights.mean(), torch.tensor(1.0), atol=1e-5)
    assert weights[0] < weights[1] < weights[2]

    uniform = losses.compute_task_weights(
        train_df, ["mask_herg", "mask_nav15", "mask_cav12"], strategy="uniform"
    )
    assert torch.allclose(uniform, torch.ones(3), atol=1e-6)

    with pytest.raises(ValueError):
        losses.compute_task_weights(train_df, ["mask_herg"], strategy="unknown")


def test_chemberta_embedding_helper_mean_pooling(monkeypatch: pytest.MonkeyPatch) -> None:
    import types

    class _DummyOutput:
        def __init__(self, last_hidden_state: torch.Tensor) -> None:
            self.last_hidden_state = last_hidden_state

    class _DummyTokenizer:
        @classmethod
        def from_pretrained(cls, name: str) -> "_DummyTokenizer":
            return cls()

        def __call__(
            self,
            batch: list[str],
            padding: bool = True,
            truncation: bool = True,
            return_tensors: str = "pt",
        ) -> dict[str, torch.Tensor]:
            batch_size = len(batch)
            seq_len = 3
            ids = (torch.arange(batch_size * seq_len).reshape(batch_size, seq_len) % 7)
            attention = torch.ones((batch_size, seq_len), dtype=torch.long)
            return {"input_ids": ids, "attention_mask": attention}

    class _DummyModel:
        @classmethod
        def from_pretrained(cls, name: str) -> "_DummyModel":
            return cls()

        def to(self, device: torch.device) -> "_DummyModel":
            return self

        def eval(self) -> "_DummyModel":
            return self

        def __call__(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            **kwargs: object,
        ) -> _DummyOutput:
            hidden = input_ids.to(torch.float32).unsqueeze(-1).expand(
                input_ids.shape[0], input_ids.shape[1], 4
            )
            return _DummyOutput(hidden)

    fake_module = types.ModuleType("transformers")
    fake_module.AutoTokenizer = _DummyTokenizer  # type: ignore[attr-defined]
    fake_module.AutoModel = _DummyModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_module)

    smiles = ["CCO", "CCN", "c1ccccc1", "CC(=O)O", "C"]
    emb = featurize.compute_chemberta_embeddings(
        smiles, model_name="dummy", batch_size=2
    )
    assert emb.shape == (5, 4)
    assert emb.dtype == np.float32
    assert np.isfinite(emb).all()
    # Mean pool of ids over sequence: (0+1+2)/3=1, (3+4+5)/3=4, ... repeated over 4 dims.
    expected_first = 1.0
    assert np.allclose(emb[0], np.full(4, expected_first, dtype=np.float32))
