#!/usr/bin/env python3
"""Fast cached molecular feature generation for CiPA-LTN (Phase 2).

Computes features ONCE per unique canonical SMILES across the union of
``cardiosafe_tan70.parquet``, ``cardiosafe_tan60.parquet``, and ``cipa28.parquet``
(nothing is excluded from the cache; models index by SMILES).

Outputs (in ``data/processed/features``):
  * ``smiles_index.parquet`` — columns ``feat_idx`` (int64, 0..N-1), ``smiles``
  * ``morgan_r2_2048_packed.npy`` — ``(N, 256)`` uint8, bit-packed with
    ``np.packbits(..., bitorder="big")``; use :func:`unpack_morgan`
  * ``rdkit_desc.npy`` — ``(N, 20)`` float32, RAW UNSCALED descriptors, all finite
  * ``rdkit_desc_meta.json`` — descriptor names/order, dtype, shape, counts
  * ``chemberta_emb.npy`` — optional ``(N, D)`` float32 frozen mean-pooled
    ChemBERTa embeddings (only when ``--embeddings chemberta``)

Anti-leakage note:
    Descriptors are stored **raw and unscaled**. Any ``StandardScaler`` must be
    fit strictly on the training fold inside Phase 3 training.

CLI:
    python src/data/featurize.py --config configs/default.yaml [--embeddings none|chemberta]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any, NamedTuple, Sequence

import numpy as np
import pandas as pd
import yaml
from rdkit import Chem, RDLogger
from rdkit.Chem import (
    AllChem,
    Crippen,
    Descriptors,
    GraphDescriptors,
    QED,
    rdMolDescriptors,
)
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")

# Exact curated descriptor order (20 features). Kept fixed and documented in
# rdkit_desc_meta.json; models must rely on that metadata for column order.
DESCRIPTOR_NAMES: tuple[str, ...] = (
    "MolWt",
    "MolLogP",
    "TPSA",
    "NumHDonors",
    "NumHAcceptors",
    "NumRotatableBonds",
    "NumAromaticRings",
    "HeavyAtomCount",
    "FractionCSP3",
    "NumRings",
    "NumValenceElectrons",
    "FormalCharge",
    "QED",
    "BertzCT",
    "LabuteASA",
    "MolMR",
    "BalabanJ",
    "MaxPartialCharge",
    "MinPartialCharge",
    "NumHeteroatoms",
)

CHEMBERTA_DEFAULT_MODEL = "seyonec/ChemBERTa-zinc-base-v1"

# Worker state.
_FP_RADIUS = 2
_FP_NBITS = 2048


def _formal_charge(mol: Any) -> float:
    return float(Chem.GetFormalCharge(mol))


DESCRIPTOR_FUNCTIONS: tuple[Any, ...] = (
    Descriptors.MolWt,
    Crippen.MolLogP,
    Descriptors.TPSA,
    rdMolDescriptors.CalcNumHBD,
    rdMolDescriptors.CalcNumHBA,
    rdMolDescriptors.CalcNumRotatableBonds,
    rdMolDescriptors.CalcNumAromaticRings,
    Descriptors.HeavyAtomCount,
    rdMolDescriptors.CalcFractionCSP3,
    rdMolDescriptors.CalcNumRings,
    Descriptors.NumValenceElectrons,
    _formal_charge,
    QED.qed,
    GraphDescriptors.BertzCT,
    rdMolDescriptors.CalcLabuteASA,
    Crippen.MolMR,
    GraphDescriptors.BalabanJ,
    Descriptors.MaxPartialCharge,
    Descriptors.MinPartialCharge,
    rdMolDescriptors.CalcNumHeteroatoms,
)

if len(DESCRIPTOR_FUNCTIONS) != len(DESCRIPTOR_NAMES):  # pragma: no cover
    raise RuntimeError("Descriptor function/name count mismatch")


# ---------------------------------------------------------------------------
# Public helpers: packing, cache loading, split feature extraction
# ---------------------------------------------------------------------------


class FeatureCache(NamedTuple):
    """Loaded feature cache returned by :func:`load_feature_cache`."""

    smiles_to_idx: dict[str, int]
    morgan_packed: np.ndarray
    rdkit_desc: np.ndarray


class SplitFeatures(NamedTuple):
    """Features aligned row-by-row with a DataFrame returned by get_split_features."""

    feat_idx: np.ndarray
    morgan: np.ndarray
    rdkit_desc: np.ndarray


def pack_morgan_bits(bits: np.ndarray) -> np.ndarray:
    """Pack a uint8 0/1 bit array ``(..., n_bits)`` into ``(..., ceil(n_bits/8))``."""
    arr = np.asarray(bits, dtype=np.uint8)
    if arr.ndim not in (1, 2):
        raise ValueError(f"bits must be 1-D or 2-D, got shape {arr.shape}")
    return np.packbits(arr, axis=-1, bitorder="big")


def unpack_morgan(packed: np.ndarray, n_bits: int | None = None) -> np.ndarray:
    """Unpack bit-packed Morgan fingerprints to uint8 0/1 arrays.

    ``packed`` has shape ``(..., n_bytes)``. If ``n_bits`` is None, all bits are
    unpacked (``n_bytes * 8``); pass ``n_bits`` to truncate padding bits.
    Returns shape ``(..., n_bits)`` with dtype uint8.
    """
    arr = np.asarray(packed, dtype=np.uint8)
    if arr.ndim not in (1, 2):
        raise ValueError(f"packed must be 1-D or 2-D, got shape {arr.shape}")
    available = int(arr.shape[-1]) * 8
    if n_bits is None:
        n_bits = available
    n_bits = int(n_bits)
    if n_bits <= 0:
        raise ValueError("n_bits must be positive")
    if n_bits > available:
        raise ValueError(f"n_bits={n_bits} exceeds packed capacity {available}")
    return np.unpackbits(arr, axis=-1, count=n_bits, bitorder="big").astype(
        np.uint8, copy=False
    )


def morgan_fingerprint_bits(mol: Any, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """Return RDKit Morgan fingerprint as a uint8 0/1 vector of length ``n_bits``."""
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=int(radius), nBits=int(n_bits))
    bitstring = fp.ToBitString()
    if len(bitstring) != int(n_bits):
        raise RuntimeError(
            f"Unexpected Morgan bitstring length {len(bitstring)} (expected {n_bits})"
        )
    return (np.frombuffer(bitstring.encode("ascii"), dtype=np.uint8) - 48).astype(
        np.uint8
    )


def load_feature_cache(features_dir: str | Path) -> FeatureCache:
    """Load cached features from ``features_dir``.

    Returns ``FeatureCache(smiles_to_idx, morgan_packed, rdkit_desc)`` where
    ``smiles_to_idx`` maps canonical SMILES -> ``feat_idx``, ``morgan_packed`` is
    ``(N, 256)`` uint8, and ``rdkit_desc`` is ``(N, 20)`` float32 raw/unscaled.
    """
    features_dir = Path(features_dir)
    index_path = features_dir / "smiles_index.parquet"
    packed_path = features_dir / "morgan_r2_2048_packed.npy"
    desc_path = features_dir / "rdkit_desc.npy"
    for path in (index_path, packed_path, desc_path):
        if not path.exists():
            raise FileNotFoundError(f"Feature cache file not found: {path}")

    index_df = pd.read_parquet(index_path)
    missing = {"feat_idx", "smiles"} - set(index_df.columns)
    if missing:
        raise ValueError(f"smiles_index.parquet is missing columns: {sorted(missing)}")
    packed = np.load(packed_path)
    desc = np.load(desc_path)
    n_rows = int(len(index_df))
    if packed.shape[0] != n_rows:
        raise ValueError(
            f"Packed fingerprint rows ({packed.shape[0]}) != index rows ({n_rows})"
        )
    if desc.shape[0] != n_rows:
        raise ValueError(f"Descriptor rows ({desc.shape[0]}) != index rows ({n_rows})")

    feat_idx = index_df["feat_idx"].to_numpy(dtype=np.int64)
    if not np.array_equal(np.sort(feat_idx), np.arange(n_rows, dtype=np.int64)):
        raise ValueError("feat_idx must contain each integer 0..N-1 exactly once")
    if not np.array_equal(feat_idx, np.arange(n_rows, dtype=np.int64)):
        order = np.argsort(feat_idx)
        packed = packed[order]
        desc = desc[order]

    smiles_to_idx = {
        str(smi): int(idx)
        for smi, idx in zip(index_df["smiles"].astype(str).tolist(), feat_idx.tolist())
    }
    return FeatureCache(smiles_to_idx=smiles_to_idx, morgan_packed=packed, rdkit_desc=desc)


def _unpack_cache_arg(cache: Any) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    if isinstance(cache, dict):
        try:
            return (
                cache["smiles_to_idx"],
                cache["morgan_packed"],
                cache["rdkit_desc"],
            )
        except KeyError as exc:
            raise ValueError(
                "cache dict must contain 'smiles_to_idx', 'morgan_packed', 'rdkit_desc'"
            ) from exc
    try:
        smiles_to_idx, packed, desc = cache
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            "cache must be a FeatureCache/tuple (smiles_to_idx, morgan_packed, rdkit_desc) "
            "or a matching dict"
        ) from exc
    return smiles_to_idx, packed, desc


def get_split_features(
    df: pd.DataFrame,
    cache: Any,
    unpack_fp: bool = True,
) -> SplitFeatures:
    """Align cached features to rows of ``df`` via its ``smiles`` column.

    Returns ``SplitFeatures(feat_idx, morgan, rdkit_desc)``. When ``unpack_fp``
    is True, ``morgan`` is ``(len(df), 2048)`` uint8 bits; otherwise it is the
    packed ``(len(df), 256)`` uint8 representation.
    """
    if "smiles" not in df.columns:
        raise KeyError("DataFrame must have a 'smiles' column")
    smiles_to_idx, packed, desc = _unpack_cache_arg(cache)
    smiles_values = df["smiles"].astype(str).tolist()
    missing = sorted({s for s in smiles_values if s not in smiles_to_idx})
    if missing:
        raise KeyError(
            f"{len(missing)} SMILES are missing from the feature cache "
            f"(examples: {missing[:5]})"
        )
    feat_idx = np.fromiter(
        (smiles_to_idx[s] for s in smiles_values),
        dtype=np.int64,
        count=len(smiles_values),
    )
    packed_rows = packed[feat_idx]
    morgan = unpack_morgan(packed_rows) if unpack_fp else packed_rows
    return SplitFeatures(feat_idx=feat_idx, morgan=morgan, rdkit_desc=desc[feat_idx])


# ---------------------------------------------------------------------------
# Worker functions
# ---------------------------------------------------------------------------


def _init_featurize_worker(radius: int, n_bits: int) -> None:
    global _FP_RADIUS, _FP_NBITS
    _FP_RADIUS = int(radius)
    _FP_NBITS = int(n_bits)
    RDLogger.DisableLog("rdApp.*")


def _compute_descriptors(mol: Any) -> tuple[list[float], list[int]]:
    values: list[float] = []
    replaced: list[int] = []
    for func in DESCRIPTOR_FUNCTIONS:
        try:
            value = float(func(mol))
        except Exception:  # noqa: BLE001 - rare descriptor failure -> 0.0
            value = float("nan")
        if not np.isfinite(value):
            value = 0.0
            replaced.append(1)
        else:
            replaced.append(0)
        values.append(value)
    return values, replaced


def _featurize_chunk(
    smiles_list: Sequence[str],
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    n_bytes = (_FP_NBITS + 7) // 8
    packed_chunk = np.zeros((len(smiles_list), n_bytes), dtype=np.uint8)
    desc_chunk = np.zeros((len(smiles_list), len(DESCRIPTOR_NAMES)), dtype=np.float32)
    replaced_by_feature = np.zeros(len(DESCRIPTOR_NAMES), dtype=np.int64)
    failed: list[str] = []

    for row, smiles in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            failed.append(str(smiles))
            continue
        bits = morgan_fingerprint_bits(mol, radius=_FP_RADIUS, n_bits=_FP_NBITS)
        packed_chunk[row] = pack_morgan_bits(bits)
        values, replaced = _compute_descriptors(mol)
        desc_chunk[row] = np.asarray(values, dtype=np.float32)
        replaced_by_feature += np.asarray(replaced, dtype=np.int64)
    return packed_chunk, desc_chunk, failed, replaced_by_feature


def _featurize_all(
    smiles_list: Sequence[str],
    radius: int,
    n_bits: int,
    workers: int,
    chunk_size: int = 1000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Featurize all SMILES in parallel; returns packed, desc, per-feature replaces."""
    n = len(smiles_list)
    n_bytes = (n_bits + 7) // 8
    packed_all = np.empty((n, n_bytes), dtype=np.uint8)
    desc_all = np.empty((n, len(DESCRIPTOR_NAMES)), dtype=np.float32)
    replaced_by_feature = np.zeros(len(DESCRIPTOR_NAMES), dtype=np.int64)
    failed: list[str] = []
    chunks = [
        smiles_list[i : i + chunk_size] for i in range(0, n, chunk_size)
    ]

    def _consume(
        offset: int,
        result: tuple[np.ndarray, np.ndarray, list[str], np.ndarray],
        bar: tqdm,
    ) -> int:
        packed_chunk, desc_chunk, failed_chunk, replaced_chunk = result
        m = int(packed_chunk.shape[0])
        packed_all[offset : offset + m] = packed_chunk
        desc_all[offset : offset + m] = desc_chunk
        replaced_by_feature[:] += replaced_chunk
        failed.extend(failed_chunk)
        bar.update(m)
        return offset + m

    if workers <= 1:
        _init_featurize_worker(radius, n_bits)
        with tqdm(total=n, desc="RDKit featurize", unit="mol") as bar:
            offset = 0
            for chunk in chunks:
                offset = _consume(offset, _featurize_chunk(chunk), bar)
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=workers,
            initializer=_init_featurize_worker,
            initargs=(radius, n_bits),
        ) as pool:
            with tqdm(total=n, desc="RDKit featurize", unit="mol") as bar:
                offset = 0
                for result in pool.imap(_featurize_chunk, chunks):
                    offset = _consume(offset, result, bar)

    if failed:
        raise RuntimeError(
            f"Failed to parse {len(failed)} standardized SMILES "
            f"(examples: {failed[:5]})"
        )
    return packed_all, desc_all, replaced_by_feature


# ---------------------------------------------------------------------------
# Optional frozen ChemBERTa embeddings
# ---------------------------------------------------------------------------


def compute_chemberta_embeddings(
    smiles_list: Sequence[str],
    model_name: str = CHEMBERTA_DEFAULT_MODEL,
    batch_size: int = 64,
) -> np.ndarray:
    """Compute frozen mean-pooled ChemBERTa embeddings, shape ``(N, D)`` float32.

    Requires ``torch`` and ``transformers`` (install ``transformers>=4.40``).
    Uses CUDA automatically when available; otherwise CPU.
    """
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise RuntimeError(
            "--embeddings chemberta requires torch and transformers. "
            "Install with: pip install 'transformers>=4.40' torch"
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(device)
    model.eval()

    embeddings: list[np.ndarray] = []
    starts = range(0, len(smiles_list), int(batch_size))
    with torch.no_grad():
        for start in tqdm(starts, desc=f"ChemBERTa {model_name}", unit="batch"):
            batch = [str(s) for s in smiles_list[start : start + int(batch_size)]]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            output = model(**encoded)
            hidden = output.last_hidden_state
            attention = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * attention).sum(dim=1) / attention.sum(dim=1).clamp(
                min=1e-9
            )
            batch_emb = pooled.detach().to(dtype=torch.float32).cpu().numpy()
            embeddings.append(batch_emb.astype(np.float32, copy=False))

    if not embeddings:
        return np.zeros((0, 0), dtype=np.float32)
    result = np.concatenate(embeddings, axis=0).astype(np.float32, copy=False)
    result = np.nan_to_num(result, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return result


# ---------------------------------------------------------------------------
# Config / cache management
# ---------------------------------------------------------------------------


def load_config(config_path: Path) -> tuple[dict[str, Any], Path]:
    with open(config_path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict) or "data" not in cfg:
        raise ValueError(f"Invalid config file: {config_path}")
    project_root = Path(__file__).resolve().parents[2]
    return cfg, project_root


def rel_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def collect_unique_smiles(
    processed_dir: Path, splits: Sequence[str]
) -> tuple[list[str], list[str]]:
    """Union of canonical SMILES across all splits and CiPA 28 (nothing excluded)."""
    paths = [processed_dir / f"cardiosafe_{split}.parquet" for split in splits]
    paths.append(processed_dir / "cipa28.parquet")
    smiles_set: set[str] = set()
    source_names: list[str] = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Processed dataset not found: {path}. Run src/data/ingest.py first."
            )
        df = pd.read_parquet(path, columns=["smiles"])
        values = df["smiles"].dropna().astype(str)
        smiles_set.update(values.tolist())
        source_names.append(path.name)
    smiles_set.discard("")
    return sorted(smiles_set), source_names


def _base_cache_valid(
    features_dir: Path,
    unique_smiles: Sequence[str],
    radius: int,
    n_bits: int,
) -> bool:
    index_path = features_dir / "smiles_index.parquet"
    packed_path = features_dir / "morgan_r2_2048_packed.npy"
    desc_path = features_dir / "rdkit_desc.npy"
    meta_path = features_dir / "rdkit_desc_meta.json"
    if not all(path.exists() for path in (index_path, packed_path, desc_path, meta_path)):
        return False
    try:
        index_df = pd.read_parquet(index_path)
        if {"feat_idx", "smiles"} - set(index_df.columns):
            return False
        n = len(unique_smiles)
        if len(index_df) != n:
            return False
        if index_df["smiles"].astype(str).tolist() != list(unique_smiles):
            return False
        if index_df["feat_idx"].to_numpy(dtype=np.int64).tolist() != list(range(n)):
            return False
        packed = np.load(packed_path, mmap_mode="r")
        desc = np.load(desc_path, mmap_mode="r")
        if packed.shape != (n, (n_bits + 7) // 8) or packed.dtype != np.uint8:
            return False
        if desc.shape != (n, len(DESCRIPTOR_NAMES)) or desc.dtype != np.float32:
            return False
        if not np.isfinite(desc).all():
            return False
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        fp_meta = meta.get("fingerprint", {})
        if (
            fp_meta.get("type") != "morgan"
            or int(fp_meta.get("radius", -1)) != int(radius)
            or int(fp_meta.get("n_bits", -1)) != int(n_bits)
        ):
            return False
        if list(meta.get("feature_names", [])) != list(DESCRIPTOR_NAMES):
            return False
        if int(meta.get("n_unique_smiles", -1)) != n:
            return False
        return True
    except Exception:  # noqa: BLE001 - invalid cache -> rebuild
        return False


def _embeddings_valid(
    features_dir: Path,
    meta: dict[str, Any],
    n_unique: int,
) -> bool:
    emb_path = features_dir / "chemberta_emb.npy"
    if not emb_path.exists():
        return False
    try:
        emb = np.load(emb_path, mmap_mode="r")
        emb_meta = meta.get("chemberta", {})
        if emb.ndim != 2 or emb.shape[0] != n_unique or emb.shape[1] <= 0:
            return False
        return emb_meta.get("model") == CHEMBERTA_DEFAULT_MODEL
    except Exception:  # noqa: BLE001
        return False


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute and cache Morgan fingerprints + RDKit descriptors."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML config (default: configs/default.yaml).",
    )
    parser.add_argument(
        "--embeddings",
        choices=["none", "chemberta"],
        default="none",
        help="Optional frozen embeddings: 'none' (default) or 'chemberta'.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute features even when a valid cache exists.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="RDKit worker processes (default: min(cpu_count, 8)).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for optional ChemBERTa embeddings (default: 64).",
    )
    args = parser.parse_args(argv)

    t_start = time.time()
    config_path = Path(args.config).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    cfg, project_root = load_config(config_path)
    data_cfg = cfg["data"]
    processed_dir = (project_root / str(data_cfg["processed_dir"])).resolve()
    features_dir = processed_dir / "features"
    features_dir.mkdir(parents=True, exist_ok=True)

    splits = [str(s) for s in data_cfg.get("splits", ["tan70", "tan60"])]
    fp_cfg = data_cfg.get("fingerprint", {}) or {}
    fp_type = str(fp_cfg.get("type", "morgan")).lower()
    radius = int(fp_cfg.get("radius", 2))
    n_bits = int(fp_cfg.get("n_bits", 2048))
    if fp_type != "morgan":
        raise ValueError(f"Unsupported fingerprint type: {fp_type!r} (expected 'morgan')")
    workers = args.workers or max(1, min(os.cpu_count() or 1, 8))

    unique_smiles, source_names = collect_unique_smiles(processed_dir, splits)
    n_unique = len(unique_smiles)
    print(
        f"[featurize] Unique canonical SMILES across {source_names}: {n_unique:,}"
    )

    meta_path = features_dir / "rdkit_desc_meta.json"
    if not args.force and _base_cache_valid(features_dir, unique_smiles, radius, n_bits):
        print(f"[featurize] Reusing valid feature cache in {rel_path(features_dir, project_root)}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    else:
        print(
            f"[featurize] Computing Morgan (radius={radius}, n_bits={n_bits}, packed) "
            f"and {len(DESCRIPTOR_NAMES)} RDKit descriptors with {workers} workers..."
        )
        packed, desc, replaced_by_feature = _featurize_all(
            unique_smiles, radius, n_bits, workers
        )
        index_df = pd.DataFrame(
            {
                "feat_idx": np.arange(n_unique, dtype=np.int64),
                "smiles": unique_smiles,
            }
        )
        index_df.to_parquet(features_dir / "smiles_index.parquet", index=False)
        np.save(features_dir / "morgan_r2_2048_packed.npy", packed.astype(np.uint8))
        np.save(features_dir / "rdkit_desc.npy", desc.astype(np.float32))
        n_replaced = int(replaced_by_feature.sum())
        meta = {
            "feature_names": list(DESCRIPTOR_NAMES),
            "dtype": "float32",
            "shape": [int(desc.shape[0]), int(desc.shape[1])],
            "n_unique_smiles": int(n_unique),
            "n_replaced_nonfinite": n_replaced,
            "replaced_nonfinite_by_feature": {
                name: int(count)
                for name, count in zip(DESCRIPTOR_NAMES, replaced_by_feature.tolist())
            },
            "scaling": (
                "raw_unscaled: fit StandardScaler strictly on the train fold in Phase 3"
            ),
            "fingerprint": {
                "type": "morgan",
                "radius": int(radius),
                "n_bits": int(n_bits),
                "file": "morgan_r2_2048_packed.npy",
                "packed_shape": [int(packed.shape[0]), int(packed.shape[1])],
                "packed_dtype": "uint8",
                "packing": "np.packbits(bits, bitorder='big'); use unpack_morgan()",
            },
            "descriptor_file": "rdkit_desc.npy",
            "smiles_index_file": "smiles_index.parquet",
            "source_parquets": source_names,
            "excluded_rows_omitted_from_cache": False,
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(
            f"[featurize] Wrote {n_unique:,} molecules: morgan packed {packed.shape} "
            f"uint8, descriptors {desc.shape} float32, non-finite replaced={n_replaced}"
        )

    if args.embeddings == "chemberta":
        if args.force or not _embeddings_valid(features_dir, meta, n_unique):
            print(
                f"[featurize] Computing frozen ChemBERTa embeddings with "
                f"{CHEMBERTA_DEFAULT_MODEL} (batch_size={args.batch_size})..."
            )
            emb = compute_chemberta_embeddings(
                unique_smiles,
                model_name=CHEMBERTA_DEFAULT_MODEL,
                batch_size=args.batch_size,
            )
            if emb.shape[0] != n_unique:
                raise RuntimeError(
                    f"ChemBERTa embeddings row count {emb.shape[0]} != {n_unique}"
                )
            np.save(features_dir / "chemberta_emb.npy", emb.astype(np.float32))
            meta["chemberta"] = {
                "model": CHEMBERTA_DEFAULT_MODEL,
                "file": "chemberta_emb.npy",
                "dtype": "float32",
                "shape": [int(emb.shape[0]), int(emb.shape[1])],
                "pooling": "attention-mask mean pool (frozen, eval mode)",
            }
            meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            print(f"[featurize] Wrote ChemBERTa embeddings: {emb.shape} float32")
        else:
            print("[featurize] Reusing valid cached ChemBERTa embeddings")

    print(
        f"[featurize] Feature cache ready at {rel_path(features_dir, project_root)} "
        f"in {time.time() - t_start:.1f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
