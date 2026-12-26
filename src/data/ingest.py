#!/usr/bin/env python3
"""Phase 1 data ingestion for CiPA-LTN.

This script:
  1. Downloads the CardioSafe-benchmark v1 / v1.1 files into ``data/raw`` (idempotent,
     with ``--force`` to re-download) and verifies the SHA-256 checksum of
     ``labels_v1.csv`` against ``MANIFEST.json``.
  2. Builds the FDA CiPA 28 reference drug panel (PubChem REST API, cached to
     ``data/raw/cipa28_raw.csv``, with a verified embedded fallback), standardizes
     every molecule with RDKit, and writes ``data/processed/cipa28.parquet``.
  3. Re-standardizes all CardioSafe compounds with RDKit (once), computes Morgan
     (radius=2, 2048-bit) fingerprints and max Tanimoto similarity to CiPA 28
     (once), and merges each split on ``row_idx`` with InChIKey consistency checks.
  4. Removes train rows that duplicate across folds or that match CiPA 28 exactly or
     with Tanimoto >= cutoff (by setting ``fold = "excluded"``; test/val rows are
     preserved), cleans label sentinels, adds boolean ``mask_<col>`` columns, and
     writes ``data/processed/cardiosafe_<split>.parquet`` files.
  5. Prints and writes ``data/processed/ingest_summary.json``.

Usage:
    python src/data/ingest.py --config configs/default.yaml [--force] [--workers N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Sequence
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
import yaml
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize
from tqdm import tqdm

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# FDA CiPA 28 reference drug panel (name, clinical TdP risk).
CIPA28_PANEL: tuple[tuple[str, str], ...] = (
    # High TdP risk (8)
    ("azimilide", "high"),
    ("bepridil", "high"),
    ("dofetilide", "high"),
    ("ibutilide", "high"),
    ("quinidine", "high"),
    ("sotalol", "high"),
    ("vandetanib", "high"),
    ("disopyramide", "high"),
    # Intermediate TdP risk (11)
    ("astemizole", "intermediate"),
    ("chlorpromazine", "intermediate"),
    ("cisapride", "intermediate"),
    ("clarithromycin", "intermediate"),
    ("clozapine", "intermediate"),
    ("domperidone", "intermediate"),
    ("droperidol", "intermediate"),
    ("ondansetron", "intermediate"),
    ("pimozide", "intermediate"),
    ("risperidone", "intermediate"),
    ("terfenadine", "intermediate"),
    # Low TdP risk (9)
    ("diltiazem", "low"),
    ("loratadine", "low"),
    ("metoprolol", "low"),
    ("mexiletine", "low"),
    ("nifedipine", "low"),
    ("nitrendipine", "low"),
    ("ranolazine", "low"),
    ("tamoxifen", "low"),
    ("verapamil", "low"),
)

# Verified PubChem isomeric SMILES (fetched 2026-12-26) used only as a fallback
# when the PubChem REST API is unreachable and the raw cache is absent.
EMBEDDED_CIPA28_SMILES: dict[str, str] = {
    "azimilide": "CN1CCN(CC1)CCCCN2C(=O)CN(C2=O)/N=C/C3=CC=C(O3)C4=CC=C(C=C4)Cl",
    "bepridil": "CC(C)COCC(CN(CC1=CC=CC=C1)C2=CC=CC=C2)N3CCCC3",
    "dofetilide": "CN(CCC1=CC=C(C=C1)NS(=O)(=O)C)CCOC2=CC=C(C=C2)NS(=O)(=O)C",
    "ibutilide": "CCCCCCCN(CC)CCCC(C1=CC=C(C=C1)NS(=O)(=O)C)O",
    "quinidine": "COC1=CC2=C(C=CN=C2C=C1)[C@@H]([C@H]3C[C@@H]4CCN3C[C@@H]4C=C)O",
    "sotalol": "CC(C)NCC(C1=CC=C(C=C1)NS(=O)(=O)C)O",
    "vandetanib": "CN1CCC(CC1)COC2=C(C=C3C(=C2)N=CN=C3NC4=C(C=C(C=C4)Br)F)OC",
    "disopyramide": "CC(C)N(CCC(C1=CC=CC=C1)(C2=CC=CC=N2)C(=O)N)C(C)C",
    "astemizole": "COC1=CC=C(C=C1)CCN2CCC(CC2)NC3=NC4=CC=CC=C4N3CC5=CC=C(C=C5)F",
    "chlorpromazine": "CN(C)CCCN1C2=CC=CC=C2SC3=C1C=C(C=C3)Cl",
    "cisapride": "CO[C@H]1CN(CC[C@H]1NC(=O)C2=CC(=C(C=C2OC)N)Cl)CCCOC3=CC=C(C=C3)F",
    "clarithromycin": (
        "CC[C@@H]1[C@@]([C@@H]([C@H](C(=O)[C@@H](C[C@@]([C@@H]([C@H]([C@@H]"
        "([C@H](C(=O)O1)C)O[C@H]2C[C@@]([C@H]([C@@H](O2)C)O)(C)OC)C)O[C@H]3"
        "[C@@H]([C@H](C[C@H](O3)C)N(C)C)O)(C)OC)C)C)O)(C)O"
    ),
    "clozapine": "CN1CCN(CC1)C2=NC3=C(C=CC(=C3)Cl)NC4=CC=CC=C42",
    "domperidone": "C1CN(CCC1N2C3=C(C=C(C=C3)Cl)NC2=O)CCCN4C5=CC=CC=C5NC4=O",
    "droperidol": "C1CN(CC=C1N2C3=CC=CC=C3NC2=O)CCCC(=O)C4=CC=C(C=C4)F",
    "ondansetron": "CC1=NC=CN1CC2CCC3=C(C2=O)C4=CC=CC=C4N3C",
    "pimozide": "C1CN(CCC1N2C3=CC=CC=C3NC2=O)CCCC(C4=CC=C(C=C4)F)C5=CC=C(C=C5)F",
    "risperidone": "CC1=C(C(=O)N2CCCCC2=N1)CCN3CCC(CC3)C4=NOC5=C4C=CC(=C5)F",
    "terfenadine": (
        "CC(C)(C)C1=CC=C(C=C1)C(CCCN2CCC(CC2)C(C3=CC=CC=C3)(C4=CC=CC=C4)O)O"
    ),
    "diltiazem": (
        "CC(=O)O[C@@H]1[C@@H](SC2=CC=CC=C2N(C1=O)CCN(C)C)C3=CC=C(C=C3)OC"
    ),
    "loratadine": (
        "CCOC(=O)N1CCC(=C2C3=C(CCC4=C2N=CC=C4)C=C(C=C3)Cl)CC1"
    ),
    "metoprolol": "CC(C)NCC(COC1=CC=C(C=C1)CCOC)O",
    "mexiletine": "CC1=C(C(=CC=C1)C)OCC(C)N",
    "nifedipine": (
        "CC1=C(C(C(=C(N1)C)C(=O)OC)C2=CC=CC=C2[N+](=O)[O-])C(=O)OC"
    ),
    "nitrendipine": (
        "CCOC(=O)C1=C(NC(=C(C1C2=CC(=CC=C2)[N+](=O)[O-])C(=O)OC)C)C"
    ),
    "ranolazine": (
        "CC1=C(C(=CC=C1)C)NC(=O)CN2CCN(CC2)CC(COC3=CC=CC=C3OC)O"
    ),
    "tamoxifen": "CC/C(=C(\\C1=CC=CC=C1)/C2=CC=C(C=C2)OCCN(C)C)/C3=CC=CC=C3",
    "verapamil": (
        "CC(C)C(CCCN(C)CCC1=CC(=C(C=C1)OC)OC)(C#N)C2=CC(=C(C=C2)OC)OC"
    ),
}

EMBEDDED_CIPA28_INCHIKEYS: dict[str, str] = {
    "azimilide": "MREBEPTUUMTTIA-PCLIKHOPSA-N",
    "bepridil": "UIEATEWHFDRYRU-UHFFFAOYSA-N",
    "dofetilide": "IXTMWRCNAAVVAI-UHFFFAOYSA-N",
    "ibutilide": "ALOBUEHUHMBRLE-UHFFFAOYSA-N",
    "quinidine": "LOUPRKONTZGTKE-LHHVKLHASA-N",
    "sotalol": "ZBMZVLHSJCTVON-UHFFFAOYSA-N",
    "vandetanib": "UHTHHESEBZOYNR-UHFFFAOYSA-N",
    "disopyramide": "UVTNFZQICZKOEM-UHFFFAOYSA-N",
    "astemizole": "GXDALQBWZGODGZ-UHFFFAOYSA-N",
    "chlorpromazine": "ZPEIMTDSQAKGNT-UHFFFAOYSA-N",
    "cisapride": "DCSUBABJRXZOMT-IRLDBZIGSA-N",
    "clarithromycin": "AGOYDEPGAOXOCK-KCBOHYOISA-N",
    "clozapine": "QZUDBNBUXVUHMW-UHFFFAOYSA-N",
    "domperidone": "FGXWKSZFVQUSTL-UHFFFAOYSA-N",
    "droperidol": "RMEDXOLNCUSCGS-UHFFFAOYSA-N",
    "ondansetron": "FELGMEQIXOGIFQ-UHFFFAOYSA-N",
    "pimozide": "YVUQSNJEYSNKRX-UHFFFAOYSA-N",
    "risperidone": "RAPZEAPATHNIPO-UHFFFAOYSA-N",
    "terfenadine": "GUGOEEXESWIERI-UHFFFAOYSA-N",
    "diltiazem": "HSUGRBWQSSZJOP-RTWAWAEBSA-N",
    "loratadine": "JCCNYMKQOSZNPW-UHFFFAOYSA-N",
    "metoprolol": "IUBSYMUCCVWXPE-UHFFFAOYSA-N",
    "mexiletine": "VLPIATFUUWWMKC-UHFFFAOYSA-N",
    "nifedipine": "HYIMSNHJOBLJNT-UHFFFAOYSA-N",
    "nitrendipine": "PVHUJELLJLJGLN-UHFFFAOYSA-N",
    "ranolazine": "XKLMZUWKNUAPSZ-UHFFFAOYSA-N",
    "tamoxifen": "NKANXQFJJICGDU-QPLCGJKRSA-N",
    "verapamil": "SGTNSNPWRIOYBX-UHFFFAOYSA-N",
}

REQUIRED_REGRESSION_COLS = ("herg_pchembl", "nav15_pchembl", "cav12_pchembl")
REQUIRED_BINARY_COLS = (
    "herg_blocker_10um",
    "herg_blocker_1um",
    "nav15_blocker",
    "cav12_blocker",
)
SENTINEL_VALUES = (-1.0, -999.0)
VALID_FOLDS = ("train", "val", "test", "excluded")
INCHIKEY_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")

# RDKit worker state (one standardizer/fingerprint set per process).
_LFC = None
_UNCHARGER = None
_CIPA_FPS: list[Any] | None = None
_FP_RADIUS = 2
_FP_NBITS = 2048


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _to_builtin(obj: Any) -> Any:
    """Recursively convert numpy/Path objects to JSON-serializable values."""
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def rel_path(path: Path, root: Path) -> str:
    """Return ``path`` relative to ``root`` when possible."""
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(config_path: Path) -> tuple[dict[str, Any], Path]:
    with open(config_path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict) or "data" not in cfg:
        raise ValueError(f"Invalid config file: {config_path}")
    # Anchor relative data paths at the repository containing src/data/ingest.py.
    project_root = Path(__file__).resolve().parents[2]
    return cfg, project_root


def _require_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _require_unique_row_idx(df: pd.DataFrame, name: str) -> None:
    n_dup = int(df["row_idx"].duplicated().sum())
    if n_dup:
        raise ValueError(f"{name} has {n_dup} duplicate row_idx values")


# ---------------------------------------------------------------------------
# Download + checksum verification
# ---------------------------------------------------------------------------


def download_file(url: str, dest: Path, force: bool = False) -> dict[str, Any]:
    """Download ``url`` to ``dest`` unless it already exists (unless ``force``)."""
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return {
            "status": "cached",
            "url": url,
            "bytes": int(dest.stat().st_size),
            "sha256": sha256_file(dest),
        }

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(dest.name + ".part")
    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            with requests.get(url, stream=True, timeout=(30, 300)) as response:
                response.raise_for_status()
                content_length = int(response.headers.get("content-length", 0) or 0)
                with open(tmp_path, "wb") as handle, tqdm(
                    total=content_length or None,
                    unit="B",
                    unit_scale=True,
                    desc=f"download {dest.name}",
                    leave=False,
                ) as bar:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        if chunk:
                            handle.write(chunk)
                            bar.update(len(chunk))
            tmp_path.replace(dest)
            return {
                "status": "downloaded",
                "url": url,
                "bytes": int(dest.stat().st_size),
                "sha256": sha256_file(dest),
            }
        except Exception as exc:  # noqa: BLE001 - retried below
            last_error = exc
            if tmp_path.exists():
                tmp_path.unlink()
            if attempt < 3:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed to download {url} after 3 attempts: {last_error}")


# ---------------------------------------------------------------------------
# CiPA 28 reference panel
# ---------------------------------------------------------------------------


def _fetch_pubchem_cipa(
    name: str, timeout: float = 15.0, retries: int = 3
) -> tuple[dict[str, Any] | None, bool]:
    """Fetch isomeric SMILES + InChIKey from PubChem.

    Returns ``(record_or_none, network_error)`` where ``network_error`` is True
    when the failure looks like a connectivity problem (so callers can stop
    querying PubChem and use the verified embedded dictionary).
    """
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{quote(name, safe='')}/property/IsomericSMILES,InChIKey/JSON"
    )
    network_error = False
    for attempt in range(retries):
        try:
            response = requests.get(url, timeout=timeout)
            if response.status_code == 200:
                payload = response.json()
                props = payload["PropertyTable"]["Properties"][0]
                smiles = (
                    props.get("SMILES")
                    or props.get("IsomericSMILES")
                    or props.get("ConnectivitySMILES")
                )
                inchikey = props.get("InChIKey")
                if smiles and inchikey:
                    return (
                        {
                            "smiles_raw": str(smiles).strip(),
                            "raw_inchikey": str(inchikey).strip(),
                            "cid": str(props.get("CID", "")),
                            "source": "pubchem",
                        },
                        False,
                    )
                return None, False
            if response.status_code == 404:
                return None, False
            if response.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.0 * (attempt + 1))
                continue
        except requests.RequestException:
            network_error = True
        except Exception:  # noqa: BLE001 - malformed response -> fallback
            pass
        if attempt + 1 < retries:
            time.sleep(0.5 * (attempt + 1))
    return None, network_error


def get_cipa28_raw(
    raw_dir: Path, panel: Sequence[tuple[str, str]], force: bool = False
) -> tuple[pd.DataFrame, Path]:
    """Load or build ``data/raw/cipa28_raw.csv`` with raw SMILES for the panel."""
    cache_path = raw_dir / "cipa28_raw.csv"
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    cached: dict[str, dict[str, Any]] = {}
    if not force and cache_path.exists() and cache_path.stat().st_size > 0:
        try:
            cached_df = pd.read_csv(cache_path)
            for rec in cached_df.to_dict("records"):
                name = str(rec.get("drug_name", "")).strip().lower()
                smiles = rec.get("smiles_raw", rec.get("smiles"))
                raw_ik = str(
                    rec.get("raw_inchikey", rec.get("inchikey", "")) or ""
                ).strip().upper()
                expected_key = EMBEDDED_CIPA28_INCHIKEYS.get(name, "")
                if expected_key and raw_ik and raw_ik != expected_key:
                    continue  # stale/corrupt cache row -> refetch
                if name and isinstance(smiles, str) and smiles.strip():
                    cached[name] = {
                        "smiles_raw": smiles.strip(),
                        "raw_inchikey": raw_ik,
                        "cid": str(rec.get("cid", "") or ""),
                        "source": str(rec.get("source", "cache") or "cache"),
                    }
        except Exception:  # noqa: BLE001 - corrupt cache -> rebuild
            cached = {}

    rows: list[dict[str, Any]] = []
    pubchem_disabled = False
    for name, risk in panel:
        rec = cached.get(name)
        if rec is None and not pubchem_disabled:
            fetched, network_error = _fetch_pubchem_cipa(name)
            if fetched is not None:
                rec = fetched
            elif network_error:
                pubchem_disabled = True
            time.sleep(0.3)
        if rec is None:
            rec = {
                "smiles_raw": EMBEDDED_CIPA28_SMILES[name],
                "raw_inchikey": EMBEDDED_CIPA28_INCHIKEYS.get(name, ""),
                "cid": "",
                "source": "embedded_verified",
            }
        rows.append(
            {
                "drug_name": name,
                "tdp_risk": risk,
                "smiles_raw": rec["smiles_raw"],
                "raw_inchikey": rec.get("raw_inchikey", ""),
                "cid": rec.get("cid", ""),
                "source": rec.get("source", "cache"),
            }
        )

    raw_df = pd.DataFrame(
        rows,
        columns=["drug_name", "tdp_risk", "smiles_raw", "raw_inchikey", "cid", "source"],
    )
    raw_df.to_csv(cache_path, index=False)
    return raw_df, cache_path


def _init_rdkit_worker() -> None:
    global _LFC, _UNCHARGER
    if _LFC is None:
        _LFC = rdMolStandardize.LargestFragmentChooser()
    if _UNCHARGER is None:
        _UNCHARGER = rdMolStandardize.Uncharger()


def _standardize_mol(smiles: Any) -> Any:
    """Salt-strip, neutralize, sanitize, and return an RDKit Mol (or None)."""
    if not isinstance(smiles, str):
        return None
    smi = smiles.strip()
    if not smi:
        return None
    if _LFC is None or _UNCHARGER is None:
        _init_rdkit_worker()
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        mol = _LFC.choose(mol)
        if mol is None:
            return None
        mol = _UNCHARGER.uncharge(mol)
        if mol is None:
            return None
        Chem.SanitizeMol(mol)
        return mol
    except Exception:  # noqa: BLE001 - unparseable molecules are dropped
        return None


def _standardize_one(smiles: Any) -> str | None:
    mol = _standardize_mol(smiles)
    if mol is None:
        return None
    try:
        canonical = Chem.MolToSmiles(mol, canonical=True)
        return canonical if canonical else None
    except Exception:  # noqa: BLE001
        return None


def _standardize_chunk(smiles_list: Sequence[Any]) -> list[str | None]:
    _init_rdkit_worker()
    return [_standardize_one(smi) for smi in smiles_list]


def build_cipa28(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Standardize the 28-drug panel and strictly validate identities."""
    _init_rdkit_worker()
    panel_names = {name for name, _ in CIPA28_PANEL}
    missing_verified = sorted(
        panel_names - set(EMBEDDED_CIPA28_SMILES) - set(EMBEDDED_CIPA28_INCHIKEYS)
    )
    if missing_verified:
        raise RuntimeError(f"Missing verified SMILES/InChIKey entries: {missing_verified}")

    records: list[dict[str, Any]] = []
    failures: list[str] = []
    for rec in raw_df.to_dict("records"):
        drug_name = str(rec["drug_name"])
        expected_key = EMBEDDED_CIPA28_INCHIKEYS[drug_name].strip().upper()
        raw_inchikey = str(rec.get("raw_inchikey") or "").strip().upper()
        if raw_inchikey and raw_inchikey != expected_key:
            raise RuntimeError(
                f"CiPA 28 raw InChIKey mismatch for {drug_name}: "
                f"expected {expected_key}, got {raw_inchikey}"
            )
        mol = _standardize_mol(rec["smiles_raw"])
        if mol is None:
            failures.append(drug_name)
            continue
        try:
            canonical = Chem.MolToSmiles(mol, canonical=True)
            inchikey = Chem.MolToInchiKey(mol)
        except Exception:  # noqa: BLE001
            failures.append(drug_name)
            continue
        if not canonical or not INCHIKEY_RE.fullmatch(inchikey or ""):
            failures.append(drug_name)
            continue
        if inchikey != expected_key:
            raise RuntimeError(
                f"CiPA 28 standardized InChIKey mismatch for {drug_name}: "
                f"expected {expected_key}, got {inchikey}"
            )
        records.append(
            {
                "drug_name": drug_name,
                "tdp_risk": str(rec["tdp_risk"]).lower(),
                "smiles": canonical,
                "inchikey": inchikey,
            }
        )

    if failures:
        raise RuntimeError(f"CiPA 28 standardization failed for: {failures}")

    cipa = pd.DataFrame(records, columns=["drug_name", "tdp_risk", "smiles", "inchikey"])
    if len(cipa) != 28:
        raise AssertionError(f"Expected 28 CiPA drugs, got {len(cipa)}")
    if cipa["smiles"].nunique() != 28:
        raise AssertionError("Duplicate canonical SMILES in CiPA 28 panel")
    if cipa["inchikey"].nunique() != 28:
        raise AssertionError("Duplicate InChIKeys in CiPA 28 panel")
    if not all(len(ik) == 27 and INCHIKEY_RE.fullmatch(ik) for ik in cipa["inchikey"]):
        raise AssertionError("CiPA 28 InChIKeys must be standard 27-character keys")
    expected_risks = {"high": 8, "intermediate": 11, "low": 9}
    actual_risks = {risk: int((cipa["tdp_risk"] == risk).sum()) for risk in expected_risks}
    if actual_risks != expected_risks:
        raise AssertionError(f"Unexpected CiPA 28 TdP risk counts: {actual_risks}")

    meta = {
        "n_drugs": int(len(cipa)),
        "tdp_risk_counts": actual_risks,
        "unique_canonical_smiles": int(cipa["smiles"].nunique()),
        "unique_inchikeys": int(cipa["inchikey"].nunique()),
        "all_inchikeys_standard_27_char": True,
        "identity_validation": (
            "strict: raw and standardized InChIKeys must match the verified PubChem panel"
        ),
        "verified_inchikey_matches": int(len(cipa)),
        "raw_source_counts": {
            str(k): int(v) for k, v in raw_df["source"].value_counts().to_dict().items()
        },
    }
    return cipa, meta


# ---------------------------------------------------------------------------
# Morgan fingerprint scoring against CiPA 28 (computed once)
# ---------------------------------------------------------------------------


def _init_fingerprint_worker(cipa_smiles: Sequence[str], radius: int, n_bits: int) -> None:
    global _CIPA_FPS, _FP_RADIUS, _FP_NBITS
    _FP_RADIUS = int(radius)
    _FP_NBITS = int(n_bits)
    fps = []
    for smi in cipa_smiles:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise ValueError(f"Invalid CiPA 28 SMILES for fingerprinting: {smi!r}")
        fps.append(
            AllChem.GetMorganFingerprintAsBitVect(mol, radius=_FP_RADIUS, nBits=_FP_NBITS)
        )
    _CIPA_FPS = fps


def _score_cipa_chunk(smiles_list: Sequence[str]) -> list[float]:
    if _CIPA_FPS is None:
        raise RuntimeError("Fingerprint worker is not initialized")
    scores: list[float] = []
    for smi in smiles_list:
        try:
            mol = Chem.MolFromSmiles(str(smi))
            if mol is None:
                scores.append(-1.0)
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(
                mol, radius=_FP_RADIUS, nBits=_FP_NBITS
            )
            sims = DataStructs.BulkTanimotoSimilarity(fp, _CIPA_FPS)
            scores.append(float(max(sims)) if len(sims) else 0.0)
        except Exception:  # noqa: BLE001
            scores.append(-1.0)
    return scores


def _parallel_chunks(
    func: Callable[[Sequence[Any]], list[Any]],
    items: Sequence[Any],
    workers: int,
    desc: str,
    initializer: Callable[..., None] | None = None,
    initargs: tuple[Any, ...] = (),
    task_chunk_size: int = 500,
) -> list[Any]:
    """Apply ``func`` to chunks of ``items`` in worker processes, preserving order."""
    items = list(items)
    if not items:
        return []
    chunks = [
        items[i : i + task_chunk_size] for i in range(0, len(items), task_chunk_size)
    ]
    results: list[Any] = []
    if workers <= 1:
        if initializer is not None:
            initializer(*initargs)
        with tqdm(total=len(items), desc=desc, unit="mol") as bar:
            for chunk in chunks:
                chunk_results = func(chunk)
                results.extend(chunk_results)
                bar.update(len(chunk))
        return results

    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=workers, initializer=initializer, initargs=initargs) as pool:
        with tqdm(total=len(items), desc=desc, unit="mol") as bar:
            for chunk_results in pool.imap(func, chunks):
                results.extend(chunk_results)
                bar.update(len(chunk_results))
    return results


# ---------------------------------------------------------------------------
# Per-split CardioSafe processing
# ---------------------------------------------------------------------------


def _clean_label_series(
    series: pd.Series, is_binary: bool
) -> tuple[pd.Series, dict[str, int]]:
    values = pd.to_numeric(series, errors="coerce").astype("float64")
    n_nonfinite = int((values.notna() & ~np.isfinite(values)).sum())
    values = values.where(np.isfinite(values), np.nan)
    n_sentinel = int(values.isin(SENTINEL_VALUES).sum())
    if is_binary:
        invalid = values.notna() & ~values.isin([0.0, 1.0])
        n_invalid = int(invalid.sum())
        values = values.mask(invalid, np.nan)
    else:
        n_invalid = 0
        values = values.mask(values.isin(SENTINEL_VALUES), np.nan)
    stats = {
        "non_finite_replaced_with_nan": n_nonfinite,
        "sentinel_replaced_with_nan": n_sentinel,
        "invalid_binary_replaced_with_nan": n_invalid,
    }
    return values, stats


def _clean_label_columns(
    df: pd.DataFrame,
    regression_cols: Sequence[str],
    binary_cols: Sequence[str],
    exploratory_cols: Sequence[str],
) -> dict[str, dict[str, int]]:
    """Set missing/sentinel labels to NaN, enforce {0,1} binaries, add masks."""
    stats: dict[str, dict[str, int]] = {}
    for col in regression_cols:
        df[col], stats[col] = _clean_label_series(df[col], is_binary=False)
    for col in list(binary_cols) + list(exploratory_cols):
        df[col], stats[col] = _clean_label_series(df[col], is_binary=True)
    for col in list(regression_cols) + list(binary_cols) + list(exploratory_cols):
        df[f"mask_{col}"] = df[col].notna().to_numpy(dtype=bool)
    return stats


def _resolve_duplicates(merged: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Deduplicate canonical SMILES and exclude train rows on cross-fold overlap."""
    rows_before = int(len(merged))
    unique_before = int(merged["smiles"].nunique())

    dup_mask = merged.duplicated(subset=["smiles", "fold"], keep="first")
    duplicate_rows_removed = int(dup_mask.sum())
    dup_by_fold = {
        fold: int((dup_mask & (merged["fold"] == fold)).sum()) for fold in VALID_FOLDS
    }
    merged = merged.loc[~dup_mask].reset_index(drop=True)

    # If a canonical SMILES spans train and val/test, keep it out of train.
    pairs = merged[["smiles", "fold"]].drop_duplicates()
    fold_flags = (
        pairs.assign(
            _is_train=pairs["fold"] == "train",
            _is_eval=pairs["fold"].isin(["val", "test"]),
        )
        .groupby("smiles", sort=False)[["_is_train", "_is_eval"]]
        .any()
    )
    conflict_smiles = set(
        fold_flags.index[fold_flags["_is_train"] & fold_flags["_is_eval"]].tolist()
    )
    train_conflict_mask = (merged["fold"] == "train") & merged["smiles"].isin(
        conflict_smiles
    )
    cross_train_rows = int(train_conflict_mask.sum())
    cross_train_smiles = int(merged.loc[train_conflict_mask, "smiles"].nunique())
    merged.loc[train_conflict_mask, "fold"] = "excluded"

    # Remaining val/test duplicates: keep lowest row_idx, exclude extras.
    eval_mask = merged["fold"].isin(["val", "test"])
    eval_rows = merged.loc[eval_mask, ["smiles", "row_idx"]]
    eval_keep = eval_rows.drop_duplicates(subset=["smiles"], keep="first")
    eval_dup_idx = eval_rows.index.difference(eval_keep.index)
    eval_dup_rows = int(len(eval_dup_idx))
    eval_dup_smiles = int(merged.loc[eval_dup_idx, "smiles"].nunique())
    if eval_dup_rows:
        merged.loc[eval_dup_idx, "fold"] = "excluded"

    non_excluded = merged["fold"].isin(["train", "val", "test"])
    stats: dict[str, Any] = {
        "rows_before": rows_before,
        "rows_after": int(len(merged)),
        "duplicate_rows_removed": duplicate_rows_removed,
        "duplicate_rows_removed_by_fold": dup_by_fold,
        "unique_canonical_smiles_before": unique_before,
        "unique_canonical_smiles_after": int(merged["smiles"].nunique()),
        "unique_canonical_smiles_non_excluded_after": int(
            merged.loc[non_excluded, "smiles"].nunique()
        ),
        "non_excluded_rows_after": int(non_excluded.sum()),
        "cross_fold_conflict_smiles": int(len(conflict_smiles)),
        "cross_fold_train_rows_excluded": cross_train_rows,
        "cross_fold_train_smiles_excluded": cross_train_smiles,
        "cross_fold_eval_duplicate_rows_excluded": eval_dup_rows,
        "cross_fold_eval_duplicate_smiles_excluded": eval_dup_smiles,
    }
    return merged, stats


def _apply_cipa_filter(
    merged: pd.DataFrame,
    sim_map: dict[str, float],
    cipa_smiles_set: set[str],
    cutoff: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Exclude CiPA 28 exact matches and Tanimoto >= cutoff analogs from train."""
    train_rows_before = int((merged["fold"] == "train").sum())
    sims = merged["smiles"].map(sim_map).astype("float64")
    n_missing = int(sims.isna().sum())
    if n_missing:
        sims = sims.fillna(1.0)  # conservative: treat unscorable as analogs

    exact_mask = (merged["fold"] == "train") & merged["smiles"].isin(cipa_smiles_set)
    exact_rows = int(exact_mask.sum())
    exact_smiles = int(merged.loc[exact_mask, "smiles"].nunique())
    merged.loc[exact_mask, "fold"] = "excluded"
    train_rows_after_exact = train_rows_before - exact_rows

    analog_mask = (merged["fold"] == "train") & (sims >= cutoff)
    analog_rows = int(analog_mask.sum())
    analog_smiles = int(merged.loc[analog_mask, "smiles"].nunique())
    merged.loc[analog_mask, "fold"] = "excluded"
    train_rows_after_analog = train_rows_after_exact - analog_rows

    stats: dict[str, Any] = {
        "train_rows_before_filtering": train_rows_before,
        "train_rows_after_exact_removal": train_rows_after_exact,
        "train_rows_after_analog_removal": train_rows_after_analog,
        "unscorable_smiles_treated_as_analogs": n_missing,
        "exact_cipa28_removed_from_train": {
            "rows": exact_rows,
            "unique_smiles": exact_smiles,
            "train_rows_before": train_rows_before,
            "train_rows_after": train_rows_after_exact,
        },
        "analog_tanimoto_ge_cutoff_removed_from_train": {
            "rows": analog_rows,
            "unique_smiles": analog_smiles,
            "tanimoto_cutoff": float(cutoff),
            "excludes_exact_matches": True,
            "train_rows_before": train_rows_after_exact,
            "train_rows_after": train_rows_after_analog,
        },
        "total_cipa_related_rows_removed_from_train": int(exact_rows + analog_rows),
    }
    return merged, stats


def process_split(
    split_name: str,
    split_df: pd.DataFrame,
    compounds_valid: pd.DataFrame,
    labels_df: pd.DataFrame,
    sim_map: dict[str, float],
    cipa_smiles_set: set[str],
    cutoff: float,
    regression_cols: Sequence[str],
    binary_cols: Sequence[str],
    exploratory_cols: Sequence[str],
    processed_dir: Path,
) -> dict[str, Any]:
    all_label_cols = list(regression_cols) + list(binary_cols) + list(exploratory_cols)

    split = split_df[["row_idx", "inchikey", "fold"]].copy()
    split["fold"] = split["fold"].astype(str).str.strip()
    bad_folds = sorted(set(split["fold"]) - set(VALID_FOLDS))
    if bad_folds:
        raise ValueError(f"{split_name}: unexpected fold values: {bad_folds}")
    input_rows = int(len(split))

    valid_compounds = compounds_valid[["row_idx", "smiles", "inchikey"]].rename(
        columns={"inchikey": "inchikey_compounds"}
    )
    valid_idx = set(valid_compounds["row_idx"].tolist())
    rows_with_standardized_smiles = int(split["row_idx"].isin(valid_idx).sum())
    dropped_unparseable = input_rows - rows_with_standardized_smiles

    labels = labels_df[["row_idx", "inchikey"] + all_label_cols].rename(
        columns={"inchikey": "inchikey_labels"}
    )
    spl = split.rename(columns={"inchikey": "inchikey_split"})
    merged = valid_compounds.merge(labels, on="row_idx", how="inner").merge(
        spl, on="row_idx", how="inner"
    )
    rows_after_merge = int(len(merged))
    missing_join_rows = max(rows_with_standardized_smiles - rows_after_merge, 0)

    # Verify InChIKey consistency across compounds, labels, and split files.
    ik_ok = (
        merged["inchikey_compounds"].notna()
        & merged["inchikey_labels"].notna()
        & merged["inchikey_split"].notna()
        & (merged["inchikey_compounds"] == merged["inchikey_labels"])
        & (merged["inchikey_compounds"] == merged["inchikey_split"])
    )
    inchikey_mismatches_dropped = int((~ik_ok).sum())
    if inchikey_mismatches_dropped:
        merged = merged.loc[ik_ok].copy()
    merged["inchikey"] = merged["inchikey_compounds"].astype(str)
    merged = merged.drop(
        columns=["inchikey_compounds", "inchikey_labels", "inchikey_split"]
    )
    merged = merged.sort_values("row_idx", kind="mergesort").reset_index(drop=True)
    merged["fold"] = merged["fold"].astype("object")

    label_cleaning = _clean_label_columns(
        merged, regression_cols, binary_cols, exploratory_cols
    )
    merged, dedup_stats = _resolve_duplicates(merged)
    merged, leakage_stats = _apply_cipa_filter(
        merged, sim_map, cipa_smiles_set, cutoff
    )

    # Internal safety checks before writing.
    train_smiles = set(
        merged.loc[merged["fold"] == "train", "smiles"].astype(str).tolist()
    )
    eval_smiles = set(
        merged.loc[merged["fold"].isin(["val", "test"]), "smiles"].astype(str).tolist()
    )
    if train_smiles & eval_smiles:
        raise RuntimeError(
            f"{split_name}: canonical SMILES remain in both train and val/test"
        )
    if train_smiles & cipa_smiles_set:
        raise RuntimeError(f"{split_name}: exact CiPA 28 SMILES remain in train")
    max_train_sim = 0.0
    if train_smiles:
        train_sims = pd.Series(sorted(train_smiles)).map(sim_map).astype("float64")
        if train_sims.isna().any():
            raise RuntimeError(f"{split_name}: missing Tanimoto score for a train SMILES")
        max_train_sim = float(train_sims.max())
        if max_train_sim >= cutoff:
            raise RuntimeError(
                f"{split_name}: train SMILES with Tanimoto {max_train_sim:.4f} "
                f">= {cutoff} remains"
            )

    per_fold_counts = {
        fold: int((merged["fold"] == fold).sum()) for fold in VALID_FOLDS
    }
    per_channel_labelled_counts: dict[str, Any] = {}
    for col in all_label_cols:
        per_channel_labelled_counts[col] = {
            "overall": int(merged[col].notna().sum()),
            "by_fold": {
                fold: int(merged.loc[merged["fold"] == fold, col].notna().sum())
                for fold in VALID_FOLDS
            },
        }

    mask_cols = [f"mask_{col}" for col in all_label_cols]
    out_cols = ["row_idx", "smiles", "inchikey", "fold"] + all_label_cols + mask_cols
    out = merged[out_cols].copy()
    out["row_idx"] = out["row_idx"].astype("int64")
    out["smiles"] = out["smiles"].astype(str)
    out["inchikey"] = out["inchikey"].astype(str)
    out["fold"] = out["fold"].astype(str)
    for col in all_label_cols:
        out[col] = out[col].astype("float64")
        out[f"mask_{col}"] = out[f"mask_{col}"].astype(bool)
    out = out.sort_values("row_idx", kind="mergesort").reset_index(drop=True)

    non_excluded_mask = out["fold"].isin(["train", "val", "test"])
    final_non_excluded_rows = int(non_excluded_mask.sum())
    final_unique_non_excluded_smiles = int(out.loc[non_excluded_mask, "smiles"].nunique())
    if final_non_excluded_rows != final_unique_non_excluded_smiles:
        raise RuntimeError(
            f"{split_name}: non-excluded folds still contain duplicate canonical SMILES"
        )

    out_path = processed_dir / f"cardiosafe_{split_name}.parquet"
    out.to_parquet(out_path, index=False)

    return {
        "split": split_name,
        "input_rows": input_rows,
        "standardization": {
            "rows_before": input_rows,
            "rows_after": rows_with_standardized_smiles,
            "rows_dropped_unparseable": int(dropped_unparseable),
        },
        "merge": {
            "rows_after_merge": rows_after_merge,
            "missing_join_rows": int(missing_join_rows),
            "inchikey_mismatches_dropped": inchikey_mismatches_dropped,
        },
        "label_cleaning": label_cleaning,
        "deduplication": dedup_stats,
        "leakage_filtering": {
            **leakage_stats,
            "max_tanimoto_remaining_in_train": max_train_sim,
            "exact_cipa28_remaining_in_train": 0,
        },
        "per_fold_counts": per_fold_counts,
        "per_channel_labelled_counts": per_channel_labelled_counts,
        "final_rows": int(len(out)),
        "final_unique_canonical_smiles": int(out["smiles"].nunique()),
        "final_non_excluded_rows": final_non_excluded_rows,
        "final_unique_non_excluded_smiles": final_unique_non_excluded_smiles,
        "output_path": str(out_path),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download, standardize, and anti-leakage-filter CardioSafe-benchmark."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to YAML config (default: configs/default.yaml).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Re-download raw CardioSafe files and refresh cipa28_raw.csv "
            "even when cached files exist."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Number of RDKit worker processes (default: min(cpu_count, 8)).",
    )
    args = parser.parse_args(argv)

    t_start = time.time()
    config_path = Path(args.config).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    cfg, project_root = load_config(config_path)

    data_cfg = cfg["data"]
    base_url = str(data_cfg["cardiosafe_base_url"]).rstrip("/")
    raw_dir = (project_root / str(data_cfg["raw_dir"])).resolve()
    processed_dir = (project_root / str(data_cfg["processed_dir"])).resolve()
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    splits = [str(s) for s in data_cfg["splits"]]
    cutoff = float(data_cfg["cipa_tanimoto_cutoff"])
    fp_cfg = data_cfg.get("fingerprint", {}) or {}
    fp_type = str(fp_cfg.get("type", "morgan")).lower()
    radius = int(fp_cfg.get("radius", 2))
    n_bits = int(fp_cfg.get("n_bits", 2048))
    if fp_type != "morgan":
        raise ValueError(f"Unsupported fingerprint type: {fp_type!r} (expected 'morgan')")

    workers = args.workers or max(1, min(os.cpu_count() or 1, 8))

    labels_cfg = cfg.get("labels", {}) or {}
    regression_cols = list(labels_cfg.get("regression_cols", REQUIRED_REGRESSION_COLS))
    binary_cols = list(labels_cfg.get("binary_cols", REQUIRED_BINARY_COLS))
    exploratory_cols = list(labels_cfg.get("exploratory_cols", ["iks_blocker"]))
    all_label_cols = regression_cols + binary_cols + exploratory_cols
    missing_required_labels = sorted(
        set(REQUIRED_REGRESSION_COLS + REQUIRED_BINARY_COLS) - set(all_label_cols)
    )
    if missing_required_labels:
        raise ValueError(
            f"Config labels section is missing required columns: {missing_required_labels}"
        )

    # ------------------------------------------------------------------
    # 1. Download raw files + verify labels checksum
    # ------------------------------------------------------------------
    files_cfg = data_cfg["cardiosafe_files"]
    needed: list[tuple[str, str]] = [
        ("compounds", str(files_cfg["compounds"])),
        ("labels", str(files_cfg["labels"])),
        ("manifest", str(files_cfg["manifest"])),
    ]
    for split in splits:
        key = f"split_{split}"
        if key not in files_cfg:
            raise KeyError(f"Missing config data.cardiosafe_files.{key}")
        needed.append((split, str(files_cfg[key])))

    downloads: dict[str, Any] = {}
    local_paths: dict[str, Path] = {}
    for name, remote_path in needed:
        url = f"{base_url}/{remote_path.lstrip('/')}"
        dest = raw_dir / Path(remote_path).name
        info = download_file(url, dest, force=args.force)
        info["local_path"] = rel_path(dest, project_root)
        downloads[name] = info
        local_paths[name] = dest

    manifest = json.loads(local_paths["manifest"].read_text(encoding="utf-8"))
    labels_filename = local_paths["labels"].name
    expected_sha = manifest.get("checksums", {}).get(labels_filename)
    if not expected_sha:
        raise KeyError(
            f"MANIFEST.json has no checksum entry for {labels_filename!r}"
        )
    actual_sha = sha256_file(local_paths["labels"])
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"SHA-256 mismatch for {labels_filename}: "
            f"expected {expected_sha}, got {actual_sha}"
        )
    labels_checksum = {
        "file": labels_filename,
        "expected_sha256": expected_sha,
        "actual_sha256": actual_sha,
        "verified": True,
    }
    print(f"[ingest] Verified SHA-256 of {labels_filename}: {actual_sha}")

    # ------------------------------------------------------------------
    # 2. Build FDA CiPA 28 panel
    # ------------------------------------------------------------------
    cipa_raw, cipa_cache_path = get_cipa28_raw(raw_dir, CIPA28_PANEL, force=args.force)
    cipa28, cipa_meta = build_cipa28(cipa_raw)
    cipa_path = processed_dir / "cipa28.parquet"
    cipa28.to_parquet(cipa_path, index=False)
    cipa_meta["raw_cache_path"] = rel_path(cipa_cache_path, project_root)
    cipa_meta["output_path"] = rel_path(cipa_path, project_root)
    print(
        f"[ingest] Built CiPA 28 panel: {len(cipa28)} drugs, "
        f"{cipa28['smiles'].nunique()} unique canonical SMILES "
        f"(raw sources: {cipa_meta['raw_source_counts']})"
    )

    # ------------------------------------------------------------------
    # 3. Load CardioSafe files and standardize compounds ONCE
    # ------------------------------------------------------------------
    compounds = pd.read_csv(local_paths["compounds"], dtype={"row_idx": "int64"})
    _require_columns(compounds, {"row_idx", "smiles", "inchikey"}, "compounds.csv")
    _require_unique_row_idx(compounds, "compounds.csv")

    labels_df = pd.read_csv(local_paths["labels"], dtype={"row_idx": "int64"})
    _require_columns(
        labels_df, {"row_idx", "inchikey"} | set(all_label_cols), labels_filename
    )
    _require_unique_row_idx(labels_df, labels_filename)

    split_frames: dict[str, pd.DataFrame] = {}
    for split in splits:
        sdf = pd.read_csv(local_paths[split], dtype={"row_idx": "int64"})
        _require_columns(sdf, {"row_idx", "inchikey", "fold"}, local_paths[split].name)
        _require_unique_row_idx(sdf, local_paths[split].name)
        split_frames[split] = sdf

    rows_before_std = int(len(compounds))
    compounds["_raw_smiles"] = (
        compounds["smiles"].fillna("").astype(str).str.strip()
    )
    unique_raw = [s for s in pd.unique(compounds["_raw_smiles"]).tolist() if s]
    print(
        f"[ingest] Re-standardizing {len(unique_raw):,} unique input SMILES with RDKit "
        f"({workers} workers; computed once for all splits)..."
    )
    std_results = _parallel_chunks(
        _standardize_chunk,
        unique_raw,
        workers=workers,
        desc="RDKit standardize",
        initializer=_init_rdkit_worker,
        task_chunk_size=500,
    )
    raw_to_std = dict(zip(unique_raw, std_results))
    compounds["smiles_std"] = compounds["_raw_smiles"].map(raw_to_std)
    valid_mask = compounds["smiles_std"].notna()
    rows_after_std = int(valid_mask.sum())
    failed_unique = int(sum(1 for value in std_results if value is None))

    compounds_valid = (
        compounds.loc[valid_mask, ["row_idx", "smiles_std", "inchikey"]]
        .rename(columns={"smiles_std": "smiles"})
        .copy()
    )
    compounds_valid["smiles"] = compounds_valid["smiles"].astype(str)
    compounds_valid = compounds_valid.reset_index(drop=True)
    rows_changed_by_std = int(
        (
            compounds.loc[valid_mask, "_raw_smiles"].to_numpy()
            != compounds_valid["smiles"].to_numpy()
        ).sum()
    )
    unique_std = pd.unique(compounds_valid["smiles"]).tolist()
    print(
        f"[ingest] Standardization complete: {rows_after_std:,}/{rows_before_std:,} rows "
        f"valid ({rows_before_std - rows_after_std:,} dropped), "
        f"{len(unique_std):,} unique canonical SMILES"
    )

    # ------------------------------------------------------------------
    # 4. Score Morgan Tanimoto vs CiPA 28 ONCE (reused by both splits)
    # ------------------------------------------------------------------
    cipa_smiles_list = cipa28["smiles"].astype(str).tolist()
    cipa_smiles_set = set(cipa_smiles_list)
    print(
        f"[ingest] Scoring {len(unique_std):,} unique canonical SMILES against CiPA 28 "
        f"(Morgan radius={radius}, nBits={n_bits}, cutoff={cutoff}) ONCE..."
    )
    max_sims = _parallel_chunks(
        _score_cipa_chunk,
        unique_std,
        workers=workers,
        desc="CiPA Tanimoto",
        initializer=_init_fingerprint_worker,
        initargs=(cipa_smiles_list, radius, n_bits),
        task_chunk_size=500,
    )
    sim_map: dict[str, float] = {}
    unscorable = 0
    for smi, value in zip(unique_std, max_sims):
        try:
            score = float(value)
        except (TypeError, ValueError):
            score = float("nan")
        if not np.isfinite(score) or score < 0.0:
            # Safety-first: unscorable molecules are treated as analogs.
            score = 1.0
            unscorable += 1
        sim_map[smi] = score
    print(
        f"[ingest] Tanimoto scoring complete for {len(sim_map):,} unique SMILES "
        f"({unscorable} unscorable)"
    )

    global_standardization = {
        "rows_before": rows_before_std,
        "rows_after": rows_after_std,
        "rows_dropped_unparseable": int(rows_before_std - rows_after_std),
        "unique_input_smiles": int(len(unique_raw)),
        "unique_smiles_failed_standardization": failed_unique,
        "unique_standardized_smiles": int(len(unique_std)),
        "rows_changed_by_standardization": rows_changed_by_std,
        "pipeline": [
            "Chem.MolFromSmiles",
            "LargestFragmentChooser",
            "Uncharger",
            "Chem.SanitizeMol",
            "Chem.MolToSmiles(canonical=True)",
            "Chem.MolToInchiKey (CiPA 28 panel)",
        ],
    }
    fingerprint_scoring = {
        "computed_once_for_all_splits": True,
        "unique_standardized_smiles_scored": int(len(unique_std)),
        "unscorable_smiles_treated_as_analogs": int(unscorable),
        "fingerprint": {"type": fp_type, "radius": radius, "n_bits": n_bits},
        "cipa28_reference_smiles": int(len(cipa_smiles_list)),
        "cipa_tanimoto_cutoff": cutoff,
        "unique_compounds_exact_match_to_cipa28": int(
            sum(1 for smi in unique_std if smi in cipa_smiles_set)
        ),
        "unique_compounds_tanimoto_ge_cutoff_to_cipa28": int(
            sum(1 for smi in unique_std if sim_map[smi] >= cutoff)
        ),
    }

    # ------------------------------------------------------------------
    # 5. Process each split (shared standardized SMILES + sim_map)
    # ------------------------------------------------------------------
    split_summaries: dict[str, Any] = {}
    for split in splits:
        print(f"[ingest] Processing split {split}...")
        stats = process_split(
            split_name=split,
            split_df=split_frames[split],
            compounds_valid=compounds_valid,
            labels_df=labels_df,
            sim_map=sim_map,
            cipa_smiles_set=cipa_smiles_set,
            cutoff=cutoff,
            regression_cols=regression_cols,
            binary_cols=binary_cols,
            exploratory_cols=exploratory_cols,
            processed_dir=processed_dir,
        )
        stats["output_path"] = rel_path(Path(stats["output_path"]), project_root)
        split_summaries[split] = stats
        lf = stats["leakage_filtering"]
        print(
            f"[ingest] {split}: {stats['per_fold_counts']}, "
            f"exact CiPA removed={lf['exact_cipa28_removed_from_train']['rows']}, "
            f"analog removed={lf['analog_tanimoto_ge_cutoff_removed_from_train']['rows']}"
        )

    # ------------------------------------------------------------------
    # 6. Write and print JSON summary
    # ------------------------------------------------------------------
    summary_path = processed_dir / "ingest_summary.json"
    summary = {
        "config_path": rel_path(config_path, project_root),
        "project_root": str(project_root),
        "downloads": downloads,
        "labels_checksum": labels_checksum,
        "cipa28": cipa_meta,
        "cardiosafe": {
            "standardization": global_standardization,
            "fingerprint_scoring": fingerprint_scoring,
            "splits": split_summaries,
        },
        "outputs": {
            "cipa28": rel_path(cipa_path, project_root),
            **{
                f"cardiosafe_{split}": split_summaries[split]["output_path"]
                for split in splits
            },
            "ingest_summary": rel_path(summary_path, project_root),
        },
        "timing_seconds": {"total": round(time.time() - t_start, 2)},
    }
    summary = _to_builtin(summary)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
