# NEXT_PROMPT.md — Phase 1 Handoff for DeepSeek-V4.1-Flash

Build **`src/data/ingest.py`** (and only `src/data/ingest.py` plus any tiny helper if strictly needed inside `src/data/`). Do **not** build the training pipeline or model files yet.

## Context & Verified Upstream Schema

Repository: `https://github.com/AppliedScientific/CardioSafe-benchmark`  
Raw base URL: `https://raw.githubusercontent.com/AppliedScientific/CardioSafe-benchmark/main`

Use the **v1.1 audit-clean** splits (`tan70_v1_1.csv` and `tan60_v1_1.csv`):

| Remote path | Rows | Exact columns | Notes |
| --- | --- | --- | --- |
| `data/compounds/compounds.csv` | 334,444 | `row_idx, smiles, inchikey` | Canonical RDKit SMILES, salt-stripped & neutralized |
| `data/labels/labels_v1.csv` | 334,444 | `row_idx, inchikey, herg_pchembl, herg_blocker_10um, herg_blocker_1um, nav15_pchembl, nav15_blocker, cav12_pchembl, cav12_blocker, iks_blocker` | NaN-sparse matrix |
| `data/labels/MANIFEST.json` | — | JSON provenance | Contains SHA-256 checksum for `labels_v1.csv` |
| `data/splits/tan70_v1_1.csv` | 334,444 | `row_idx, inchikey, fold` | `fold` ∈ `{train, val, test, excluded}` |
| `data/splits/tan60_v1_1.csv` | 334,444 | `row_idx, inchikey, fold` | `fold` ∈ `{train, val, test, excluded}` |

## Exact Requirements for `src/data/ingest.py`

1. **CLI interface**:
   ```bash
   python src/data/ingest.py --config configs/default.yaml
   ```
   Read URLs, directories, split names, Tanimoto cutoff (`0.85`), and fingerprint parameters (`morgan`, radius `2`, `2048` bits) from `configs/default.yaml`.

2. **Idempotent download** into `data/raw/`:
   - Download `compounds.csv`, `labels_v1.csv`, `MANIFEST.json`, `tan70_v1_1.csv`, and `tan60_v1_1.csv` from `cardiosafe_base_url`.
   - Skip download if the file already exists locally (support `--force` to re-download).
   - Verify SHA-256 of `labels_v1.csv` against `MANIFEST.json["checksums"]["labels_v1.csv"]`.

3. **FDA CiPA 28 Reference Drug Panel** -> `data/processed/cipa28.parquet`:
   - Include all 28 FDA CiPA drugs with columns: `drug_name`, `tdp_risk` (`high`, `intermediate`, or `low`), `smiles`, `inchikey`.
   - High (8): `azimilide`, `bepridil`, `dofetilide`, `ibutilide`, `quinidine`, `sotalol`, `vandetanib`, `disopyramide`
   - Intermediate (11): `astemizole`, `chlorpromazine`, `cisapride`, `clarithromycin`, `clozapine`, `domperidone`, `droperidol`, `ondansetron`, `pimozide`, `risperidone`, `terfenadine`
   - Low (9): `diltiazem`, `loratadine`, `metoprolol`, `mexiletine`, `nifedipine`, `nitrendipine`, `ranolazine`, `tamoxifen`, `verapamil`
   - Resolve/validate SMILES via PubChem REST API (cached to `data/raw/cipa28_raw.csv`) or a verified embedded SMILES dictionary, then **standardize every molecule with RDKit** (salt strip via `LargestFragmentChooser` or `SaltRemover`, charge neutralization via `rdMolStandardize.Uncharger`, sanitize, canonical SMILES, standard 27-char InChIKey). Assert `len(cipa28) == 28` and 28 unique canonical SMILES.

4. **CardioSafe Standardization & Strict Anti-Leakage Filtering**:
   - Merge `compounds.csv`, `labels_v1.csv`, and the split file on `row_idx` (verify `inchikey` consistency).
   - Re-standardize `smiles` with RDKit (same canonicalization pipeline as CiPA 28; drop any unparseable rows and log the count).
   - Deduplicate by canonical `smiles` (log before/after counts). Ensure no canonical `smiles` appears in both `train` and `test` or `train` and `val` (if a duplicate spans folds, keep it out of `train`).
   - **HARD ANTI-LEAKAGE RULE**: Remove from `train` (do **not** silently drop from `test`/`val`, or set `fold = "excluded"` / remove from `train` rows) every molecule that:
     - has an exact canonical `smiles` match to any CiPA 28 drug, OR
     - has Morgan (`radius=2`, `nBits=2048`) Tanimoto similarity `>= 0.85` to any CiPA 28 drug.
     (Removing those rows from `train` by setting `fold = "excluded"` preserves `row_idx` auditability.)
   - **Mask columns**: For every label column in:
     - `herg_pchembl`, `nav15_pchembl`, `cav12_pchembl`
     - `herg_blocker_10um`, `herg_blocker_1um`, `nav15_blocker`, `cav12_blocker`
     ensure missing values are true `NaN` (no `-1` or `-999` sentinels), binary columns contain only `{0.0, 1.0, NaN}`, and add a boolean column `mask_<col>` equal to `~df[col].isna()`.

5. **Logging & Outputs**:
   - Save clean Parquet files:
     - `data/processed/cipa28.parquet`
     - `data/processed/cardiosafe_tan70.parquet`
     - `data/processed/cardiosafe_tan60.parquet`
   - Print and write a JSON summary to `data/processed/ingest_summary.json` reporting exact molecule counts before and after standardization, deduplication, exact CiPA 28 removal, and Tanimoto >= 0.85 analog removal, plus per-fold and per-channel labelled counts.
   - Make the script fast enough for 334k rows (vectorize or batch RDKit fingerprints cleanly with `tqdm` progress bars; reuse the computed `smiles`/fingerprints across `tan70` and `tan60` so RDKit standardization and Tanimoto filtering only run **once**!).

## Verification Gate (Do NOT Skip)

After running:
```bash
python src/data/ingest.py --config configs/default.yaml
pytest tests/test_leakage.py
```
Every test in `tests/test_leakage.py` must **pass** with zero failures and zero skipped data checks. Do **not** weaken or edit `tests/test_leakage.py`.
