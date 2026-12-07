# LiverQ

Multi-target liver disease screening and baseline benchmarking on **NHANES 2017–2020**, with zero-shot external validation on **UCI HCV** and **ILPD**. Compares Platt-calibrated LightGBM models against standard clinical scores (**FIB-4**, **APRI**, **HSI**, and **ALT**) across **Fibrosis**, **MASLD**, and **Viral Hepatitis**.

## Repo layout

```text
├── data/
│   ├── nhanes_2017_2020/       # Raw NHANES .xpt files
│   ├── external_uci_hcv/       # hcvdat0.csv
│   ├── external_ilpd/          # ilpd.csv
│   └── processed/              # Output CSVs from src/preprocess.py
├── models/classical_lgbm/      # Saved calibrated LightGBM models (.joblib) + feature_lists.json
├── results/                    # Benchmark reports, per-disease threshold tables, and CSVs
├── src/
│   ├── preprocess.py           # Cohort filtering, unit harmonization, leakage removal, 80/20 split
│   ├── train_baselines.py      # 5-fold CV Platt-calibrated LightGBM + clinical formula baselines
│   └── evaluate_per_disease.py # OOF F1-optimal threshold tuning & frozen-threshold evaluation
├── DECISION_LOG.md             # Data cleaning, unit conversion, and modeling decisions
├── Dockerfile                  # python:3.13-slim image for preprocessing
├── docker-compose.yml          # Mounts ./data:/app/data
└── requirements.txt            # Pinned dependencies (Python 3.13)
```

## Data & features

[`src/preprocess.py`](src/preprocess.py) merges 9 NHANES 2017–2020 tables (`n = 7,211` adults with valid elastography and liver panel labs), cleans SAS near-zero artifacts and questionnaire sentinel codes, drops leakage columns, and creates a stratified 80/20 split:

- `data/processed/nhanes_train.csv` — 5,768 rows (Fibrosis 10.04%, MASLD 33.11%, Viral Hep 2.76%)
- `data/processed/nhanes_test.csv` — 1,443 rows (Fibrosis 10.05%, MASLD 33.13%, Viral Hep 2.77%)
- `data/processed/uci_hcv_external.csv` — 615 rows (Viral Hep 12.20%, Fibrosis 8.29%)
- `data/processed/ilpd_external.csv` — 583 rows (Any Liver 71.36%)

Two feature sets are evaluated in [`src/train_baselines.py`](src/train_baselines.py):
- **`raw` (17 features):** `age`, `is_male`, `ast`, `alt`, `alp`, `ggt`, `total_bilirubin`, `albumin`, `total_protein`, `platelets`, `bmi`, `waist`, `hba1c`, `triglycerides`, `diabetes`, `alc_freq`, `alc_drinks`
- **`raw_plus_ratios` (21 features):** `raw` + `FIB4`, `APRI`, `HSI`, `ast_alt_ratio`

See [`DECISION_LOG.md`](DECISION_LOG.md) for exact inclusion criteria, unit conversions, and target definitions.

## Setup & usage

Requires Python 3.13.

```bash
pip install -r requirements.txt

python src/preprocess.py
python src/train_baselines.py
python src/evaluate_per_disease.py
```

To run preprocessing in Docker instead (writes outputs directly to `./data/processed/`):

```bash
docker compose up --build
```

## Results

Models use `LGBMClassifier` (`scale_pos_weight = n_neg / n_pos`) wrapped in `CalibratedClassifierCV(method='sigmoid', cv=5)`. External cohorts are evaluated zero-shot using LightGBM's native `NaN` routing when labs/anthropometrics (`platelets`, `bmi`, `waist`, `hba1c`, `triglycerides`, etc.) are missing.

### Internal (`nhanes_test.csv`, n = 1,443)

| Target | Clinical baseline (AUROC / PR-AUC) | LightGBM `raw` | LightGBM `raw_plus_ratios` |
| --- | --- | --- | --- |
| `target_fibrosis` | FIB-4: 0.6497 / 0.2092 · APRI: 0.6486 / 0.2432 | **0.8171** / 0.4236 | 0.8150 / **0.4311** |
| `target_masld` | HSI (`n=1,428`): 0.8132 / 0.6355 | 0.8583 / 0.7321 | **0.8588** / **0.7336** |
| `target_viral_hep` | Raw ALT: 0.7084 / 0.0900 | 0.7980 / 0.2072 | **0.8242** / **0.2355** |

### Zero-shot external validation

| Dataset | Target | LightGBM `raw` (AUROC / PR-AUC) | LightGBM `raw_plus_ratios` |
| --- | --- | --- | --- |
| `uci_hcv_external` (n = 615) | `target_fibrosis` | **0.9231** / **0.5377** | 0.8687 / 0.4568 |
| `uci_hcv_external` (n = 615) | `target_viral_hep` | **0.7612** / **0.3999** | 0.7064 / 0.3197 |
| `ilpd_external` (n = 583) | `target_any_liver` (max-head) | **0.7093** / **0.8539** | 0.6931 / 0.8298 |

`raw` generalizes noticeably better than `raw_plus_ratios` on external cohorts where `platelets` and `bmi` are absent. Full metrics (sensitivity/specificity at 90%, NPV, Brier scores) and F1-tuned threshold tables are in [`results/BASELINE_REPORT.md`](results/BASELINE_REPORT.md) and [`results/per_disease_tables.txt`](results/per_disease_tables.txt).
