# LiverQ

Multi-target liver disease screening, benchmarking, and clinical triage on **NHANES 2017–2020**, with zero-shot external validation on **UCI HCV** and **ILPD**. Evaluates Platt-calibrated **LightGBM**, **CatBoost**, a **Hybrid Quantum-Classical Neural Network (PennyLane + PyTorch)**, and a parameter-matched **Classical MLP Control** (395 params) against standard clinical scores (**FIB-4**, **APRI**, **HSI**, and **Raw ALT**) across **Fibrosis**, **MASLD**, and **Viral Hepatitis**.

## Repo layout

```text
├── data/
│   ├── nhanes_2017_2020/              # Raw NHANES .xpt files
│   ├── external_uci_hcv/              # hcvdat0.csv
│   ├── external_ilpd/                 # ilpd.csv
│   └── processed/                     # Harmonized CSVs from src/preprocess.py
├── models/
│   ├── classical_lgbm/                # Platt-calibrated LightGBM (.joblib) + feature_lists.json
│   ├── classical_catboost/            # Platt-calibrated CatBoost (.joblib) + feature_lists.json
│   ├── hybrid_qnn/                    # 5-fold PennyLane/PyTorch checkpoints (.pt), scalers, Platt calibrators
│   └── classical_mlp_control/         # 395-param classical MLP parity checkpoints (.pt), scalers, Platt calibrators
├── results/
│   ├── all_models_comparison.txt      # Full internal & external comparison across all models
│   ├── BASELINE_REPORT.md             # LightGBM & clinical formula benchmark report
│   ├── triage_summary.md              # 4-tier clinical triage & red-flag evaluation report
│   ├── triage_predictions_*.csv       # Patient-level triage outputs (nhanes_test, ilpd_external)
│   └── *_metrics.csv / *.txt          # Per-disease F1-tuned threshold metrics and tables
├── src/
│   ├── preprocess.py                  # Cohort filtering, unit harmonization, leakage removal, 80/20 split
│   ├── train_baselines.py             # 5-fold CV Platt-calibrated LightGBM + clinical formula baselines
│   ├── evaluate_per_disease.py        # OOF F1-optimal threshold tuning & frozen-threshold evaluation
│   ├── train_catboost_and_hqnn.py     # Calibrated CatBoost + 4-qubit Hybrid QNN training & evaluation
│   ├── train_classical_mlp_control.py # 395-parameter Classical MLP ablation control
│   └── triage_engine.py               # 4-tier clinical triage + deterministic red-flag rules
├── DECISION_LOG.md                    # Data cleaning, modeling, ablation, and triage decisions
├── Dockerfile                         # python:3.13-slim image for preprocessing
├── docker-compose.yml                 # Mounts ./data:/app/data
└── requirements.txt                   # Pinned dependencies (Python 3.13)
```

## Data & features

[`src/preprocess.py`](src/preprocess.py) merges 9 NHANES 2017–2020 tables (`n = 7,211` adults with valid elastography and liver panel labs), cleans SAS near-zero artifacts and questionnaire sentinel codes, drops leakage columns, and creates a stratified 80/20 split:

- `data/processed/nhanes_train.csv` — 5,768 rows (Fibrosis 10.04%, MASLD 33.11%, Viral Hep 2.76%)
- `data/processed/nhanes_test.csv` — 1,443 rows (Fibrosis 10.05%, MASLD 33.13%, Viral Hep 2.77%)
- `data/processed/uci_hcv_external.csv` — 615 rows (Viral Hep 12.20%, Fibrosis 8.29%)
- `data/processed/ilpd_external.csv` — 583 rows (Any Liver 71.36%)

Feature sets:
- **`raw` (17 features):** `age`, `is_male`, `ast`, `alt`, `alp`, `ggt`, `total_bilirubin`, `albumin`, `total_protein`, `platelets`, `bmi`, `waist`, `hba1c`, `triglycerides`, `diabetes`, `alc_freq`, `alc_drinks`
- **`raw_plus_ratios` (21 features, LightGBM ablation):** `raw` + `FIB4`, `APRI`, `HSI`, `ast_alt_ratio`

See [`DECISION_LOG.md`](DECISION_LOG.md) for inclusion criteria, unit conversions, model architectures, and calibration details.

## Models

All ML models are trained on `nhanes_train.csv` using the same 5-fold stratified split (`random_state=42`) with Platt (`sigmoid`) probability calibration and frozen out-of-fold F1-optimal thresholds:

- **LightGBM (`models/classical_lgbm/`):** `raw` (17 features) and `raw_plus_ratios` (21 features), native `NaN` routing.
- **CatBoost (`models/classical_catboost/`):** `raw` (17 features), `nan_mode='Min'`.
- **Hybrid QNN (`models/hybrid_qnn/`):** `SimpleImputer(median) -> StandardScaler -> MLP(17->16->4) -> 4-qubit PennyLane circuit (AngleEmbedding + 2 StronglyEntanglingLayers) -> Linear(4, 3)` joint multi-task head (395 trainable parameters).
- **Classical MLP Control (`models/classical_mlp_control/`):** Replaces the 24-param quantum layer with `Linear(4, 4, bias=False) + LayerNorm(4) + Tanh` for exact 395-parameter parity.

## Setup & usage

Requires Python 3.13 (`pandas`, `numpy`, `scikit-learn`, `lightgbm`, `catboost`, `pennylane`, `torch`, `joblib`).

```bash
pip install -r requirements.txt

python src/preprocess.py
python src/train_baselines.py
python src/evaluate_per_disease.py
python src/train_catboost_and_hqnn.py
python src/train_classical_mlp_control.py
python src/triage_engine.py
```

To run preprocessing in Docker instead (writes outputs directly to `./data/processed/`):

```bash
docker compose up --build
```

## Results

### Internal (`nhanes_test.csv`, n = 1,443)

| Target | Model | Threshold | F1 | AUROC | PR-AUC |
| --- | --- | ---: | ---: | ---: | ---: |
| `target_fibrosis` | FIB-4 / APRI | 1.2373 / 0.3780 | 0.2491 / 0.2649 | 0.6497 / 0.6486 | 0.2092 / 0.2432 |
| `target_fibrosis` | LightGBM (`raw` / `raw_plus_ratios`) | 0.23 / 0.21 | 0.4371 / **0.4425** | **0.8171** / 0.8150 | 0.4236 / **0.4311** |
| `target_fibrosis` | CatBoost (`raw`) | 0.20 | 0.4419 | 0.8163 | 0.4125 |
| `target_fibrosis` | Hybrid QNN / MLP Control (`raw`) | 0.22 / 0.17 | 0.3807 / 0.4035 | 0.8049 / 0.8039 | 0.3778 / 0.3616 |
| `target_masld` | HSI (`n = 1,428`) | 38.2433 | 0.6534 | 0.8132 | 0.6355 |
| `target_masld` | LightGBM (`raw` / `raw_plus_ratios`) | 0.37 / 0.33 | **0.6938** / 0.6876 | 0.8583 / 0.8588 | 0.7321 / 0.7336 |
| `target_masld` | CatBoost (`raw`) | 0.33 | 0.6937 | **0.8627** | **0.7491** |
| `target_masld` | Hybrid QNN / MLP Control (`raw`) | 0.28 / 0.28 | 0.6543 / 0.6608 | 0.8208 / 0.8317 | 0.6780 / 0.6835 |
| `target_viral_hep` | Raw ALT | 56.1245 | 0.1176 | 0.7084 | 0.0900 |
| `target_viral_hep` | LightGBM (`raw` / `raw_plus_ratios`) | 0.12 / 0.14 | 0.2424 / **0.2623** | 0.7980 / **0.8242** | 0.2072 / 0.2355 |
| `target_viral_hep` | CatBoost (`raw`) | 0.13 | 0.2581 | 0.7717 | 0.2076 |
| `target_viral_hep` | Hybrid QNN / MLP Control (`raw`) | 0.09 / 0.10 | 0.2118 / 0.2075 | 0.7941 / 0.8043 | **0.2778** / 0.2593 |

### Zero-shot external validation (`uci_hcv_external.csv` & `ilpd_external.csv`)

| Dataset | Target | Model (`raw`) | F1 | Recall | AUROC | PR-AUC |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `uci_hcv_external` (n = 615) | `target_fibrosis` | LightGBM / CatBoost | 0.4384 / 0.4634 | **0.9412** / 0.7451 | 0.9231 / 0.9061 | 0.5377 / **0.5727** |
| `uci_hcv_external` (n = 615) | `target_fibrosis` | Hybrid QNN / MLP Control | **0.5636** / 0.5620 | 0.6078 / 0.6667 | 0.9132 / **0.9250** | 0.5227 / 0.4314 |
| `uci_hcv_external` (n = 615) | `target_viral_hep` | LightGBM / CatBoost | 0.0759 / 0.1429 | 0.0400 / 0.0800 | 0.7612 / 0.6305 | 0.3999 / 0.2957 |
| `uci_hcv_external` (n = 615) | `target_viral_hep` | Hybrid QNN / MLP Control | **0.5630** / 0.5444 | 0.5067 / **0.6133** | **0.8529** / 0.8497 | 0.5750 / **0.5791** |
| `ilpd_external` (n = 583) | `target_any_liver` | LightGBM / CatBoost | 0.6273 / 0.1717 | 0.4856 / 0.0962 | **0.7093** / 0.6109 | **0.8539** / 0.7862 |
| `ilpd_external` (n = 583) | `target_any_liver` | Hybrid QNN / MLP Control | **0.8086** / 0.8057 | **0.8582** / 0.8125 | 0.7063 / 0.7069 | 0.8337 / 0.8392 |

While GBDTs (`LightGBM`, `CatBoost`) lead on complete NHANES panels, median imputation + standardized neural representations (`Hybrid QNN` and `Classical MLP Control`) preserve threshold calibration under missing-modality domain shift (`platelets`, `bmi`, `ggt`, metabolic labs).

### Clinical triage ([`src/triage_engine.py`](src/triage_engine.py))

Combines calibrated disease probabilities with deterministic red-flag overrides (acute bilirubin `> 2.0` mg/dL, cholestatic ALP+GGT pattern, and unexplained young-adult transaminase elevation) into 4 tiers (`Normal`, `Monitor`, `See a Doctor Soon`, `Urgent`) with confirmatory workup recommendations:
- **`nhanes_test.csv` (`classical_lgbm`):** flags **91.0%** of fibrosis, **86.6%** of MASLD, and **75.0%** of viral hepatitis cases above `Normal`.
- **`ilpd_external.csv` (`hybrid_qnn`):** captures **96.2%** of true liver disease cases above `Normal` (vs. 80.0% for LightGBM).

Full tables and metrics are in [`results/all_models_comparison.txt`](results/all_models_comparison.txt), [`results/triage_summary.md`](results/triage_summary.md), and [`results/BASELINE_REPORT.md`](results/BASELINE_REPORT.md).
