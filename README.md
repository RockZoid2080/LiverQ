# LiverQ

Multi-disease liver screening and clinical triage built on **NHANES 2017–2020**, with external validation on **UCI HCV** and **ILPD**. Predicts **Fibrosis**, **MASLD** (fatty liver), and **Viral Hepatitis** from routine blood tests and basic patient metrics, and benchmarks classical ML and quantum-hybrid models against standard clinical formulas.

## Trained models

All ML models are trained on `nhanes_train.csv` with 5-fold cross-validation and Platt probability calibration:

1. **LightGBM (`raw`)** — Gradient-boosted trees on the 17 raw clinical features (`models/classical_lgbm/`).
2. **LightGBM (`raw + clinical ratios`)** — Same LightGBM setup with 4 added clinical ratios: `FIB-4`, `APRI`, `HSI`, and `AST/ALT` (`models/classical_lgbm/`).
3. **CatBoost (`raw`)** — Gradient-boosted trees with symmetric splits on the 17 raw features (`models/classical_catboost/`).
4. **Hybrid Quantum Neural Network (`Hybrid QNN`)** — PyTorch + PennyLane 4-qubit variational circuit (`17 -> 16 -> 4` classical encoder, 4-qubit quantum layer, 3-disease output head; 395 parameters) (`models/hybrid_qnn/`).
5. **Classical MLP Control (`Classical MLP`)** — Purely classical neural network with the exact same 395-parameter count as the Hybrid QNN, used as a controlled ablation (`models/classical_mlp_control/`).

These are compared against standard clinical formulas: **FIB-4** and **APRI** (for Fibrosis), **HSI** (for MASLD), and **Raw ALT** (for Viral Hepatitis).

## Project structure

```text
├── data/
│   ├── nhanes_2017_2020/              # Raw NHANES .xpt files
│   ├── external_uci_hcv/              # UCI HCV dataset (hcvdat0.csv)
│   ├── external_ilpd/                 # ILPD dataset (ilpd.csv)
│   └── processed/                     # Cleaned & split CSVs from preprocess.py
├── models/
│   ├── classical_lgbm/                # LightGBM models (.joblib)
│   ├── classical_catboost/            # CatBoost models (.joblib)
│   ├── hybrid_qnn/                    # Hybrid QNN checkpoints (.pt) + scalers/calibrators
│   └── classical_mlp_control/         # Classical MLP checkpoints (.pt) + scalers/calibrators
├── results/
│   ├── all_models_comparison.txt      # Full metric tables across all models & datasets
│   ├── triage_summary.md              # 4-tier clinical triage report
│   ├── BASELINE_REPORT.md             # LightGBM & clinical formula baseline report
│   └── *_metrics.csv / *.txt          # Per-disease metric CSVs & patient triage predictions
├── src/
│   ├── preprocess.py                  # Cleans raw data, harmonizes units, splits 80/20
│   ├── train_baselines.py             # Trains LightGBM models & evaluates clinical formulas
│   ├── evaluate_per_disease.py        # Tunes F1 thresholds on train OOF & evaluates test/external
│   ├── train_catboost_and_hqnn.py     # Trains CatBoost + Hybrid QNN
│   ├── train_classical_mlp_control.py # Trains the 395-param Classical MLP Control
│   └── triage_engine.py               # Runs 4-tier clinical triage + red-flag rules
├── DECISION_LOG.md                    # Notes on data cleaning, modeling, and triage choices
├── Dockerfile & docker-compose.yml    # Container setup for preprocessing
└── requirements.txt                   # Pinned Python 3.13 dependencies
```

## Datasets & features

[`src/preprocess.py`](src/preprocess.py) cleans and harmonizes 9 NHANES 2017–2020 tables (`7,211` adults) into a shared 17-feature schema and splits them 80/20:

- **NHANES Train** (`5,768` patients) — Fibrosis: 10.0%, MASLD: 33.1%, Viral Hepatitis: 2.8%
- **NHANES Test** (`1,443` patients) — Fibrosis: 10.1%, MASLD: 33.1%, Viral Hepatitis: 2.8%
- **UCI HCV (External)** (`615` patients) — Viral Hepatitis: 12.2%, Fibrosis: 8.3%
- **ILPD (External)** (`583` patients) — Any Liver Disease: 71.4%

**17 raw features:** age, sex, AST, ALT, ALP, GGT, total bilirubin, albumin, total protein, platelets, BMI, waist circumference, HbA1c, triglycerides, diabetes status, alcohol frequency, and drinks per occasion.

## Setup & usage

Requires **Python 3.13**.

```bash
pip install -r requirements.txt

# 1. Preprocess datasets
python src/preprocess.py

# 2. Train & evaluate LightGBM + clinical baselines
python src/train_baselines.py
python src/evaluate_per_disease.py

# 3. Train & evaluate CatBoost, Hybrid QNN, and Classical MLP Control
python src/train_catboost_and_hqnn.py
python src/train_classical_mlp_control.py

# 4. Run 4-tier clinical triage
python src/triage_engine.py
```

Or run preprocessing via Docker:

```bash
docker compose up --build
```

## Results

### Internal test set (`NHANES Test`, n = 1,443)

**Fibrosis**

| Model | AUROC | PR-AUC | F1 |
| --- | ---: | ---: | ---: |
| FIB-4 (clinical score) | 0.6497 | 0.2092 | 0.2491 |
| APRI (clinical score) | 0.6486 | 0.2432 | 0.2649 |
| LightGBM (`raw`) | **0.8171** | 0.4236 | 0.4371 |
| LightGBM (`raw + ratios`) | 0.8150 | **0.4311** | **0.4425** |
| CatBoost (`raw`) | 0.8163 | 0.4125 | 0.4419 |
| Hybrid QNN (`raw`) | 0.8049 | 0.3778 | 0.3807 |
| Classical MLP Control (`raw`) | 0.8039 | 0.3616 | 0.4035 |

**MASLD (Fatty Liver)**

| Model | AUROC | PR-AUC | F1 |
| --- | ---: | ---: | ---: |
| HSI (clinical score, n = 1,428) | 0.8132 | 0.6355 | 0.6534 |
| LightGBM (`raw`) | 0.8583 | 0.7321 | **0.6938** |
| LightGBM (`raw + ratios`) | 0.8588 | 0.7336 | 0.6876 |
| CatBoost (`raw`) | **0.8627** | **0.7491** | 0.6937 |
| Hybrid QNN (`raw`) | 0.8208 | 0.6780 | 0.6543 |
| Classical MLP Control (`raw`) | 0.8317 | 0.6835 | 0.6608 |

**Viral Hepatitis**

| Model | AUROC | PR-AUC | F1 |
| --- | ---: | ---: | ---: |
| Raw ALT (clinical score) | 0.7084 | 0.0900 | 0.1176 |
| LightGBM (`raw`) | 0.7980 | 0.2072 | 0.2424 |
| LightGBM (`raw + ratios`) | **0.8242** | 0.2355 | **0.2623** |
| CatBoost (`raw`) | 0.7717 | 0.2076 | 0.2581 |
| Hybrid QNN (`raw`) | 0.7941 | **0.2778** | 0.2118 |
| Classical MLP Control (`raw`) | 0.8043 | 0.2593 | 0.2075 |

### External validation (`UCI HCV` & `ILPD`, zero-shot)

External cohorts are missing several NHANES labs (`platelets`, `bmi`, `hba1c`, `triglycerides`, and `ggt` in ILPD). Models are evaluated as-is without retraining:

| Dataset (Target) | Model | AUROC | PR-AUC | F1 | Recall |
| --- | --- | ---: | ---: | ---: | ---: |
| UCI HCV — Fibrosis | LightGBM (`raw`) | 0.9231 | 0.5377 | 0.4384 | **0.9412** |
| UCI HCV — Fibrosis | CatBoost (`raw`) | 0.9061 | **0.5727** | 0.4634 | 0.7451 |
| UCI HCV — Fibrosis | Hybrid QNN (`raw`) | 0.9132 | 0.5227 | **0.5636** | 0.6078 |
| UCI HCV — Fibrosis | Classical MLP Control (`raw`) | **0.9250** | 0.4314 | 0.5620 | 0.6667 |
| UCI HCV — Viral Hepatitis | LightGBM (`raw`) | 0.7612 | 0.3999 | 0.0759 | 0.0400 |
| UCI HCV — Viral Hepatitis | CatBoost (`raw`) | 0.6305 | 0.2957 | 0.1429 | 0.0800 |
| UCI HCV — Viral Hepatitis | Hybrid QNN (`raw`) | **0.8529** | 0.5750 | **0.5630** | 0.5067 |
| UCI HCV — Viral Hepatitis | Classical MLP Control (`raw`) | 0.8497 | **0.5791** | 0.5444 | **0.6133** |
| ILPD — Any Liver Disease | LightGBM (`raw`) | **0.7093** | **0.8539** | 0.6273 | 0.4856 |
| ILPD — Any Liver Disease | CatBoost (`raw`) | 0.6109 | 0.7862 | 0.1717 | 0.0962 |
| ILPD — Any Liver Disease | Hybrid QNN (`raw`) | 0.7063 | 0.8337 | **0.8086** | **0.8582** |
| ILPD — Any Liver Disease | Classical MLP Control (`raw`) | 0.7069 | 0.8392 | 0.8057 | 0.8125 |

**Key takeaway:** Tree models (`LightGBM`, `CatBoost`) perform best on complete NHANES panels, while the neural models (`Hybrid QNN` and `Classical MLP Control`) hold their calibration much better when external clinics are missing labs.

### Clinical triage ([`src/triage_engine.py`](src/triage_engine.py))

Pairs model probabilities with clinical red-flag rules (bilirubin `> 2.0` mg/dL, cholestatic ALP+GGT elevation, unexplained young-adult transaminase spikes) to sort patients into **Normal**, **Monitor**, **See a Doctor Soon**, or **Urgent** with suggested follow-up tests:

- On **NHANES Test** (`LightGBM`): flags **91.0%** of Fibrosis, **86.6%** of MASLD, and **75.0%** of Viral Hepatitis cases above `Normal`.
- On **ILPD** (`Hybrid QNN`): catches **96.2%** of liver disease cases above `Normal` (vs. 80.0% for LightGBM).

Full numbers and decisions are in [`results/all_models_comparison.txt`](results/all_models_comparison.txt), [`results/triage_summary.md`](results/triage_summary.md), and [`DECISION_LOG.md`](DECISION_LOG.md).
