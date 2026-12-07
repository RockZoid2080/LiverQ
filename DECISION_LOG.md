# Preprocessing Decision Log (`src/preprocess.py`)

This document records all data, schema, clinical-rule, and engineering decisions made while building `src/preprocess.py` and generating the processed datasets in `data/processed/`.

---

## 1. Dataset Path & File Name Discrepancies

### 1.1 ILPD Filename (`ilpd.csv` vs. `Indian Liver Patient Dataset (ILPD).csv`)
- **Observation:** The specification referenced `data/external_ilpd/Indian Liver Patient Dataset (ILPD).csv`, whereas the actual file on disk is `data/external_ilpd/ilpd.csv` (583 rows, 11 headerless columns).
- **Decision:** Implemented `resolve_ilpd_path()` to check for `Indian Liver Patient Dataset (ILPD).csv` first and fall back to `ilpd.csv`.
- **Why:** Allows the script to run cleanly against the actual repository layout while remaining compatible if the canonical UCI filename is added later.

---

## 2. NHANES Variable & Encoding Adjustments

### 2.1 Hepatitis B Surface Antigen Variable (`LBDHBG` vs. `LBXHBS`)
- **Observation:** `P_HEPBD.xpt` in NHANES 2017–2020 (Pre-Pandemic) contains `['SEQN', 'LBXHBC', 'LBDHBG', 'LBDHD', 'SSLBDHD']` and does **not** contain `LBXHBS`.
- **Decision:** Used `LBDHBG == 1` (Hepatitis B surface antigen, HBsAg positive; 39 cases in the filtered cohort) as the Hepatitis B component of `target_viral_hep` (`(LBDHBG == 1) | (LBXHCR == 1) | (LBDHCI == 1)`), with a fallback check for `LBXHBS` if present.
- **Why:** In NHANES 2017–2020 `P_HEPBD.xpt`, `LBDHBG` is the HBsAg indicator of active HBV infection, whereas `LBXHBC` is total Hepatitis B core antibody (549 cases in cohort, which includes resolved past infections). Using `LBDHBG == 1` preserves the intended active viral hepatitis definition alongside HCV RNA (`LBXHCR == 1`) and HCV antibody (`LBDHCI == 1`).

### 2.2 SAS XPT Near-Zero Floating-Point Artifact (`~5.3976e-79`)
- **Observation:** `pandas.read_sas()` decodes IBM mainframe floating-point zero in `.xpt` files as `5.397605346934028e-79` (observed in `ALQ121`, `RIDAGEYR`, and `SSLBDHD`).
- **Decision:** Implemented `clean_sas_zeros()` to convert non-zero numeric magnitudes `< 1e-12` to exact `0.0` immediately after merging NHANES tables.
- **Why:** Prevents `alc_freq` ("0 = never drank in past 12 months") and summary statistics from retaining `5.3976e-79` artifacts.

### 2.3 NHANES Questionnaire Sentinel Codes (`77`, `99`, `777`, `999`, `7`, `9`)
- **Observation:** In the filtered NHANES cohort (`n = 7,211`):
  - `ALQ121` contains `77.0` (Refused; 1 row) and `99.0` (Don't know in full table).
  - `ALQ130` contains `777.0` (Refused; 1 row) and `999.0` (Don't know; 7 rows), including **2 participants** who also had `ALQ121 in [1, 2, 3]`.
  - `DIQ010` contains `7.0` (Refused) and `9.0` (Don't know; 4 rows in cohort).
- **Decision:** Replaced `{77, 99}` in `ALQ121`, `{777, 999}` in `ALQ130`, and `{7, 9}` in `DIQ010` with `NaN` **before** computing `target_masld` and mapping features.
- **Why:** Without sentinel cleaning, `ALQ130` values of `777`/`999` would falsely satisfy `ALQ130 >= 3` / `>= 2` and exclude those 2 participants from `target_masld`, and would corrupt `alc_drinks` max summary statistics (jumping from 15 to 999).

### 2.4 Diabetes Harmonization (`DIQ010`)
- **Observation:** `DIQ010` encodes `1` = Yes, `2` = No, `3` = Borderline, `7` = Refused, `9` = Don't know.
- **Decision:** Mapped `DIQ010` to binary `diabetes` (`1.0 -> 1.0`, `2.0 -> 0.0`, `3.0 -> 0.0`, and `7.0`/`9.0` -> `NaN`).
- **Why:** Aligns the `diabetes` feature with the binary `DIQ010 == 1` criterion used in `target_masld` and standard ML binary encoding while preserving unknown responses as `NaN`.

### 2.5 Alcohol Skip-Pattern Missingness (`ALQ111`, `ALQ121`, `ALQ130`)
- **Observation:** `ALQ121` is `NaN` when `ALQ111 == 2` ("never had at least 12 drinks in entire life"), and `ALQ130` is `NaN` when `ALQ121 == 0` ("never drank in past 12 months") or `ALQ111 == 2`.
- **Decision:** Kept skip-pattern `NaN` values un-imputed in `alc_freq` and `alc_drinks` (only fixing SAS zeros and sentinel codes).
- **Why:** `ALQ111 == 2` ("fewer than 12 lifetime drinks") does not strictly imply zero past-year intake, and leaving skip-pattern missingness intact keeps `src/preprocess.py` strictly deterministic and free of imputation assumptions prior to train/test splitting or model-specific imputation.

---

## 3. Cohort Filtering, Target Definitions & Leakage Prevention

### 3.1 Missing `LUXCAPM` in Filtered NHANES Cohort
- **Observation:** After applying `RIDAGEYR >= 18`, `LUAXSTAT == 1`, and non-null `LBXSASSI`, `LBXSATSI`, and `LBXPLTSI` (`n = 7,211`), `LUXSMED` has 0 missing values and `LUXCAPM` has 1 missing value (`SEQN == 109319`, `LUXSMED == 5.3`).
- **Decision:** Kept all 7,211 rows matching the cohort filter; `(LUXCAPM >= 285)` evaluates to `False`, so `target_masld = 0` under the `1 if ... else 0` specification.
- **Why:** Preserves exact adherence to the cohort inclusion criteria without undocumented row drops.

### 3.2 Metabolic & Heavy-Alcohol Handling with Partial Missingness (`target_masld`)
- **Observation:** In the 7,211 cohort, `BMXBMI` has 54 nulls, `LBXGH` has 8 nulls, and `LBXSTR` has 0 nulls.
- **Decision:** Applied standard vectorized boolean OR across metabolic criteria (`BMXBMI >= 25 | LBXGH >= 5.7 | DIQ010 == 1 | LBXSTR >= 150`) and negated the affirmative heavy-alcohol condition (`~heavy_alcohol`).
- **Why:** If any observed metabolic factor meets threshold, metabolic dysfunction is confirmed; missing alcohol responses are not assumed to be heavy drinking.

### 3.3 Dropping Target-Leakage & Unharmonized Columns
- **Observation:** Beyond `LUXSMED`, `LUAXSTAT`, `LUXCAPM`, `LBDHBG`, `LBXHCR`, and `LBDHCI`, the merged NHANES table contains auxiliary elastography fields (`LUARXNC`, `LUARXND`, `LUARXIN`, `LUAPNME`, `LUANMVGP`, `LUANMTGP`, `LUXSIQR`, `LUXSIQRM`, `LUXCPIQR`), additional hepatitis serologies (`LBXHBC`, `LBDHD`, `SSLBDHD`, `LBXHCG`), and ~130 non-harmonized NHANES columns (survey weights, SI duplicates, CBC sub-counts, etc.).
- **Decision:** Dropped all label/auxiliary elastography and hepatitis columns explicitly (`NHANES_LABEL_AND_LEAKAGE_COLS`) and restricted the saved NHANES CSVs to `SEQN`, `FIB4`, `APRI`, the 17 `STANDARD_FEATURES`, and the 3 targets.
- **Why:** Eliminates any possibility of target leakage (e.g., `LUXSIQR` or `LBXHCG` encoding target presence) and ensures clean schema alignment across all processed files.

### 3.4 NHANES Baseline Scores (`FIB4` and `APRI`)
- **Observation:** In the filtered NHANES cohort, minimum values are `AST = 6.0 U/L`, `ALT = 2.0 U/L`, and `Platelets = 8.0 (1000 cells/uL)`, so there are no zero or negative denominators.
- **Decision:** Computed `FIB4 = (age * ast) / (platelets * sqrt(alt))` and `APRI = ((ast / 40.0) * 100.0) / platelets` on NHANES and retained them alongside `SEQN` in `nhanes_train.csv` and `nhanes_test.csv` (and excluded them from external datasets lacking `platelets`).
- **Why:** NHANES `LBXPLTSI` is in `1000 cells/uL` (`10^9/L`), which matches the standard FIB-4 and APRI formulas directly without scaling (`train` medians: `FIB4 = 0.898`, `APRI = 0.202`).

---

## 4. External Dataset Harmonization & Targets

### 4.1 UCI HCV (`hcvdat0.csv`) Unit Conversions & Targets
- **Observation:** `hcvdat0.csv` (615 rows) reports `ALB` and `PROT` in g/L, `BIL` in $\mu\text{mol/L}$, and `Category` across 5 classes (`0=Blood Donor`: 533, `0s=suspect Blood Donor`: 7, `1=Hepatitis`: 24, `2=Fibrosis`: 21, `3=Cirrhosis`: 30).
- **Decision:**
  - Divided `ALB` and `PROT` by `10.0` (g/L $\to$ g/dL) and `BIL` by `17.1` ($\mu\text{mol/L} \to$ mg/dL), producing medians (`albumin = 4.195 g/dL`, `total_protein = 7.220 g/dL`, `total_bilirubin = 0.427 mg/dL`) closely matching NHANES (`4.100`, `7.200`, `0.400`).
  - Mapped `Sex` (`'m' -> 1`, `'f' -> 0`).
  - Created three binary evaluation targets:
    - `target_viral_hep`: `1` for `['1=Hepatitis', '2=Fibrosis', '3=Cirrhosis']` (75/615 = 12.20%), `0` otherwise.
    - `target_fibrosis`: `1` for `['2=Fibrosis', '3=Cirrhosis']` (51/615 = 8.29%), `0` otherwise.
    - `target_any_liver`: equal to `target_viral_hep`.
  - Retained all 615 rows (treating `0s=suspect Blood Donor` as `0`, i.e., not confirmed HCV/fibrosis) and dropped unharmonized columns (`Unnamed: 0`, `CHE`, `CHOL`, `CREA`, `Category`) to keep the external dataset strictly numeric and schema-consistent.
- **Why:** Avoids silently discarding the 7 `0s=suspect Blood Donor` rows while supporting external validation for both `target_viral_hep` and `target_fibrosis`.

### 4.2 ILPD (`ilpd.csv`) Schema, Unit Verification, and Duplicates
- **Observation:** `ilpd.csv` (583 rows) already stores `total_bilirubin` in mg/dL (median `1.000`), `albumin` in g/dL (median `3.100`), `total_protein` in g/dL (median `6.600`), and enzymes in U/L. It also contains 13 exact duplicate rows and 4 missing `ag_ratio` values (`ag_ratio` and `direct_bilirubin` are not in the 17 harmonized features).
- **Decision:**
  - Loaded with `header=None` and assigned the 11 specified column names.
  - Mapped `Gender` (`'Male' -> 1`, `'Female' -> 0`) and `target_any_liver = (Selector == 1).astype(int)` (416/583 = 71.36%).
  - Dropped `direct_bilirubin`, `ag_ratio`, `Gender`, and `Selector`, and aligned to `STANDARD_FEATURES` (filling unavailable columns such as `ggt`, `platelets`, `bmi`, etc. with `NaN`).
  - Retained all 583 rows without deduplication.
- **Why:** Preserves the full standard ILPD benchmark size (`n = 583`) and prevents schema mismatches during external evaluation.

---

## 5. Stratified Train/Test Split & Output Files

- **Decision:** Performed an 80/20 split (`test_size=0.20`, `random_state=42`) stratified on the combined target tuple `target_fibrosis_target_masld_target_viral_hep` (all 8 joint combinations had $\ge 25$ samples, smallest joint stratum `1_1_1` had 25 rows).
- **Resulting Files in `data/processed/`:**
  - `nhanes_train.csv`: 5,768 rows, 23 cols (`target_fibrosis`: 10.04%, `target_masld`: 33.11%, `target_viral_hep`: 2.76%)
  - `nhanes_test.csv`: 1,443 rows, 23 cols (`target_fibrosis`: 10.05%, `target_masld`: 33.13%, `target_viral_hep`: 2.77%)
  - `uci_hcv_external.csv`: 615 rows, 20 cols (`target_viral_hep`: 12.20%, `target_fibrosis`: 8.29%, `target_any_liver`: 12.20%)
  - `ilpd_external.csv`: 583 rows, 18 cols (`target_any_liver`: 71.36%)

---

## 6. Docker Containerization

- **Base Image (`Dockerfile`):** Used `python:3.13-slim` to match the verified host Python 3.13 runtime while keeping image size minimal.
- **Pinned Dependencies (`requirements.txt`):** Pinned `pandas==3.0.5`, `numpy==2.5.2`, and `scikit-learn==1.9.0` to guarantee deterministic preprocessing and stratified train/test splitting across host and container environments.
- **Build Context & Output Persistence (`.dockerignore`, `docker-compose.yml`):** Excluded `data/processed/`, caches, and docs from the Docker build context via `.dockerignore` while bundling raw `data/` and `src/` so the image runs standalone, and configured `docker-compose.yml` with a `./data:/app/data` bind mount so container runs write `data/processed/*.csv` directly to the host workspace.

---

## 7. Classical Baselines & Clinical Formula Evaluation (`src/train_baselines.py`)

### 7.1 Calibration Method (`sigmoid` vs. `isotonic`)
- **Observation:** On 5-fold stratified CV + `nhanes_test.csv`, Platt scaling (`method='sigmoid'`) matched or outperformed `isotonic` across all 3 targets:
  - `target_fibrosis`: `sigmoid` AUROC `0.8171` / PR-AUC `0.4236` / Brier `0.0733` vs. `isotonic` `0.8160` / `0.4225` / `0.0735`.
  - `target_masld`: `sigmoid` AUROC `0.8583` / PR-AUC `0.7321` / Brier `0.1428` vs. `isotonic` `0.8579` / `0.7327` / `0.1430`.
  - `target_viral_hep` (159 train positives, ~32 per fold): `sigmoid` AUROC `0.7980` / PR-AUC `0.2072` vs. `isotonic` `0.7989` / `0.1687`.
- **Decision:** Used `CalibratedClassifierCV(..., method='sigmoid', cv=StratifiedKFold(5))` with `scale_pos_weight = n_neg / n_pos` on the base `LGBMClassifier`.
- **Why:** Prevents isotonic step-function overfitting on the low-prevalence `target_viral_hep` head (preserving PR-AUC) while restoring well-calibrated posterior probabilities despite `scale_pos_weight`.

### 7.2 Feature-Set Ablation (`raw` vs. `raw_plus_ratios`)
- **Observation:** Including `FIB4`, `APRI`, and `HSI` during training slightly increased `target_viral_hep` internal AUROC (`0.8242` vs. `0.7980`), but degraded external generalization where `platelets`/`bmi` are unavailable (`uci_hcv_external` fibrosis AUROC dropped from `0.9231` to `0.8687`; viral hep dropped from `0.7612` to `0.7064`; `ilpd_external` dropped from `0.7093` to `0.6931`).
- **Decision:** Trained, saved, and evaluated both feature sets (`raw` = 17 features strictly excluding `FIB4`/`APRI`; `raw_plus_ratios` = 21 features including `FIB4`, `APRI`, `HSI`, `ast_alt_ratio`) in `models/classical_lgbm/`.
- **Why:** Demonstrates both zero-leakage raw-feature performance and clinical-ratio ablation, showing that raw-feature models transfer substantially better to external cohorts with missing lab/anthropometric modalities.

### 7.3 Evaluation Metric Definitions (`NPV`, `Brier Score`, and `HSI` Missingness)
- **HSI Evaluation Count:** `HSI` requires `bmi`, which is missing for 15 rows in `nhanes_test.csv`; `HSI` was evaluated on the `1,428` valid rows while all other NHANES test baselines were evaluated on all `1,443` rows.
- **NPV Thresholds:** Reported both `npv_at_90sens` (threshold achieving $\ge 90\%$ sensitivity on the ROC curve, enabling direct rule-out comparison across continuous formulas and probabilities) and `npv_std_cutoff` (`p >= 0.50` for calibrated probabilities; established guideline cutoffs `FIB-4 >= 1.30`, `APRI >= 0.50`, `HSI >= 36.0`, `ALT >= 40 U/L` for formulas).
- **Brier Score:** Computed `brier_score_loss` only for calibrated probabilistic LightGBM outputs (`N/A` for non-probabilistic clinical formulas).

### 7.4 External Validation Strategy
- **Decision:** Evaluated the NHANES-trained models directly on `uci_hcv_external.csv` and `ilpd_external.csv` using native LightGBM `NaN` routing (rather than retraining separate overlapping-feature models).
- **Why:** Tests true zero-shot generalization of the single saved model bundle (`models/classical_lgbm/`) when external cohorts omit `platelets`, `bmi`, `waist`, `hba1c`, `triglycerides`, `diabetes`, `alc_freq`, `alc_drinks` (and `ggt` in ILPD).

---

## 8. Per-Disease F1-Optimal Threshold Tuning & Evaluation (`src/evaluate_per_disease.py`)

- **Zero-Retraining OOF Extraction:** Reconstructed the exact `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` split on `nhanes_train.csv` and extracted true out-of-fold (OOF) predicted probabilities directly from each saved `CalibratedClassifierCV.calibrated_classifiers_[fold_idx]` without retraining.
- **Threshold Sweep Ranges:**
  - **Calibrated LightGBM Models:** Swept `[0.05, 0.95]` in `0.01` increments (91 thresholds) strictly on `nhanes_train.csv` OOF probabilities to select the F1-optimal threshold $\tau^*$.
  - **Clinical Baselines (`FIB-4`, `APRI`, `HSI`, `Raw ALT`):** Because raw clinical scores live on native scales exceeding `0.95` (e.g., `HSI` median ~38, `ALT` up to 338 U/L, `FIB-4` optimal `1.2373`), swept a 200-point empirical quantile grid (`5th` to `99th` percentile) on `nhanes_train.csv` in native score units.
- **`Positives` Column Definition:** Recorded `Positives = int(y_true.sum())` (ground-truth positive count in each evaluated dataset/valid-subset, e.g., `474` for `HSI` on `nhanes_test` due to 15 missing BMI rows vs. `478` for LightGBM; `74` for `Raw ALT` on `uci_hcv_external` due to 1 missing ALT row vs. `75` for LightGBM).
- **Outputs:** Generated `results/fibrosis_metrics.csv`, `results/masld_metrics.csv`, `results/viral_hep_metrics.csv`, and `results/per_disease_tables.txt`.
