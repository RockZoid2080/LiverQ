# LiverQ Baseline Benchmark Report

## Setup
- **Training Set:** `data/processed/nhanes_train.csv`
- **Internal Test Set:** `data/processed/nhanes_test.csv`
- **External Validation:** `data/processed/uci_hcv_external.csv`, `data/processed/ilpd_external.csv`
- **Model:** `LGBMClassifier` with `scale_pos_weight = n_neg / n_pos` wrapped in `CalibratedClassifierCV(method='sigmoid', cv=5)`.
- **Ablations:**
  - `raw` (17 features): harmonized raw labs + demographics/risk factors (`FIB4` and `APRI` strictly excluded).
  - `raw_plus_ratios` (21 features): 17 raw features + `FIB4`, `APRI`, `HSI`, `ast_alt_ratio`.
- **Notes:** Raw clinical formula scores (`FIB-4`, `APRI`, `HSI`, `Raw ALT`) are non-probabilistic, so `brier_score` is `N/A`. `npv_std_cutoff` uses `p >= 0.50` for calibrated LightGBM probabilities and guideline rule-out thresholds (`FIB-4 >= 1.30`, `APRI >= 0.50`, `HSI >= 36.0`, `ALT >= 40 U/L`) for formulas.

## Internal Evaluation (`nhanes_test.csv`)

| dataset | target | model | feature_set | n_eval | auroc | pr_auc | sens_at_90spec | spec_at_90sens | npv_at_90sens | npv_std_cutoff | brier_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nhanes_test | target_fibrosis | FIB-4 | clinical_formula | 1443 | 0.6497 | 0.2092 | 0.2345 | 0.1888 | 0.9459 | 0.9234 | N/A |
| nhanes_test | target_fibrosis | APRI | clinical_formula | 1443 | 0.6486 | 0.2432 | 0.2897 | 0.2003 | 0.9489 | 0.9123 | N/A |
| nhanes_test | target_masld | HSI | clinical_formula | 1428 | 0.8132 | 0.6355 | 0.4219 | 0.5524 | 0.9181 | 0.9181 | N/A |
| nhanes_test | target_viral_hep | Raw ALT | clinical_formula | 1443 | 0.7084 | 0.0900 | 0.3250 | 0.4048 | 0.9930 | 0.9791 | N/A |
| nhanes_test | target_fibrosis | LightGBM (raw) | raw | 1443 | 0.8171 | 0.4236 | 0.5586 | 0.5162 | 0.9795 | 0.9133 | 0.0733 |
| nhanes_test | target_masld | LightGBM (raw) | raw | 1443 | 0.8583 | 0.7321 | 0.5628 | 0.6218 | 0.9274 | 0.8307 | 0.1428 |
| nhanes_test | target_viral_hep | LightGBM (raw) | raw | 1443 | 0.7980 | 0.2072 | 0.4500 | 0.5096 | 0.9944 | 0.9723 | 0.0251 |
| nhanes_test | target_fibrosis | LightGBM (raw_plus_ratios) | raw_plus_ratios | 1443 | 0.8150 | 0.4311 | 0.5310 | 0.4461 | 0.9764 | 0.9154 | 0.0730 |
| nhanes_test | target_masld | LightGBM (raw_plus_ratios) | raw_plus_ratios | 1443 | 0.8588 | 0.7336 | 0.5732 | 0.6083 | 0.9259 | 0.8320 | 0.1425 |
| nhanes_test | target_viral_hep | LightGBM (raw_plus_ratios) | raw_plus_ratios | 1443 | 0.8242 | 0.2355 | 0.4500 | 0.5624 | 0.9950 | 0.9723 | 0.0247 |

## External Validation (`uci_hcv_external.csv` & `ilpd_external.csv`)

| dataset | target | model | feature_set | n_eval | auroc | pr_auc | sens_at_90spec | spec_at_90sens | npv_at_90sens | npv_std_cutoff | brier_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| uci_hcv_external | target_fibrosis | LightGBM (raw) | raw | 615 | 0.9231 | 0.5377 | 0.7255 | 0.8369 | 0.9895 | 0.9317 | 0.0685 |
| uci_hcv_external | target_viral_hep | LightGBM (raw) | raw | 615 | 0.7612 | 0.3999 | 0.4400 | 0.3111 | 0.9600 | 0.8780 | 0.1116 |
| ilpd_external | target_any_liver | LightGBM max-head (raw) | raw | 583 | 0.7093 | 0.8539 | 0.3822 | 0.2635 | 0.5238 | 0.2864 | 0.4453 |
| uci_hcv_external | target_fibrosis | LightGBM (raw_plus_ratios) | raw_plus_ratios | 615 | 0.8687 | 0.4568 | 0.5098 | 0.7500 | 0.9883 | 0.9171 | 0.0673 |
| uci_hcv_external | target_viral_hep | LightGBM (raw_plus_ratios) | raw_plus_ratios | 615 | 0.7064 | 0.3197 | 0.4267 | 0.1852 | 0.9346 | 0.8780 | 0.1186 |
| ilpd_external | target_any_liver | LightGBM max-head (raw_plus_ratios) | raw_plus_ratios | 583 | 0.6931 | 0.8298 | 0.3005 | 0.3234 | 0.5684 | 0.2864 | 0.5870 |
