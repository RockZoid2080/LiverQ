# LiverQ Clinical Triage Summary Report

## Architecture & Rules
- **Model Backends Evaluated:**
  - `classical_lgbm` (`models/classical_lgbm/`): primary engine for complete panels (`nhanes_test.csv`; highest internal discrimination).
  - `hybrid_qnn` (`models/hybrid_qnn/`): primary engine for missing-modality external clinics (`ilpd_external.csv`; highest external recall/F1 under missing `ggt`/`platelets`/`bmi`).
- **Deterministic Red-Flag Overrides:**
  1. **Acute Bilirubin Elevation:** `total_bilirubin > 2.0` mg/dL → escalates to **Urgent** (`Fractionated Bilirubin, RUQ Ultrasound & PT/INR`).
  2. **Cholestatic / PBC Pattern:** `alp > 120` and `ggt > 60` (high-risk demographic: female age 40–70) → escalates to at least **See a Doctor Soon** (`AMA/ANA Autoimmune Panel & RUQ Ultrasound`). *(Note: `ggt` is `NaN` in `ilpd_external.csv`, so cholestatic GGT+ALP rule does not fire there.)*
  3. **Young-Adult Unexplained Liver Injury:** `age < 40` with `ast > 40` or `alt > 40` and `p_viral_hep < tau_viral` → escalates to **See a Doctor Soon** (**Urgent** if `ast > 120` or `alt > 120`) (`Ceruloplasmin/Copper & AMA/ANA Autoimmune Panel`).
- **4-Tier Escalation Logic:**
  - **Urgent:** Acute bilirubin $>2.0$, severe young-adult injury ($>120$ U/L), high-confidence fibrosis/viral risk ($p \ge \max(0.45, 2\tau)$ for fibrosis or $p \ge 2\tau$ for viral), or $\ge 2$ positive disease heads.
  - **See a Doctor Soon:** Non-urgent red flag, or positive fibrosis (`p_fibrosis >= tau_fib`) or positive viral hepatitis (`p_viral_hep >= tau_viral`).
  - **Monitor:** Isolated positive MASLD (`p_masld >= tau_masld`) or borderline risk (`0.70 * tau <= p < tau`).
  - **Normal:** No red flags and all heads `< 0.70 * tau`.

## Dataset: `nhanes_test.csv`

### nhanes_test.csv — `classical_lgbm` ($n = 1443$)

**4-Tier Triage Distribution & True-Case Capture:**

| Tier | Count | Pct | target_fibrosis (pos / capture%) | target_masld (pos / capture%) | target_viral_hep (pos / capture%) |
| --- | --- | --- | --- | --- | --- |
| Urgent | 190 | 13.17% | 73 (50.3%) | 130 (27.2%) | 16 (40.0%) |
| See a Doctor Soon | 59 | 4.09% | 5 (3.4%) | 23 (4.8%) | 3 (7.5%) |
| Monitor | 564 | 39.09% | 54 (37.2%) | 261 (54.6%) | 11 (27.5%) |
| Normal | 630 | 43.66% | 13 (9.0%) | 64 (13.4%) | 10 (25.0%) |

**Deterministic Red-Flag Triggers:**

- Acute Bilirubin > 2.0 mg/dL: **4** (0.28%)
- Cholestatic Pattern (ALP > 120 & GGT > 60): **25** (1.73%)
- Cholestatic/PBC High-Risk (Female Age 40-70): **8** (0.55%)
- Young-Adult Unexplained Injury (Age < 40, AST/ALT > 40, Low Viral Risk): **65** (4.50%)

**Top Recommended Confirmatory Workups:**

- `Routine Preventive Follow-Up`: **630** (43.66%)
- `Fasting Lipid/HbA1c Panel & Hepatic Ultrasound`: **460** (31.88%)
- `FibroScan Elastography; Fasting Lipid/HbA1c Panel & Hepatic Ultrasound`: **194** (13.44%)
- `Ceruloplasmin/Copper & AMA/ANA Autoimmune Panel; Fasting Lipid/HbA1c Panel & Hepatic Ultrasound`: **26** (1.80%)
- `HBsAg & Anti-HCV Serology`: **20** (1.39%)
- `FibroScan Elastography`: **20** (1.39%)

### nhanes_test.csv — `hybrid_qnn` ($n = 1443$)

**4-Tier Triage Distribution & True-Case Capture:**

| Tier | Count | Pct | target_fibrosis (pos / capture%) | target_masld (pos / capture%) | target_viral_hep (pos / capture%) |
| --- | --- | --- | --- | --- | --- |
| Urgent | 244 | 16.91% | 71 (49.0%) | 163 (34.1%) | 16 (40.0%) |
| See a Doctor Soon | 54 | 3.74% | 5 (3.4%) | 19 (4.0%) | 3 (7.5%) |
| Monitor | 567 | 39.29% | 57 (39.3%) | 229 (47.9%) | 14 (35.0%) |
| Normal | 578 | 40.06% | 12 (8.3%) | 67 (14.0%) | 7 (17.5%) |

**Deterministic Red-Flag Triggers:**

- Acute Bilirubin > 2.0 mg/dL: **4** (0.28%)
- Cholestatic Pattern (ALP > 120 & GGT > 60): **25** (1.73%)
- Cholestatic/PBC High-Risk (Female Age 40-70): **8** (0.55%)
- Young-Adult Unexplained Injury (Age < 40, AST/ALT > 40, Low Viral Risk): **65** (4.50%)

**Top Recommended Confirmatory Workups:**

- `Routine Preventive Follow-Up`: **578** (40.06%)
- `Fasting Lipid/HbA1c Panel & Hepatic Ultrasound`: **452** (31.32%)
- `FibroScan Elastography; Fasting Lipid/HbA1c Panel & Hepatic Ultrasound`: **248** (17.19%)
- `HBsAg & Anti-HCV Serology; Fasting Lipid/HbA1c Panel & Hepatic Ultrasound`: **36** (2.49%)
- `FibroScan Elastography; HBsAg & Anti-HCV Serology; Fasting Lipid/HbA1c Panel & Hepatic Ultrasound`: **27** (1.87%)
- `Ceruloplasmin/Copper & AMA/ANA Autoimmune Panel; FibroScan Elastography; Fasting Lipid/HbA1c Panel & Hepatic Ultrasound`: **24** (1.66%)

## Dataset: `ilpd_external.csv`

### ilpd_external.csv — `classical_lgbm` ($n = 583$)

**4-Tier Triage Distribution & True-Case Capture:**

| Tier | Count | Pct | target_any_liver (pos / capture%) |
| --- | --- | --- | --- |
| Urgent | 196 | 33.62% | 179 (43.0%) |
| See a Doctor Soon | 120 | 20.58% | 92 (22.1%) |
| Monitor | 110 | 18.87% | 62 (14.9%) |
| Normal | 157 | 26.93% | 83 (20.0%) |

**Deterministic Red-Flag Triggers:**

- Acute Bilirubin > 2.0 mg/dL: **172** (29.50%)
- Cholestatic Pattern (ALP > 120 & GGT > 60): **0** (0.00%)
- Cholestatic/PBC High-Risk (Female Age 40-70): **0** (0.00%)
- Young-Adult Unexplained Injury (Age < 40, AST/ALT > 40, Low Viral Risk): **129** (22.13%)

**Top Recommended Confirmatory Workups:**

- `FibroScan Elastography`: **166** (28.47%)
- `Routine Preventive Follow-Up`: **157** (26.93%)
- `Fractionated Bilirubin, RUQ Ultrasound & PT/INR; FibroScan Elastography`: **92** (15.78%)
- `Ceruloplasmin/Copper & AMA/ANA Autoimmune Panel`: **47** (8.06%)
- `Ceruloplasmin/Copper & AMA/ANA Autoimmune Panel; FibroScan Elastography`: **39** (6.69%)
- `Fractionated Bilirubin, RUQ Ultrasound & PT/INR; Ceruloplasmin/Copper & AMA/ANA Autoimmune Panel; FibroScan Elastography`: **36** (6.17%)

### ilpd_external.csv — `hybrid_qnn` ($n = 583$)

**4-Tier Triage Distribution & True-Case Capture:**

| Tier | Count | Pct | target_any_liver (pos / capture%) |
| --- | --- | --- | --- |
| Urgent | 314 | 53.86% | 270 (64.9%) |
| See a Doctor Soon | 39 | 6.69% | 25 (6.0%) |
| Monitor | 189 | 32.42% | 105 (25.2%) |
| Normal | 41 | 7.03% | 16 (3.8%) |

**Deterministic Red-Flag Triggers:**

- Acute Bilirubin > 2.0 mg/dL: **172** (29.50%)
- Cholestatic Pattern (ALP > 120 & GGT > 60): **0** (0.00%)
- Cholestatic/PBC High-Risk (Female Age 40-70): **0** (0.00%)
- Young-Adult Unexplained Injury (Age < 40, AST/ALT > 40, Low Viral Risk): **78** (13.38%)

**Top Recommended Confirmatory Workups:**

- `Fasting Lipid/HbA1c Panel & Hepatic Ultrasound`: **142** (24.36%)
- `FibroScan Elastography; HBsAg & Anti-HCV Serology; Fasting Lipid/HbA1c Panel & Hepatic Ultrasound`: **95** (16.30%)
- `Fractionated Bilirubin, RUQ Ultrasound & PT/INR; FibroScan Elastography; Fasting Lipid/HbA1c Panel & Hepatic Ultrasound`: **75** (12.86%)
- `Fractionated Bilirubin, RUQ Ultrasound & PT/INR; FibroScan Elastography; HBsAg & Anti-HCV Serology; Fasting Lipid/HbA1c Panel & Hepatic Ultrasound`: **50** (8.58%)
- `HBsAg & Anti-HCV Serology; Fasting Lipid/HbA1c Panel & Hepatic Ultrasound`: **46** (7.89%)
- `Routine Preventive Follow-Up`: **41** (7.03%)
