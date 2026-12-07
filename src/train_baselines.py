"""Train calibrated LightGBM baselines and evaluate clinical formulas on LiverQ.

Evaluates:
1. Clinical formulas on ``nhanes_test.csv``:
   - ``FIB4`` and ``APRI`` vs. ``target_fibrosis``
   - ``HSI`` vs. ``target_masld``
   - Raw ``alt`` vs. ``target_viral_hep``
2. 5-fold CV + Platt-calibrated (``sigmoid``) LightGBM on ``nhanes_train.csv``
   under two feature ablations:
   - ``raw``: 17 harmonized raw labs + risk factors (no ``FIB4``/``APRI``)
   - ``raw_plus_ratios``: 17 raw features + ``FIB4``, ``APRI``, ``HSI``, ``ast_alt_ratio``
3. External validation on ``uci_hcv_external.csv`` and ``ilpd_external.csv``
   using native LightGBM ``NaN`` handling.

Outputs:
- ``models/classical_lgbm/*.joblib`` and ``models/classical_lgbm/feature_lists.json``
- ``results/baseline_metrics.csv``
- ``results/BASELINE_REPORT.md``
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models" / "classical_lgbm"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_STATE = 42
N_SPLITS = 5
CALIBRATION_METHOD = "sigmoid"

RAW_FEATURES = [
    "age",
    "is_male",
    "ast",
    "alt",
    "alp",
    "ggt",
    "total_bilirubin",
    "albumin",
    "total_protein",
    "platelets",
    "bmi",
    "waist",
    "hba1c",
    "triglycerides",
    "diabetes",
    "alc_freq",
    "alc_drinks",
]

RATIO_FEATURES = ["FIB4", "APRI", "HSI", "ast_alt_ratio"]
RAW_PLUS_RATIOS_FEATURES = RAW_FEATURES + RATIO_FEATURES

TARGETS = ["target_fibrosis", "target_masld", "target_viral_hep"]

FORMULA_SPECS = [
    {
        "model": "FIB-4",
        "target": "target_fibrosis",
        "col": "FIB4",
        "std_cutoff": 1.30,
        "cutoff_note": "FIB-4 >= 1.30",
    },
    {
        "model": "APRI",
        "target": "target_fibrosis",
        "col": "APRI",
        "std_cutoff": 0.50,
        "cutoff_note": "APRI >= 0.50",
    },
    {
        "model": "HSI",
        "target": "target_masld",
        "col": "HSI",
        "std_cutoff": 36.0,
        "cutoff_note": "HSI >= 36.0",
    },
    {
        "model": "Raw ALT",
        "target": "target_viral_hep",
        "col": "alt",
        "std_cutoff": 40.0,
        "cutoff_note": "ALT >= 40 U/L",
    },
]


def add_clinical_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Compute HSI and AST/ALT ratio (and FIB4/APRI if missing) without target leakage."""
    out = df.copy()
    out["ast_alt_ratio"] = out["ast"] / out["alt"]
    out["HSI"] = (
        8.0 * (out["alt"] / out["ast"])
        + out["bmi"]
        + 2.0 * (1.0 - out["is_male"])
        + 2.0 * (out["diabetes"] == 1.0).astype(int)
    )
    if "FIB4" not in out.columns:
        out["FIB4"] = (out["age"] * out["ast"]) / (
            out["platelets"] * np.sqrt(out["alt"])
        )
    if "APRI" not in out.columns:
        out["APRI"] = ((out["ast"] / 40.0) * 100.0) / out["platelets"]
    return out


def compute_npv(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> float:
    """Compute Negative Predictive Value at ``y_score >= threshold``."""
    neg_pred = y_score < threshold
    denom = int(neg_pred.sum())
    if denom == 0:
        return float("nan")
    tn = int(((y_true == 0) & neg_pred).sum())
    return tn / denom


def evaluate_predictions(
    dataset: str,
    target: str,
    model_name: str,
    feature_set: str,
    y_true: pd.Series | np.ndarray,
    y_score: pd.Series | np.ndarray,
    is_probability: bool,
    std_cutoff: float = 0.50,
    cutoff_note: str = "p >= 0.50",
) -> dict[str, object]:
    """Compute AUROC, PR-AUC, operating-point Sens/Spec, NPV, and Brier Score."""
    y_arr = np.asarray(y_true, dtype=float)
    s_arr = np.asarray(y_score, dtype=float)
    valid = (~np.isnan(y_arr)) & (~np.isnan(s_arr))
    y_arr = y_arr[valid].astype(int)
    s_arr = s_arr[valid]

    fpr, tpr, thresholds = roc_curve(y_arr, s_arr)

    # Sensitivity at >= 90% Specificity (fpr <= 0.10)
    spec_mask = fpr <= 0.10
    sens_at_90spec = float(np.max(tpr[spec_mask])) if np.any(spec_mask) else 0.0

    # Specificity at >= 90% Sensitivity (tpr >= 0.90)
    sens_mask = tpr >= 0.90
    if np.any(sens_mask):
        idx_90sens = int(np.where(sens_mask)[0][0])
        spec_at_90sens = float(1.0 - fpr[idx_90sens])
        thresh_90sens = float(thresholds[idx_90sens])
        npv_at_90sens = compute_npv(y_arr, s_arr, thresh_90sens)
    else:
        spec_at_90sens = 0.0
        npv_at_90sens = float("nan")

    brier = float(brier_score_loss(y_arr, s_arr)) if is_probability else float("nan")

    return {
        "dataset": dataset,
        "target": target,
        "model": model_name,
        "feature_set": feature_set,
        "n_eval": int(len(y_arr)),
        "n_pos": int(y_arr.sum()),
        "pos_rate": float(y_arr.mean()),
        "auroc": float(roc_auc_score(y_arr, s_arr)),
        "pr_auc": float(average_precision_score(y_arr, s_arr)),
        "sens_at_90spec": sens_at_90spec,
        "spec_at_90sens": spec_at_90sens,
        "npv_at_90sens": float(npv_at_90sens),
        "npv_std_cutoff": float(compute_npv(y_arr, s_arr, std_cutoff)),
        "std_cutoff_note": cutoff_note,
        "brier_score": brier,
    }


def train_calibrated_lgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[CalibratedClassifierCV, float]:
    """Fit a 5-fold stratified Platt-calibrated LightGBM classifier."""
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = n_neg / max(n_pos, 1)

    base_clf = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
    )
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    cal_clf = CalibratedClassifierCV(
        estimator=base_clf,
        method=CALIBRATION_METHOD,
        cv=skf,
    )
    cal_clf.fit(X_train, y_train.astype(int))
    return cal_clf, float(scale_pos_weight)


def format_markdown_report(metrics_df: pd.DataFrame) -> str:
    """Render a structured Markdown summary report from baseline_metrics."""
    lines = [
        "# LiverQ Baseline Benchmark Report",
        "",
        "## Setup",
        f"- **Training Set:** `data/processed/nhanes_train.csv`",
        f"- **Internal Test Set:** `data/processed/nhanes_test.csv`",
        f"- **External Validation:** `data/processed/uci_hcv_external.csv`, `data/processed/ilpd_external.csv`",
        f"- **Model:** `LGBMClassifier` with `scale_pos_weight = n_neg / n_pos` wrapped in "
        f"`CalibratedClassifierCV(method='{CALIBRATION_METHOD}', cv={N_SPLITS})`.",
        "- **Ablations:**",
        "  - `raw` (17 features): harmonized raw labs + demographics/risk factors (`FIB4` and `APRI` strictly excluded).",
        "  - `raw_plus_ratios` (21 features): 17 raw features + `FIB4`, `APRI`, `HSI`, `ast_alt_ratio`.",
        "- **Notes:** Raw clinical formula scores (`FIB-4`, `APRI`, `HSI`, `Raw ALT`) are non-probabilistic, "
        "so `brier_score` is `N/A`. `npv_std_cutoff` uses `p >= 0.50` for calibrated LightGBM probabilities and "
        "guideline rule-out thresholds (`FIB-4 >= 1.30`, `APRI >= 0.50`, `HSI >= 36.0`, `ALT >= 40 U/L`) for formulas.",
        "",
    ]

    display_cols = [
        "dataset",
        "target",
        "model",
        "feature_set",
        "n_eval",
        "auroc",
        "pr_auc",
        "sens_at_90spec",
        "spec_at_90sens",
        "npv_at_90sens",
        "npv_std_cutoff",
        "brier_score",
    ]

    for title, subset_mask in [
        ("Internal Evaluation (`nhanes_test.csv`)", metrics_df["dataset"] == "nhanes_test"),
        (
            "External Validation (`uci_hcv_external.csv` & `ilpd_external.csv`)",
            metrics_df["dataset"].isin(["uci_hcv_external", "ilpd_external"]),
        ),
    ]:
        sub = metrics_df.loc[subset_mask, display_cols].copy()
        lines.append(f"## {title}")
        lines.append("")
        header = "| " + " | ".join(display_cols) + " |"
        sep = "| " + " | ".join(["---"] * len(display_cols)) + " |"
        lines.extend([header, sep])
        for _, row in sub.iterrows():
            vals = []
            for col in display_cols:
                v = row[col]
                if col in {"dataset", "target", "model", "feature_set"}:
                    vals.append(str(v))
                elif col == "n_eval":
                    vals.append(str(int(v)))
                elif pd.isna(v):
                    vals.append("N/A")
                else:
                    vals.append(f"{float(v):.4f}")
            lines.append("| " + " | ".join(vals) + " |")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = add_clinical_ratios(pd.read_csv(PROCESSED_DIR / "nhanes_train.csv"))
    test_df = add_clinical_ratios(pd.read_csv(PROCESSED_DIR / "nhanes_test.csv"))
    hcv_df = add_clinical_ratios(pd.read_csv(PROCESSED_DIR / "uci_hcv_external.csv"))
    ilpd_df = add_clinical_ratios(pd.read_csv(PROCESSED_DIR / "ilpd_external.csv"))

    # Guard against accidental target/ID leakage in feature lists.
    forbidden = {"SEQN", *TARGETS, "target_any_liver"}
    assert not (set(RAW_PLUS_RATIOS_FEATURES) & forbidden)
    assert "FIB4" not in RAW_FEATURES and "APRI" not in RAW_FEATURES

    metrics_rows: list[dict[str, object]] = []

    # 1. Clinical Formula Baselines on nhanes_test.csv
    for spec in FORMULA_SPECS:
        metrics_rows.append(
            evaluate_predictions(
                dataset="nhanes_test",
                target=spec["target"],
                model_name=spec["model"],
                feature_set="clinical_formula",
                y_true=test_df[spec["target"]],
                y_score=test_df[spec["col"]],
                is_probability=False,
                std_cutoff=spec["std_cutoff"],
                cutoff_note=spec["cutoff_note"],
            )
        )

    # 2. Train Calibrated LightGBM models (Raw Labs + Risk Factors vs. Raw + Clinical Ratios)
    feature_sets = {
        "raw": RAW_FEATURES,
        "raw_plus_ratios": RAW_PLUS_RATIOS_FEATURES,
    }
    metadata: dict[str, object] = {
        "calibration_method": CALIBRATION_METHOD,
        "cv_folds": N_SPLITS,
        "random_state": RANDOM_STATE,
        "feature_sets": feature_sets,
        "models": {},
    }

    trained_models: dict[str, dict[str, CalibratedClassifierCV]] = {}

    for fs_name, cols in feature_sets.items():
        trained_models[fs_name] = {}
        for target in TARGETS:
            cal_clf, spw = train_calibrated_lgbm(train_df[cols], train_df[target])
            trained_models[fs_name][target] = cal_clf

            model_filename = f"lgbm_{fs_name}_{target}.joblib"
            joblib.dump(cal_clf, MODEL_DIR / model_filename)
            metadata["models"][f"{fs_name}:{target}"] = {
                "file": model_filename,
                "feature_set": fs_name,
                "target": target,
                "n_features": len(cols),
                "scale_pos_weight": round(spw, 4),
            }

            p_test = cal_clf.predict_proba(test_df[cols])[:, 1]
            metrics_rows.append(
                evaluate_predictions(
                    dataset="nhanes_test",
                    target=target,
                    model_name=f"LightGBM ({fs_name})",
                    feature_set=fs_name,
                    y_true=test_df[target],
                    y_score=p_test,
                    is_probability=True,
                )
            )

        # 3. External Validation on uci_hcv_external.csv (native LightGBM NaN handling)
        p_hcv_fib = trained_models[fs_name]["target_fibrosis"].predict_proba(hcv_df[cols])[:, 1]
        metrics_rows.append(
            evaluate_predictions(
                dataset="uci_hcv_external",
                target="target_fibrosis",
                model_name=f"LightGBM ({fs_name})",
                feature_set=fs_name,
                y_true=hcv_df["target_fibrosis"],
                y_score=p_hcv_fib,
                is_probability=True,
            )
        )

        p_hcv_vir = trained_models[fs_name]["target_viral_hep"].predict_proba(hcv_df[cols])[:, 1]
        metrics_rows.append(
            evaluate_predictions(
                dataset="uci_hcv_external",
                target="target_viral_hep",
                model_name=f"LightGBM ({fs_name})",
                feature_set=fs_name,
                y_true=hcv_df["target_viral_hep"],
                y_score=p_hcv_vir,
                is_probability=True,
            )
        )

        # 4. External Validation on ilpd_external.csv: max(p_fibrosis, p_masld, p_viral_hep)
        p_ilpd_any = np.maximum.reduce(
            [
                trained_models[fs_name]["target_fibrosis"].predict_proba(ilpd_df[cols])[:, 1],
                trained_models[fs_name]["target_masld"].predict_proba(ilpd_df[cols])[:, 1],
                trained_models[fs_name]["target_viral_hep"].predict_proba(ilpd_df[cols])[:, 1],
            ]
        )
        metrics_rows.append(
            evaluate_predictions(
                dataset="ilpd_external",
                target="target_any_liver",
                model_name=f"LightGBM max-head ({fs_name})",
                feature_set=fs_name,
                y_true=ilpd_df["target_any_liver"],
                y_score=p_ilpd_any,
                is_probability=True,
            )
        )

    with open(MODEL_DIR / "feature_lists.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_csv_path = RESULTS_DIR / "baseline_metrics.csv"
    metrics_df.to_csv(metrics_csv_path, index=False)

    report_md_path = RESULTS_DIR / "BASELINE_REPORT.md"
    report_md_path.write_text(format_markdown_report(metrics_df), encoding="utf-8")

    print(f"Saved calibrated LightGBM models & feature lists to: {MODEL_DIR}")
    print(f"Saved metrics CSV to: {metrics_csv_path}")
    print(f"Saved Markdown report to: {report_md_path}\n")

    print_cols = [
        "dataset",
        "target",
        "model",
        "n_eval",
        "auroc",
        "pr_auc",
        "sens_at_90spec",
        "spec_at_90sens",
        "npv_at_90sens",
        "npv_std_cutoff",
        "brier_score",
    ]
    print("=== FULL BASELINE COMPARISON TABLE ===")
    print(
        metrics_df[print_cols].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
            na_rep="N/A",
        )
    )


if __name__ == "__main__":
    main()
