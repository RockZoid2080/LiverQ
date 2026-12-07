"""Per-disease threshold tuning on nhanes_train.csv and test/external evaluation.

Loads pre-trained models from ``models/classical_lgbm/`` without retraining:
- Extracts true out-of-fold (OOF) predicted probabilities on ``nhanes_train.csv``
  from each saved ``CalibratedClassifierCV.calibrated_classifiers_`` ensemble.
- Sweeps thresholds strictly on ``nhanes_train.csv`` to find the F1-optimal
  threshold ``tau*`` per (model, disease):
  * Calibrated LightGBM probabilities: grid ``0.05..0.95`` (step ``0.01``).
  * Non-probabilistic clinical scores (``FIB4``, ``APRI``, ``HSI``, ``alt``):
    200-point quantile grid (5th..99th percentile) on ``nhanes_train.csv``.
- Applies frozen ``tau*`` to ``nhanes_test.csv`` and external datasets.

Outputs:
- ``results/fibrosis_metrics.csv``
- ``results/masld_metrics.csv``
- ``results/viral_hep_metrics.csv``
- ``results/per_disease_tables.txt``
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models" / "classical_lgbm"
RESULTS_DIR = PROJECT_ROOT / "results"

CSV_COLUMNS = [
    "Model",
    "Dataset",
    "Threshold",
    "Precision",
    "Recall",
    "F1",
    "F2",
    "AUROC",
    "PR_AUC",
    "Positives",
]

PROB_THRESHOLDS = np.round(np.arange(0.05, 0.955, 0.01), 2)


def add_clinical_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Compute HSI, ast_alt_ratio, and FIB4/APRI if missing without target leakage."""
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


def compute_oof_probabilities(
    cal_clf,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int,
    random_state: int,
) -> np.ndarray:
    """Extract out-of-fold probabilities from a saved CalibratedClassifierCV."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    oof = np.empty(len(X_train), dtype=float)
    if len(cal_clf.calibrated_classifiers_) != cv_folds:
        raise ValueError(
            f"Expected {cv_folds} fold classifiers, found {len(cal_clf.calibrated_classifiers_)}"
        )
    for fold_idx, (_, val_idx) in enumerate(skf.split(X_train, y_train.astype(int))):
        oof[val_idx] = cal_clf.calibrated_classifiers_[fold_idx].predict_proba(
            X_train.iloc[val_idx]
        )[:, 1]
    return oof


def tune_f1_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    is_probability: bool,
) -> float:
    """Find the F1-optimal threshold strictly on training data."""
    valid = (~np.isnan(y_true)) & (~np.isnan(scores))
    y_v = y_true[valid].astype(int)
    s_v = scores[valid]

    if is_probability:
        grid = PROB_THRESHOLDS
    else:
        grid = np.unique(np.quantile(s_v, np.linspace(0.05, 0.99, 200)))

    best_tau = float(grid[0])
    best_f1 = -1.0
    for tau in grid:
        y_pred = (s_v >= tau).astype(int)
        f1 = f1_score(y_v, y_pred, average="binary", pos_label=1, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(tau)
    return best_tau


def evaluate_at_threshold(
    model_name: str,
    dataset_name: str,
    y_true: pd.Series | np.ndarray,
    y_score: pd.Series | np.ndarray,
    threshold: float,
) -> dict[str, object]:
    """Evaluate binary metrics at a frozen threshold plus AUROC and PR-AUC."""
    y_arr = np.asarray(y_true, dtype=float)
    s_arr = np.asarray(y_score, dtype=float)
    valid = (~np.isnan(y_arr)) & (~np.isnan(s_arr))
    y_arr = y_arr[valid].astype(int)
    s_arr = s_arr[valid]

    y_pred = (s_arr >= threshold).astype(int)
    return {
        "Model": model_name,
        "Dataset": dataset_name,
        "Threshold": round(float(threshold), 4),
        "Precision": float(
            precision_score(y_arr, y_pred, average="binary", pos_label=1, zero_division=0)
        ),
        "Recall": float(
            recall_score(y_arr, y_pred, average="binary", pos_label=1, zero_division=0)
        ),
        "F1": float(
            f1_score(y_arr, y_pred, average="binary", pos_label=1, zero_division=0)
        ),
        "F2": float(
            fbeta_score(y_arr, y_pred, beta=2, average="binary", pos_label=1, zero_division=0)
        ),
        "AUROC": float(roc_auc_score(y_arr, s_arr)),
        "PR_AUC": float(average_precision_score(y_arr, s_arr)),
        "Positives": int(y_arr.sum()),
    }


def format_table_block(title: str, df: pd.DataFrame) -> str:
    """Format a DataFrame into a clean fixed-width text table."""
    header = f"=== {title} ==="
    table_str = df[CSV_COLUMNS].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}",
    )
    return f"{header}\n{table_str}\n"


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(MODEL_DIR / "feature_lists.json", encoding="utf-8") as f:
        meta = json.load(f)

    cv_folds = int(meta["cv_folds"])
    random_state = int(meta["random_state"])
    feature_sets: dict[str, list[str]] = meta["feature_sets"]

    train_df = add_clinical_ratios(pd.read_csv(PROCESSED_DIR / "nhanes_train.csv"))
    test_df = add_clinical_ratios(pd.read_csv(PROCESSED_DIR / "nhanes_test.csv"))
    hcv_df = add_clinical_ratios(pd.read_csv(PROCESSED_DIR / "uci_hcv_external.csv"))
    ilpd_df = add_clinical_ratios(pd.read_csv(PROCESSED_DIR / "ilpd_external.csv"))

    # Load all saved models from models/classical_lgbm/
    models: dict[tuple[str, str], object] = {}
    for key, info in meta["models"].items():
        fs_name = info["feature_set"]
        target = info["target"]
        models[(fs_name, target)] = joblib.load(MODEL_DIR / info["file"])

    # Tune F1-optimal thresholds strictly on nhanes_train.csv
    tuned_thresholds: dict[tuple[str, str], float] = {}
    for (fs_name, target), cal_clf in models.items():
        cols = feature_sets[fs_name]
        oof_probs = compute_oof_probabilities(
            cal_clf, train_df[cols], train_df[target], cv_folds, random_state
        )
        tuned_thresholds[(fs_name, target)] = tune_f1_threshold(
            train_df[target].to_numpy(), oof_probs, is_probability=True
        )

    clinical_specs = [
        ("FIB-4", "FIB4", "target_fibrosis"),
        ("APRI", "APRI", "target_fibrosis"),
        ("HSI", "HSI", "target_masld"),
        ("Raw ALT", "alt", "target_viral_hep"),
    ]
    clinical_thresholds: dict[str, float] = {}
    for name, col, target in clinical_specs:
        clinical_thresholds[name] = tune_f1_threshold(
            train_df[target].to_numpy(), train_df[col].to_numpy(), is_probability=False
        )

    # 1. Fibrosis Metrics (nhanes_test + uci_hcv_external)
    fib_rows = [
        evaluate_at_threshold(
            "FIB-4",
            "nhanes_test",
            test_df["target_fibrosis"],
            test_df["FIB4"],
            clinical_thresholds["FIB-4"],
        ),
        evaluate_at_threshold(
            "APRI",
            "nhanes_test",
            test_df["target_fibrosis"],
            test_df["APRI"],
            clinical_thresholds["APRI"],
        ),
    ]
    for fs_name, label in [
        ("raw", "LightGBM raw"),
        ("raw_plus_ratios", "LightGBM raw_plus_ratios"),
    ]:
        cols = feature_sets[fs_name]
        tau = tuned_thresholds[(fs_name, "target_fibrosis")]
        m = models[(fs_name, "target_fibrosis")]
        fib_rows.append(
            evaluate_at_threshold(
                label, "nhanes_test", test_df["target_fibrosis"], m.predict_proba(test_df[cols])[:, 1], tau
            )
        )
        fib_rows.append(
            evaluate_at_threshold(
                label, "uci_hcv_external", hcv_df["target_fibrosis"], m.predict_proba(hcv_df[cols])[:, 1], tau
            )
        )
    fib_df = pd.DataFrame(fib_rows, columns=CSV_COLUMNS)

    # 2. MASLD Metrics (nhanes_test)
    masld_rows = [
        evaluate_at_threshold(
            "HSI",
            "nhanes_test",
            test_df["target_masld"],
            test_df["HSI"],
            clinical_thresholds["HSI"],
        )
    ]
    for fs_name, label in [
        ("raw", "LightGBM raw"),
        ("raw_plus_ratios", "LightGBM raw_plus_ratios"),
    ]:
        cols = feature_sets[fs_name]
        tau = tuned_thresholds[(fs_name, "target_masld")]
        m = models[(fs_name, "target_masld")]
        masld_rows.append(
            evaluate_at_threshold(
                label, "nhanes_test", test_df["target_masld"], m.predict_proba(test_df[cols])[:, 1], tau
            )
        )
    masld_df = pd.DataFrame(masld_rows, columns=CSV_COLUMNS)

    # 3. Viral Hepatitis Metrics (nhanes_test + uci_hcv_external)
    vir_rows = [
        evaluate_at_threshold(
            "Raw ALT",
            "nhanes_test",
            test_df["target_viral_hep"],
            test_df["alt"],
            clinical_thresholds["Raw ALT"],
        ),
        evaluate_at_threshold(
            "Raw ALT",
            "uci_hcv_external",
            hcv_df["target_viral_hep"],
            hcv_df["alt"],
            clinical_thresholds["Raw ALT"],
        ),
    ]
    for fs_name, label in [
        ("raw", "LightGBM raw"),
        ("raw_plus_ratios", "LightGBM raw_plus_ratios"),
    ]:
        cols = feature_sets[fs_name]
        tau = tuned_thresholds[(fs_name, "target_viral_hep")]
        m = models[(fs_name, "target_viral_hep")]
        vir_rows.append(
            evaluate_at_threshold(
                label, "nhanes_test", test_df["target_viral_hep"], m.predict_proba(test_df[cols])[:, 1], tau
            )
        )
        vir_rows.append(
            evaluate_at_threshold(
                label, "uci_hcv_external", hcv_df["target_viral_hep"], m.predict_proba(hcv_df[cols])[:, 1], tau
            )
        )
    vir_df = pd.DataFrame(vir_rows, columns=CSV_COLUMNS)

    # Save 3 per-disease CSVs
    fib_df.to_csv(RESULTS_DIR / "fibrosis_metrics.csv", index=False)
    masld_df.to_csv(RESULTS_DIR / "masld_metrics.csv", index=False)
    vir_df.to_csv(RESULTS_DIR / "viral_hep_metrics.csv", index=False)

    # Supplemental check on ilpd_external.csv using frozen per-disease thresholds (any head >= tau*)
    ilpd_rows = []
    for fs_name, label in [
        ("raw", "LightGBM max-head (raw)"),
        ("raw_plus_ratios", "LightGBM max-head (raw_plus_ratios)"),
    ]:
        cols = feature_sets[fs_name]
        p_fib = models[(fs_name, "target_fibrosis")].predict_proba(ilpd_df[cols])[:, 1]
        p_mas = models[(fs_name, "target_masld")].predict_proba(ilpd_df[cols])[:, 1]
        p_vir = models[(fs_name, "target_viral_hep")].predict_proba(ilpd_df[cols])[:, 1]
        p_max = np.maximum.reduce([p_fib, p_mas, p_vir])
        tau_min = min(
            tuned_thresholds[(fs_name, "target_fibrosis")],
            tuned_thresholds[(fs_name, "target_masld")],
            tuned_thresholds[(fs_name, "target_viral_hep")],
        )
        # Flag positive if any head meets its own frozen F1-optimal threshold
        y_pred_any = (
            (p_fib >= tuned_thresholds[(fs_name, "target_fibrosis")])
            | (p_mas >= tuned_thresholds[(fs_name, "target_masld")])
            | (p_vir >= tuned_thresholds[(fs_name, "target_viral_hep")])
        ).astype(int)
        y_true = ilpd_df["target_any_liver"].to_numpy(dtype=int)
        ilpd_rows.append(
            {
                "Model": label,
                "Dataset": "ilpd_external",
                "Threshold": round(float(tau_min), 4),
                "Precision": float(precision_score(y_true, y_pred_any, average="binary", pos_label=1, zero_division=0)),
                "Recall": float(recall_score(y_true, y_pred_any, average="binary", pos_label=1, zero_division=0)),
                "F1": float(f1_score(y_true, y_pred_any, average="binary", pos_label=1, zero_division=0)),
                "F2": float(fbeta_score(y_true, y_pred_any, beta=2, average="binary", pos_label=1, zero_division=0)),
                "AUROC": float(roc_auc_score(y_true, p_max)),
                "PR_AUC": float(average_precision_score(y_true, p_max)),
                "Positives": int(y_true.sum()),
            }
        )
    ilpd_df_metrics = pd.DataFrame(ilpd_rows, columns=CSV_COLUMNS)

    blocks = [
        format_table_block("FIBROSIS METRICS (results/fibrosis_metrics.csv)", fib_df),
        format_table_block("MASLD METRICS (results/masld_metrics.csv)", masld_df),
        format_table_block("VIRAL HEPATITIS METRICS (results/viral_hep_metrics.csv)", vir_df),
        format_table_block(
            "SUPPLEMENTAL: ILPD ANY-LIVER SCREENING (any head >= frozen tau*)",
            ilpd_df_metrics,
        ),
    ]
    report_txt = "\n".join(blocks)
    (RESULTS_DIR / "per_disease_tables.txt").write_text(report_txt, encoding="utf-8")
    print(report_txt)


if __name__ == "__main__":
    main()
