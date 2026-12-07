"""Four-tier clinical liver triage engine combining ML predictions and red-flag rules.

Combines calibrated multi-disease probabilities from saved models
(``models/classical_lgbm/`` and ``models/hybrid_qnn/``) with deterministic
clinical red-flag rules:
1. Cholestatic / PBC pattern: ``alp > 120`` and ``ggt > 60`` (especially female age 40-70)
2. Unexplained young-adult liver injury: ``age < 40`` with ``ast > 40`` or ``alt > 40``
   and negative viral hepatitis risk (``p_viral_hep < tau_viral``)
3. Acute bilirubin elevation: ``total_bilirubin > 2.0`` mg/dL

Outputs a 4-tier triage level (``Normal``, ``Monitor``, ``See a Doctor Soon``,
``Urgent``) and exact recommended confirmatory tests for each patient, runs on
``nhanes_test.csv`` and ``ilpd_external.csv``, and writes ``results/triage_summary.md``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
LGBM_DIR = PROJECT_ROOT / "models" / "classical_lgbm"
HQNN_DIR = PROJECT_ROOT / "models" / "hybrid_qnn"
RESULTS_DIR = PROJECT_ROOT / "results"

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

TARGETS = ["target_fibrosis", "target_masld", "target_viral_hep"]
TIERS = ["Urgent", "See a Doctor Soon", "Monitor", "Normal"]

# Frozen OOF F1-optimal thresholds tuned on nhanes_train.csv
MODEL_THRESHOLDS = {
    "classical_lgbm": {
        "target_fibrosis": 0.23,
        "target_masld": 0.37,
        "target_viral_hep": 0.12,
    },
    "hybrid_qnn": {
        "target_fibrosis": 0.22,
        "target_masld": 0.28,
        "target_viral_hep": 0.09,
    },
}


def build_qnode(n_qubits: int = 4, n_layers: int = 2) -> qml.qnn.TorchLayer:
    """Recreate the 4-qubit PennyLane TorchLayer for Hybrid QNN inference."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def quantum_circuit(inputs: torch.Tensor, weights: torch.Tensor) -> list[torch.Tensor]:
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return qml.qnn.TorchLayer(quantum_circuit, {"weights": (n_layers, n_qubits, 3)})


class HybridQNN(nn.Module):
    """Hybrid Quantum-Classical MLP matching saved weights in models/hybrid_qnn/."""

    def __init__(self, in_features: int = 17, hidden_dim: int = 16, n_targets: int = 3) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 4),
            nn.Tanh(),
        )
        self.quantum_layer = build_qnode()
        self.head = nn.Linear(4, n_targets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = 0.5 * math.pi * (self.encoder(x) + 1.0)
        return self.head(self.quantum_layer(angles))


def predict_lgbm(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Predict calibrated probabilities using saved classical_lgbm raw models."""
    X = df[RAW_FEATURES]
    probs: dict[str, np.ndarray] = {}
    for target in TARGETS:
        clf = joblib.load(LGBM_DIR / f"lgbm_raw_{target}.joblib")
        probs[target] = clf.predict_proba(X)[:, 1]
    return probs


@torch.no_grad()
def predict_hqnn(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Predict 5-fold averaged Platt-calibrated probabilities using saved hybrid_qnn."""
    with open(HQNN_DIR / "hqnn_config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    calibrators = joblib.load(HQNN_DIR / "platt_calibrators.joblib")
    cv_folds = int(cfg["cv_folds"])

    X_raw = df[RAW_FEATURES].to_numpy(dtype=np.float32)
    probs = {target: np.zeros(len(df), dtype=float) for target in TARGETS}

    for fold_idx in range(cv_folds):
        prep = joblib.load(HQNN_DIR / f"preprocess_fold_{fold_idx}.joblib")
        X_scaled = prep["scaler"].transform(prep["imputer"].transform(X_raw))

        model = HybridQNN(in_features=len(RAW_FEATURES), hidden_dim=int(cfg["hidden_dim"]), n_targets=3)
        state = torch.load(HQNN_DIR / f"hqnn_fold_{fold_idx}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.eval()

        logits = model(torch.tensor(X_scaled, dtype=torch.float32)).numpy()
        for d, target in enumerate(TARGETS):
            probs[target] += calibrators[target].predict_proba(logits[:, [d]])[:, 1] / cv_folds

    return probs


def triage_cohort(
    df: pd.DataFrame,
    probs: dict[str, np.ndarray],
    thresholds: dict[str, float],
) -> pd.DataFrame:
    """Assign 4-tier triage levels, red-flag indicators, and confirmatory tests."""
    tau_fib = thresholds["target_fibrosis"]
    tau_mas = thresholds["target_masld"]
    tau_vir = thresholds["target_viral_hep"]

    p_fib = probs["target_fibrosis"]
    p_mas = probs["target_masld"]
    p_vir = probs["target_viral_hep"]

    age = df["age"].to_numpy(dtype=float)
    is_male = df["is_male"].to_numpy(dtype=float)
    ast = df["ast"].to_numpy(dtype=float)
    alt = df["alt"].to_numpy(dtype=float)
    alp = df["alp"].to_numpy(dtype=float)
    ggt = df["ggt"].to_numpy(dtype=float)
    bili = df["total_bilirubin"].to_numpy(dtype=float)

    # Deterministic red-flag rules (NaN-safe comparisons evaluate to False when lab missing)
    rf_cholestatic = np.nan_to_num((alp > 120.0) & (ggt > 60.0), nan=False).astype(bool)
    rf_cholestatic_pbc = rf_cholestatic & (is_male == 0.0) & (age >= 40.0) & (age <= 70.0)

    elevated_transaminase = (ast > 40.0) | (alt > 40.0)
    severe_transaminase = (ast > 120.0) | (alt > 120.0)
    rf_young_injury = (age < 40.0) & elevated_transaminase & (p_vir < tau_vir)
    rf_young_severe = (age < 40.0) & severe_transaminase & (p_vir < tau_vir)

    rf_acute_bili = (bili > 2.0)

    # Model risk flags
    pos_fib = p_fib >= tau_fib
    pos_mas = p_mas >= tau_mas
    pos_vir = p_vir >= tau_vir

    high_fib = p_fib >= max(0.45, 2.0 * tau_fib)
    high_vir = p_vir >= 2.0 * tau_vir
    n_pos_heads = pos_fib.astype(int) + pos_mas.astype(int) + pos_vir.astype(int)

    borderline_any = (
        (p_fib >= 0.70 * tau_fib)
        | (p_mas >= 0.70 * tau_mas)
        | (p_vir >= 0.70 * tau_vir)
    )

    tiers: list[str] = []
    red_flags_col: list[str] = []
    tests_col: list[str] = []

    for i in range(len(df)):
        flags: list[str] = []
        tests: list[str] = []

        if rf_acute_bili[i]:
            flags.append("Acute Bilirubin > 2.0")
            tests.append("Fractionated Bilirubin, RUQ Ultrasound & PT/INR")

        if rf_cholestatic_pbc[i]:
            flags.append("Cholestatic/PBC Pattern (Female 40-70)")
            tests.append("AMA/ANA Autoimmune Panel & RUQ Ultrasound")
        elif rf_cholestatic[i]:
            flags.append("Cholestatic Pattern (ALP>120 & GGT>60)")
            tests.append("AMA/ANA Autoimmune Panel & RUQ Ultrasound")

        if rf_young_injury[i]:
            flags.append("Young-Adult Unexplained Injury (Age<40)")
            tests.append("Ceruloplasmin/Copper & AMA/ANA Autoimmune Panel")

        # Determine 4-tier escalation
        if rf_acute_bili[i] or rf_young_severe[i] or high_fib[i] or high_vir[i] or n_pos_heads[i] >= 2:
            tier = "Urgent"
        elif rf_cholestatic[i] or rf_young_injury[i] or pos_fib[i] or pos_vir[i]:
            tier = "See a Doctor Soon"
        elif pos_mas[i] or borderline_any[i]:
            tier = "Monitor"
        else:
            tier = "Normal"

        # Add disease-specific confirmatory tests
        if pos_fib[i] or (tier == "Monitor" and p_fib[i] >= 0.70 * tau_fib):
            tests.append("FibroScan Elastography")
        if pos_vir[i] or (tier == "Monitor" and p_vir[i] >= 0.70 * tau_vir):
            tests.append("HBsAg & Anti-HCV Serology")
        if pos_mas[i] or (tier == "Monitor" and p_mas[i] >= 0.70 * tau_mas):
            tests.append("Fasting Lipid/HbA1c Panel & Hepatic Ultrasound")

        # Deduplicate preserving order
        dedup_tests = list(dict.fromkeys(tests))
        if not dedup_tests:
            dedup_tests = ["Routine Preventive Follow-Up"]

        tiers.append(tier)
        red_flags_col.append("; ".join(flags) if flags else "None")
        tests_col.append("; ".join(dedup_tests))

    out = pd.DataFrame(
        {
            "p_fibrosis": p_fib,
            "p_masld": p_mas,
            "p_viral_hep": p_vir,
            "rf_cholestatic": rf_cholestatic,
            "rf_cholestatic_pbc": rf_cholestatic_pbc,
            "rf_young_injury": rf_young_injury,
            "rf_acute_bili": rf_acute_bili,
            "triage_tier": tiers,
            "red_flags": red_flags_col,
            "recommended_tests": tests_col,
        },
        index=df.index,
    )
    for col in ["target_fibrosis", "target_masld", "target_viral_hep", "target_any_liver"]:
        if col in df.columns:
            out[col] = df[col]
    return out


def summarize_triage(
    dataset_name: str,
    model_key: str,
    triage_df: pd.DataFrame,
) -> tuple[str, pd.DataFrame]:
    """Build Markdown summary lines and tier distribution table for one (dataset, model) run."""
    n = len(triage_df)
    target_cols = [c for c in ["target_fibrosis", "target_masld", "target_viral_hep", "target_any_liver"] if c in triage_df.columns]

    rows = []
    for tier in TIERS:
        sub = triage_df[triage_df["triage_tier"] == tier]
        row: dict[str, object] = {
            "Tier": tier,
            "Count": len(sub),
            "Pct": f"{100.0 * len(sub) / n:.2f}%",
        }
        for tc in target_cols:
            tot_pos = int(triage_df[tc].sum())
            tier_pos = int(sub[tc].sum())
            row[f"{tc} (pos / capture%)"] = (
                f"{tier_pos} ({100.0 * tier_pos / max(tot_pos, 1):.1f}%)"
            )
        rows.append(row)

    tier_table = pd.DataFrame(rows)

    rf_counts = {
        "Acute Bilirubin > 2.0 mg/dL": int(triage_df["rf_acute_bili"].sum()),
        "Cholestatic Pattern (ALP > 120 & GGT > 60)": int(triage_df["rf_cholestatic"].sum()),
        "Cholestatic/PBC High-Risk (Female Age 40-70)": int(triage_df["rf_cholestatic_pbc"].sum()),
        "Young-Adult Unexplained Injury (Age < 40, AST/ALT > 40, Low Viral Risk)": int(triage_df["rf_young_injury"].sum()),
    }

    top_tests = triage_df["recommended_tests"].value_counts().head(6)

    md_lines = [
        f"### {dataset_name} — `{model_key}` ($n = {n}$)",
        "",
        "**4-Tier Triage Distribution & True-Case Capture:**",
        "",
        "| " + " | ".join(tier_table.columns) + " |",
        "| " + " | ".join(["---"] * len(tier_table.columns)) + " |",
    ]
    for _, r in tier_table.iterrows():
        md_lines.append("| " + " | ".join(str(r[c]) for c in tier_table.columns) + " |")

    md_lines.extend(["", "**Deterministic Red-Flag Triggers:**", ""])
    for k, v in rf_counts.items():
        md_lines.append(f"- {k}: **{v}** ({100.0 * v / n:.2f}%)")

    md_lines.extend(["", "**Top Recommended Confirmatory Workups:**", ""])
    for test_str, cnt in top_tests.items():
        md_lines.append(f"- `{test_str}`: **{cnt}** ({100.0 * cnt / n:.2f}%)")
    md_lines.append("")

    return "\n".join(md_lines), tier_table


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    nhanes_test = pd.read_csv(PROCESSED_DIR / "nhanes_test.csv")
    ilpd_ext = pd.read_csv(PROCESSED_DIR / "ilpd_external.csv")

    datasets = {
        "nhanes_test.csv": nhanes_test,
        "ilpd_external.csv": ilpd_ext,
    }

    report_sections = [
        "# LiverQ Clinical Triage Summary Report",
        "",
        "## Architecture & Rules",
        "- **Model Backends Evaluated:**",
        "  - `classical_lgbm` (`models/classical_lgbm/`): primary engine for complete panels (`nhanes_test.csv`; highest internal discrimination).",
        "  - `hybrid_qnn` (`models/hybrid_qnn/`): primary engine for missing-modality external clinics (`ilpd_external.csv`; highest external recall/F1 under missing `ggt`/`platelets`/`bmi`).",
        "- **Deterministic Red-Flag Overrides:**",
        "  1. **Acute Bilirubin Elevation:** `total_bilirubin > 2.0` mg/dL → escalates to **Urgent** (`Fractionated Bilirubin, RUQ Ultrasound & PT/INR`).",
        "  2. **Cholestatic / PBC Pattern:** `alp > 120` and `ggt > 60` (high-risk demographic: female age 40–70) → escalates to at least **See a Doctor Soon** (`AMA/ANA Autoimmune Panel & RUQ Ultrasound`). *(Note: `ggt` is `NaN` in `ilpd_external.csv`, so cholestatic GGT+ALP rule does not fire there.)*",
        "  3. **Young-Adult Unexplained Liver Injury:** `age < 40` with `ast > 40` or `alt > 40` and `p_viral_hep < tau_viral` → escalates to **See a Doctor Soon** (**Urgent** if `ast > 120` or `alt > 120`) (`Ceruloplasmin/Copper & AMA/ANA Autoimmune Panel`).",
        "- **4-Tier Escalation Logic:**",
        "  - **Urgent:** Acute bilirubin $>2.0$, severe young-adult injury ($>120$ U/L), high-confidence fibrosis/viral risk ($p \\ge \\max(0.45, 2\\tau)$ for fibrosis or $p \\ge 2\\tau$ for viral), or $\\ge 2$ positive disease heads.",
        "  - **See a Doctor Soon:** Non-urgent red flag, or positive fibrosis (`p_fibrosis >= tau_fib`) or positive viral hepatitis (`p_viral_hep >= tau_viral`).",
        "  - **Monitor:** Isolated positive MASLD (`p_masld >= tau_masld`) or borderline risk (`0.70 * tau <= p < tau`).",
        "  - **Normal:** No red flags and all heads `< 0.70 * tau`.",
        "",
    ]

    for ds_name, df in datasets.items():
        report_sections.append(f"## Dataset: `{ds_name}`")
        report_sections.append("")
        for model_key, pred_fn in [
            ("classical_lgbm", predict_lgbm),
            ("hybrid_qnn", predict_hqnn),
        ]:
            probs = pred_fn(df)
            triage_df = triage_cohort(df, probs, MODEL_THRESHOLDS[model_key])
            md_block, tier_table = summarize_triage(ds_name, model_key, triage_df)
            report_sections.append(md_block)

            print(f"\n=== {ds_name} | {model_key} (n={len(df)}) ===")
            print(tier_table.to_string(index=False))

            # Save patient-level predictions for the best-matched backend per dataset
            if (ds_name == "nhanes_test.csv" and model_key == "classical_lgbm") or (
                ds_name == "ilpd_external.csv" and model_key == "hybrid_qnn"
            ):
                out_csv = RESULTS_DIR / f"triage_predictions_{ds_name.replace('.csv', '')}.csv"
                triage_df.to_csv(out_csv, index=False)

    summary_path = RESULTS_DIR / "triage_summary.md"
    summary_path.write_text("\n".join(report_sections), encoding="utf-8")
    print(f"\nSaved triage summary report to: {summary_path}")


if __name__ == "__main__":
    main()
