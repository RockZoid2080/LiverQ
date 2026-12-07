"""Train Calibrated CatBoost and Hybrid Quantum-Classical NN (PennyLane + PyTorch).

Uses the harmonized raw 17-feature set from ``data/processed/``:
1. Calibrated CatBoost (``models/classical_catboost/``):
   5-fold stratified CV Platt-calibrated (``sigmoid``) ``CatBoostClassifier``
   for ``target_fibrosis``, ``target_masld``, and ``target_viral_hep`` with
   native ``NaN`` handling.
2. Hybrid Quantum-Classical Neural Network (``models/hybrid_qnn/``):
   Median imputation + ``StandardScaler`` -> PyTorch MLP (17 -> 16 -> 4, Tanh
   scaled to ``[0, pi]``) -> PennyLane 4-qubit ``default.qubit``
   (``AngleEmbedding`` + 2 ``StronglyEntanglingLayers``) -> ``Linear(4, 3)``,
   trained jointly across 5 folds with ``BCEWithLogitsLoss(pos_weight=...)``
   and ``AdamW``, followed by validation-fold Platt calibration.
3. Tunes F1-optimal thresholds strictly on ``nhanes_train.csv`` OOF predictions,
   appends results idempotently to ``results/fibrosis_metrics.csv``,
   ``results/masld_metrics.csv``, and ``results/viral_hep_metrics.csv``, evaluates
   ``ilpd_external.csv``, and prints full comparison tables.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pennylane as qml
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CATBOOST_DIR = PROJECT_ROOT / "models" / "classical_catboost"
HQNN_DIR = PROJECT_ROOT / "models" / "hybrid_qnn"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_STATE = 42
N_SPLITS = 5
N_QUBITS = 4
N_Q_LAYERS = 2
HQNN_EPOCHS = 40
HQNN_BATCH_SIZE = 256
HQNN_LR = 5e-3
HQNN_WEIGHT_DECAY = 1e-3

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
PROB_THRESHOLDS = np.round(np.arange(0.05, 0.955, 0.01), 2)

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

NEW_MODEL_NAMES = {"CatBoost raw", "Hybrid QNN raw"}


def set_global_seed(seed: int = RANDOM_STATE) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tune_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Sweep thresholds [0.05, 0.95] on OOF probabilities to maximize F1."""
    best_tau = float(PROB_THRESHOLDS[0])
    best_f1 = -1.0
    for tau in PROB_THRESHOLDS:
        y_pred = (probs >= tau).astype(int)
        score = f1_score(y_true, y_pred, average="binary", pos_label=1, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_tau = float(tau)
    return best_tau


def evaluate_binary(
    model_name: str,
    dataset_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    """Compute binary metrics at frozen threshold plus AUROC and PR-AUC."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    y_pred = (p_arr >= threshold).astype(int)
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
        "AUROC": float(roc_auc_score(y_arr, p_arr)),
        "PR_AUC": float(average_precision_score(y_arr, p_arr)),
        "Positives": int(y_arr.sum()),
    }


def train_calibrated_catboost(
    train_df: pd.DataFrame,
) -> tuple[dict[str, CalibratedClassifierCV], dict[str, np.ndarray]]:
    """Train 5-fold Platt-calibrated CatBoost models and return models + OOF probs."""
    CATBOOST_DIR.mkdir(parents=True, exist_ok=True)
    X_train = train_df[RAW_FEATURES]
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    cb_models: dict[str, CalibratedClassifierCV] = {}
    cb_oof: dict[str, np.ndarray] = {}
    meta_models: dict[str, object] = {}

    for target in TARGETS:
        y_train = train_df[target].to_numpy(dtype=int)
        n_pos = int((y_train == 1).sum())
        n_neg = int((y_train == 0).sum())
        spw = n_neg / max(n_pos, 1)

        base_cb = CatBoostClassifier(
            iterations=500,
            learning_rate=0.04,
            depth=6,
            l2_leaf_reg=3.0,
            scale_pos_weight=spw,
            nan_mode="Min",
            random_seed=RANDOM_STATE,
            allow_writing_files=False,
            verbose=0,
        )
        cal_cb = CalibratedClassifierCV(
            estimator=base_cb,
            method="sigmoid",
            cv=skf,
        )
        cal_cb.fit(X_train, y_train)

        oof = np.empty(len(X_train), dtype=float)
        for fold_idx, (_, val_idx) in enumerate(skf.split(X_train, y_train)):
            oof[val_idx] = cal_cb.calibrated_classifiers_[fold_idx].predict_proba(
                X_train.iloc[val_idx]
            )[:, 1]

        model_file = f"catboost_raw_{target}.joblib"
        joblib.dump(cal_cb, CATBOOST_DIR / model_file)
        cb_models[target] = cal_cb
        cb_oof[target] = oof
        meta_models[target] = {
            "file": model_file,
            "scale_pos_weight": round(float(spw), 4),
            "oof_auroc": round(float(roc_auc_score(y_train, oof)), 4),
        }
        print(
            f"[CatBoost] {target:<17s} | spw={spw:5.2f} | "
            f"OOF AUROC={roc_auc_score(y_train, oof):.4f} | PR-AUC={average_precision_score(y_train, oof):.4f}"
        )

    with open(CATBOOST_DIR / "feature_lists.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "features": RAW_FEATURES,
                "calibration_method": "sigmoid",
                "cv_folds": N_SPLITS,
                "random_state": RANDOM_STATE,
                "models": meta_models,
            },
            f,
            indent=2,
        )

    return cb_models, cb_oof


def build_qnode() -> qml.qnn.TorchLayer:
    """Create a 4-qubit PennyLane TorchLayer with AngleEmbedding + 2 StronglyEntanglingLayers."""
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def quantum_circuit(inputs: torch.Tensor, weights: torch.Tensor) -> list[torch.Tensor]:
        qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

    return qml.qnn.TorchLayer(quantum_circuit, {"weights": (N_Q_LAYERS, N_QUBITS, 3)})


class HybridQNN(nn.Module):
    """Hybrid Quantum-Classical MLP: 17 -> 16 -> 4 (Tanh->[0,pi]) -> 4-qubit QNN -> 3 logits."""

    def __init__(self, in_features: int = 17, hidden_dim: int = 16, n_targets: int = 3) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, N_QUBITS),
            nn.Tanh(),
        )
        self.quantum_layer = build_qnode()
        self.head = nn.Linear(N_QUBITS, n_targets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        angles = 0.5 * math.pi * (self.encoder(x) + 1.0)
        q_out = self.quantum_layer(angles)
        return self.head(q_out)


@torch.no_grad()
def predict_logits(model: HybridQNN, X_scaled: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Run batched forward pass to collect raw logits."""
    model.eval()
    logits_list = []
    for start in range(0, len(X_scaled), batch_size):
        xb = torch.tensor(X_scaled[start : start + batch_size], dtype=torch.float32)
        logits_list.append(model(xb).cpu().numpy())
    return np.vstack(logits_list)


def train_and_calibrate_hqnn(
    train_df: pd.DataFrame,
    eval_dfs: dict[str, pd.DataFrame],
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Train 5-fold Hybrid QNN, calibrate logits on validation folds, and return OOF + eval probs."""
    HQNN_DIR.mkdir(parents=True, exist_ok=True)
    X_raw = train_df[RAW_FEATURES].to_numpy(dtype=np.float32)
    Y_raw = train_df[TARGETS].to_numpy(dtype=np.float32)

    strat_tuple = (
        train_df["target_fibrosis"].astype(str)
        + "_"
        + train_df["target_masld"].astype(str)
        + "_"
        + train_df["target_viral_hep"].astype(str)
    )
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    oof_logits = np.zeros((len(train_df), len(TARGETS)), dtype=float)
    eval_logits_folds: dict[str, list[np.ndarray]] = {k: [] for k in eval_dfs}

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X_raw, strat_tuple)):
        set_global_seed(RANDOM_STATE + fold_idx)

        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(imputer.fit_transform(X_raw[tr_idx]))
        X_val = scaler.transform(imputer.transform(X_raw[val_idx]))
        Y_tr = Y_raw[tr_idx]
        Y_val = Y_raw[val_idx]

        n_pos = Y_tr.sum(axis=0)
        n_neg = len(Y_tr) - n_pos
        pos_weight = torch.tensor(n_neg / np.maximum(n_pos, 1.0), dtype=torch.float32)

        model = HybridQNN(in_features=len(RAW_FEATURES), hidden_dim=16, n_targets=len(TARGETS))
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=HQNN_LR, weight_decay=HQNN_WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=HQNN_EPOCHS)

        loader = DataLoader(
            TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(Y_tr, dtype=torch.float32)),
            batch_size=HQNN_BATCH_SIZE,
            shuffle=True,
        )

        best_val_auroc = -1.0
        best_state: dict[str, torch.Tensor] | None = None

        for epoch in range(1, HQNN_EPOCHS + 1):
            model.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
            scheduler.step()

            val_logits = predict_logits(model, X_val)
            aurocs = [
                roc_auc_score(Y_val[:, d], val_logits[:, d]) for d in range(len(TARGETS))
            ]
            mean_auroc = float(np.mean(aurocs))
            if mean_auroc > best_val_auroc:
                best_val_auroc = mean_auroc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict(best_state)
        oof_logits[val_idx] = predict_logits(model, X_val)

        # Save fold artifacts
        torch.save(best_state, HQNN_DIR / f"hqnn_fold_{fold_idx}.pt")
        joblib.dump({"imputer": imputer, "scaler": scaler}, HQNN_DIR / f"preprocess_fold_{fold_idx}.joblib")

        for name, df_ev in eval_dfs.items():
            X_ev = scaler.transform(imputer.transform(df_ev[RAW_FEATURES].to_numpy(dtype=np.float32)))
            eval_logits_folds[name].append(predict_logits(model, X_ev))

        fold_aurocs = [
            roc_auc_score(Y_val[:, d], oof_logits[val_idx, d]) for d in range(len(TARGETS))
        ]
        print(
            f"[Hybrid QNN] Fold {fold_idx} | Best Mean Val AUROC={best_val_auroc:.4f} "
            f"(Fib={fold_aurocs[0]:.4f}, MASLD={fold_aurocs[1]:.4f}, Viral={fold_aurocs[2]:.4f})"
        )

    # Calibrate output probabilities on validation-fold logits (OOF)
    oof_probs = np.zeros_like(oof_logits)
    calibrators: dict[str, LogisticRegression] = {}
    eval_probs: dict[str, np.ndarray] = {
        name: np.zeros((len(df_ev), len(TARGETS)), dtype=float)
        for name, df_ev in eval_dfs.items()
    }

    for d, target in enumerate(TARGETS):
        y_d = Y_raw[:, d].astype(int)
        # Nested OOF Platt calibration so threshold tuning sees strictly out-of-fold calibrated probs
        oof_probs[:, d] = cross_val_predict(
            LogisticRegression(),
            oof_logits[:, [d]],
            y_d,
            cv=skf,
            method="predict_proba",
        )[:, 1]

        cal = LogisticRegression()
        cal.fit(oof_logits[:, [d]], y_d)
        calibrators[target] = cal

        for name in eval_dfs:
            fold_prob_preds = [
                cal.predict_proba(fold_logits[:, [d]])[:, 1]
                for fold_logits in eval_logits_folds[name]
            ]
            eval_probs[name][:, d] = np.mean(fold_prob_preds, axis=0)

        print(
            f"[Hybrid QNN Calibrated] {target:<17s} | "
            f"OOF AUROC={roc_auc_score(y_d, oof_probs[:, d]):.4f} | "
            f"PR-AUC={average_precision_score(y_d, oof_probs[:, d]):.4f}"
        )

    joblib.dump(calibrators, HQNN_DIR / "platt_calibrators.joblib")
    with open(HQNN_DIR / "hqnn_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "features": RAW_FEATURES,
                "targets": TARGETS,
                "n_qubits": N_QUBITS,
                "n_layers": N_Q_LAYERS,
                "hidden_dim": 16,
                "epochs": HQNN_EPOCHS,
                "batch_size": HQNN_BATCH_SIZE,
                "lr": HQNN_LR,
                "weight_decay": HQNN_WEIGHT_DECAY,
                "cv_folds": N_SPLITS,
                "random_state": RANDOM_STATE,
            },
            f,
            indent=2,
        )

    return oof_probs, eval_probs


def append_idempotent(csv_path: Path, new_rows: list[dict[str, object]]) -> pd.DataFrame:
    """Append new rows to an existing disease metrics CSV without duplicating on re-runs."""
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        existing = existing[~existing["Model"].isin(NEW_MODEL_NAMES)]
        combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
    else:
        combined = pd.DataFrame(new_rows)
    combined = combined[CSV_COLUMNS]
    combined.to_csv(csv_path, index=False)
    return combined


def main() -> None:
    set_global_seed(RANDOM_STATE)

    train_df = pd.read_csv(PROCESSED_DIR / "nhanes_train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "nhanes_test.csv")
    hcv_df = pd.read_csv(PROCESSED_DIR / "uci_hcv_external.csv")
    ilpd_df = pd.read_csv(PROCESSED_DIR / "ilpd_external.csv")

    print("=== Training Calibrated CatBoost (5-Fold CV) ===")
    cb_models, cb_oof = train_calibrated_catboost(train_df)

    print("\n=== Training Hybrid Quantum-Classical NN (5-Fold CV + Calibration) ===")
    eval_dfs = {
        "nhanes_test": test_df,
        "uci_hcv_external": hcv_df,
        "ilpd_external": ilpd_df,
    }
    hqnn_oof, hqnn_eval_probs = train_and_calibrate_hqnn(train_df, eval_dfs)

    # Tune F1-optimal thresholds strictly on nhanes_train.csv OOF probabilities
    cb_taus: dict[str, float] = {}
    hqnn_taus: dict[str, float] = {}
    print("\n=== OOF F1-Optimal Thresholds (nhanes_train.csv) ===")
    for d, target in enumerate(TARGETS):
        y_tr = train_df[target].to_numpy(dtype=int)
        cb_taus[target] = tune_f1_threshold(y_tr, cb_oof[target])
        hqnn_taus[target] = tune_f1_threshold(y_tr, hqnn_oof[:, d])
        print(
            f"  {target:<17s} | CatBoost tau*={cb_taus[target]:.2f} | Hybrid QNN tau*={hqnn_taus[target]:.2f}"
        )

    # Build per-disease rows to append
    fib_new: list[dict[str, object]] = []
    masld_new: list[dict[str, object]] = []
    vir_new: list[dict[str, object]] = []

    # CatBoost rows
    for ds_name, df_ev in [("nhanes_test", test_df), ("uci_hcv_external", hcv_df)]:
        p_fib = cb_models["target_fibrosis"].predict_proba(df_ev[RAW_FEATURES])[:, 1]
        fib_new.append(
            evaluate_binary("CatBoost raw", ds_name, df_ev["target_fibrosis"], p_fib, cb_taus["target_fibrosis"])
        )
        p_vir = cb_models["target_viral_hep"].predict_proba(df_ev[RAW_FEATURES])[:, 1]
        vir_new.append(
            evaluate_binary("CatBoost raw", ds_name, df_ev["target_viral_hep"], p_vir, cb_taus["target_viral_hep"])
        )

    p_masld_cb = cb_models["target_masld"].predict_proba(test_df[RAW_FEATURES])[:, 1]
    masld_new.append(
        evaluate_binary("CatBoost raw", "nhanes_test", test_df["target_masld"], p_masld_cb, cb_taus["target_masld"])
    )

    # Hybrid QNN rows
    for ds_name, df_ev in [("nhanes_test", test_df), ("uci_hcv_external", hcv_df)]:
        fib_new.append(
            evaluate_binary(
                "Hybrid QNN raw",
                ds_name,
                df_ev["target_fibrosis"],
                hqnn_eval_probs[ds_name][:, 0],
                hqnn_taus["target_fibrosis"],
            )
        )
        vir_new.append(
            evaluate_binary(
                "Hybrid QNN raw",
                ds_name,
                df_ev["target_viral_hep"],
                hqnn_eval_probs[ds_name][:, 2],
                hqnn_taus["target_viral_hep"],
            )
        )

    masld_new.append(
        evaluate_binary(
            "Hybrid QNN raw",
            "nhanes_test",
            test_df["target_masld"],
            hqnn_eval_probs["nhanes_test"][:, 1],
            hqnn_taus["target_masld"],
        )
    )

    fib_all = append_idempotent(RESULTS_DIR / "fibrosis_metrics.csv", fib_new)
    masld_all = append_idempotent(RESULTS_DIR / "masld_metrics.csv", masld_new)
    vir_all = append_idempotent(RESULTS_DIR / "viral_hep_metrics.csv", vir_new)

    # ILPD Any-Liver screening evaluation for CatBoost and Hybrid QNN
    y_ilpd = ilpd_df["target_any_liver"].to_numpy(dtype=int)
    ilpd_rows = []

    cb_ilpd_probs = np.column_stack(
        [cb_models[t].predict_proba(ilpd_df[RAW_FEATURES])[:, 1] for t in TARGETS]
    )
    cb_ilpd_max = cb_ilpd_probs.max(axis=1)
    cb_ilpd_pred = (
        (cb_ilpd_probs[:, 0] >= cb_taus["target_fibrosis"])
        | (cb_ilpd_probs[:, 1] >= cb_taus["target_masld"])
        | (cb_ilpd_probs[:, 2] >= cb_taus["target_viral_hep"])
    ).astype(int)
    ilpd_rows.append(
        {
            "Model": "CatBoost max-head (raw)",
            "Dataset": "ilpd_external",
            "Threshold": round(min(cb_taus.values()), 4),
            "Precision": float(precision_score(y_ilpd, cb_ilpd_pred, average="binary", pos_label=1, zero_division=0)),
            "Recall": float(recall_score(y_ilpd, cb_ilpd_pred, average="binary", pos_label=1, zero_division=0)),
            "F1": float(f1_score(y_ilpd, cb_ilpd_pred, average="binary", pos_label=1, zero_division=0)),
            "F2": float(fbeta_score(y_ilpd, cb_ilpd_pred, beta=2, average="binary", pos_label=1, zero_division=0)),
            "AUROC": float(roc_auc_score(y_ilpd, cb_ilpd_max)),
            "PR_AUC": float(average_precision_score(y_ilpd, cb_ilpd_max)),
            "Positives": int(y_ilpd.sum()),
        }
    )

    hqnn_ilpd_probs = hqnn_eval_probs["ilpd_external"]
    hqnn_ilpd_max = hqnn_ilpd_probs.max(axis=1)
    hqnn_ilpd_pred = (
        (hqnn_ilpd_probs[:, 0] >= hqnn_taus["target_fibrosis"])
        | (hqnn_ilpd_probs[:, 1] >= hqnn_taus["target_masld"])
        | (hqnn_ilpd_probs[:, 2] >= hqnn_taus["target_viral_hep"])
    ).astype(int)
    ilpd_rows.append(
        {
            "Model": "Hybrid QNN max-head (raw)",
            "Dataset": "ilpd_external",
            "Threshold": round(min(hqnn_taus.values()), 4),
            "Precision": float(precision_score(y_ilpd, hqnn_ilpd_pred, average="binary", pos_label=1, zero_division=0)),
            "Recall": float(recall_score(y_ilpd, hqnn_ilpd_pred, average="binary", pos_label=1, zero_division=0)),
            "F1": float(f1_score(y_ilpd, hqnn_ilpd_pred, average="binary", pos_label=1, zero_division=0)),
            "F2": float(fbeta_score(y_ilpd, hqnn_ilpd_pred, beta=2, average="binary", pos_label=1, zero_division=0)),
            "AUROC": float(roc_auc_score(y_ilpd, hqnn_ilpd_max)),
            "PR_AUC": float(average_precision_score(y_ilpd, hqnn_ilpd_max)),
            "Positives": int(y_ilpd.sum()),
        }
    )
    ilpd_df_metrics = pd.DataFrame(ilpd_rows, columns=CSV_COLUMNS)

    # Print side-by-side comparison tables
    sections = [
        ("FIBROSIS COMPARISON (results/fibrosis_metrics.csv)", fib_all),
        ("MASLD COMPARISON (results/masld_metrics.csv)", masld_all),
        ("VIRAL HEPATITIS COMPARISON (results/viral_hep_metrics.csv)", vir_all),
        ("ILPD EXTERNAL ANY-LIVER SCREENING (ilpd_external.csv)", ilpd_df_metrics),
    ]
    out_blocks = []
    for title, df_sec in sections:
        block = f"\n=== {title} ===\n" + df_sec.to_string(
            index=False, float_format=lambda x: f"{x:.4f}"
        )
        out_blocks.append(block)
    full_text = "\n".join(out_blocks)
    (RESULTS_DIR / "all_models_comparison.txt").write_text(full_text.strip() + "\n", encoding="utf-8")
    print(full_text)


if __name__ == "__main__":
    main()
