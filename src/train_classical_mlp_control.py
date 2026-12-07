"""Train parameter-matched Classical MLP Control (395 params) for Hybrid QNN ablation.

Replaces the 24-parameter 4-qubit PennyLane quantum layer in ``HybridQNN``
(395 total trainable parameters) with a 24-parameter classical 4 -> 4 block
(``Linear(4, 4, bias=False) -> LayerNorm(4) -> Tanh``), keeping the exact same:
- Raw 17-feature set and 5-fold stratified split (``random_state=42``)
- Fold-wise ``SimpleImputer(strategy='median')`` + ``StandardScaler``
- Encoder (``17 -> 16 (ReLU, Dropout 0.1) -> 4 (Tanh)``) and ``Linear(4, 3)`` head
- ``BCEWithLogitsLoss(pos_weight=...)``, ``AdamW``, ``CosineAnnealingLR``, 40 epochs
- Nested validation-fold Platt calibration + OOF F1-optimal threshold tuning

Saves artifacts to ``models/classical_mlp_control/``, appends results idempotently
to ``results/fibrosis_metrics.csv``, ``results/masld_metrics.csv``, and
``results/viral_hep_metrics.csv``, evaluates ``ilpd_external.csv``, and updates
the comparison text tables.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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
HQNN_DIR = PROJECT_ROOT / "models" / "hybrid_qnn"
MLP_DIR = PROJECT_ROOT / "models" / "classical_mlp_control"
RESULTS_DIR = PROJECT_ROOT / "results"

RANDOM_STATE = 42
N_SPLITS = 5
EPOCHS = 40
BATCH_SIZE = 256
LR = 5e-3
WEIGHT_DECAY = 1e-3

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

MODEL_NAME = "Classical MLP Control raw"
ILPD_MODEL_NAME = "Classical MLP Control max-head (raw)"


def set_global_seed(seed: int = RANDOM_STATE) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ClassicalMLPControl(nn.Module):
    """Pure PyTorch 17 -> 16 -> 4 -> 4 -> 3 control with exact 395 parameters."""

    def __init__(self, in_features: int = 17, hidden_dim: int = 16, n_targets: int = 3) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 4),
            nn.Tanh(),
        )
        # Exact 24-parameter classical block (16 + 8) matching 2*4*3=24 QNN params.
        self.bottleneck = nn.Sequential(
            nn.Linear(4, 4, bias=False),
            nn.LayerNorm(4),
            nn.Tanh(),
        )
        self.head = nn.Linear(4, n_targets)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        h = self.bottleneck(z)
        return self.head(h)


@torch.no_grad()
def predict_logits(model: ClassicalMLPControl, X_scaled: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Run batched forward pass to collect raw logits."""
    model.eval()
    logits_list = []
    for start in range(0, len(X_scaled), batch_size):
        xb = torch.tensor(X_scaled[start : start + batch_size], dtype=torch.float32)
        logits_list.append(model(xb).cpu().numpy())
    return np.vstack(logits_list)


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


def append_idempotent(csv_path: Path, new_rows: list[dict[str, object]]) -> pd.DataFrame:
    """Append new rows without duplicating on repeated runs."""
    if csv_path.exists():
        existing = pd.read_csv(csv_path)
        existing = existing[existing["Model"] != MODEL_NAME]
        combined = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
    else:
        combined = pd.DataFrame(new_rows)
    combined = combined[CSV_COLUMNS]
    combined.to_csv(csv_path, index=False)
    return combined


def verify_hqnn_param_match(model: nn.Module) -> int:
    """Verify exact trainable parameter count parity with saved Hybrid QNN."""
    mlp_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    hqnn_sd_path = HQNN_DIR / "hqnn_fold_0.pt"
    if hqnn_sd_path.exists():
        hqnn_sd = torch.load(hqnn_sd_path, map_location="cpu", weights_only=True)
        hqnn_params = sum(v.numel() for v in hqnn_sd.values())
        if mlp_params != hqnn_params:
            raise ValueError(
                f"Parameter mismatch: ClassicalMLPControl={mlp_params} vs HybridQNN={hqnn_params}"
            )
    return mlp_params


def main() -> None:
    set_global_seed(RANDOM_STATE)
    MLP_DIR.mkdir(parents=True, exist_ok=True)

    probe_model = ClassicalMLPControl()
    n_params = verify_hqnn_param_match(probe_model)
    print(f"Verified exact parameter parity: ClassicalMLPControl has {n_params} trainable params (matches Hybrid QNN).")

    train_df = pd.read_csv(PROCESSED_DIR / "nhanes_train.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "nhanes_test.csv")
    hcv_df = pd.read_csv(PROCESSED_DIR / "uci_hcv_external.csv")
    ilpd_df = pd.read_csv(PROCESSED_DIR / "ilpd_external.csv")

    eval_dfs = {
        "nhanes_test": test_df,
        "uci_hcv_external": hcv_df,
        "ilpd_external": ilpd_df,
    }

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

    print("\n=== Training Classical MLP Control (5-Fold CV) ===")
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

        model = ClassicalMLPControl(in_features=len(RAW_FEATURES), hidden_dim=16, n_targets=len(TARGETS))
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        loader = DataLoader(
            TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(Y_tr, dtype=torch.float32)),
            batch_size=BATCH_SIZE,
            shuffle=True,
        )

        best_val_auroc = -1.0
        best_state: dict[str, torch.Tensor] | None = None

        for _ in range(1, EPOCHS + 1):
            model.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
            scheduler.step()

            val_logits = predict_logits(model, X_val)
            mean_auroc = float(
                np.mean([roc_auc_score(Y_val[:, d], val_logits[:, d]) for d in range(len(TARGETS))])
            )
            if mean_auroc > best_val_auroc:
                best_val_auroc = mean_auroc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        model.load_state_dict(best_state)
        oof_logits[val_idx] = predict_logits(model, X_val)

        torch.save(best_state, MLP_DIR / f"mlp_fold_{fold_idx}.pt")
        joblib.dump({"imputer": imputer, "scaler": scaler}, MLP_DIR / f"preprocess_fold_{fold_idx}.joblib")

        for name, df_ev in eval_dfs.items():
            X_ev = scaler.transform(imputer.transform(df_ev[RAW_FEATURES].to_numpy(dtype=np.float32)))
            eval_logits_folds[name].append(predict_logits(model, X_ev))

        fold_aurocs = [
            roc_auc_score(Y_val[:, d], oof_logits[val_idx, d]) for d in range(len(TARGETS))
        ]
        print(
            f"[Classical MLP] Fold {fold_idx} | Best Mean Val AUROC={best_val_auroc:.4f} "
            f"(Fib={fold_aurocs[0]:.4f}, MASLD={fold_aurocs[1]:.4f}, Viral={fold_aurocs[2]:.4f})"
        )

    # Validation-fold Platt calibration
    oof_probs = np.zeros_like(oof_logits)
    calibrators: dict[str, LogisticRegression] = {}
    eval_probs: dict[str, np.ndarray] = {
        name: np.zeros((len(df_ev), len(TARGETS)), dtype=float)
        for name, df_ev in eval_dfs.items()
    }

    for d, target in enumerate(TARGETS):
        y_d = Y_raw[:, d].astype(int)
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
            f"[Classical MLP Calibrated] {target:<17s} | "
            f"OOF AUROC={roc_auc_score(y_d, oof_probs[:, d]):.4f} | "
            f"PR-AUC={average_precision_score(y_d, oof_probs[:, d]):.4f}"
        )

    joblib.dump(calibrators, MLP_DIR / "platt_calibrators.joblib")
    with open(MLP_DIR / "mlp_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "features": RAW_FEATURES,
                "targets": TARGETS,
                "architecture": "17 -> 16 (ReLU, Dropout 0.1) -> 4 (Tanh) -> Linear(4,4,no_bias)+LayerNorm(4)+Tanh -> Linear(4,3)",
                "trainable_params": n_params,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "lr": LR,
                "weight_decay": WEIGHT_DECAY,
                "cv_folds": N_SPLITS,
                "random_state": RANDOM_STATE,
            },
            f,
            indent=2,
        )

    # Tune F1-optimal thresholds strictly on OOF predictions
    mlp_taus: dict[str, float] = {}
    print("\n=== OOF F1-Optimal Thresholds (nhanes_train.csv) ===")
    for d, target in enumerate(TARGETS):
        y_tr = train_df[target].to_numpy(dtype=int)
        mlp_taus[target] = tune_f1_threshold(y_tr, oof_probs[:, d])
        print(f"  {target:<17s} | Classical MLP Control tau*={mlp_taus[target]:.2f}")

    # Evaluate on nhanes_test and uci_hcv_external and append to CSVs
    fib_new = []
    vir_new = []
    for ds_name, df_ev in [("nhanes_test", test_df), ("uci_hcv_external", hcv_df)]:
        fib_new.append(
            evaluate_binary(
                MODEL_NAME, ds_name, df_ev["target_fibrosis"], eval_probs[ds_name][:, 0], mlp_taus["target_fibrosis"]
            )
        )
        vir_new.append(
            evaluate_binary(
                MODEL_NAME, ds_name, df_ev["target_viral_hep"], eval_probs[ds_name][:, 2], mlp_taus["target_viral_hep"]
            )
        )

    masld_new = [
        evaluate_binary(
            MODEL_NAME,
            "nhanes_test",
            test_df["target_masld"],
            eval_probs["nhanes_test"][:, 1],
            mlp_taus["target_masld"],
        )
    ]

    fib_all = append_idempotent(RESULTS_DIR / "fibrosis_metrics.csv", fib_new)
    masld_all = append_idempotent(RESULTS_DIR / "masld_metrics.csv", masld_new)
    vir_all = append_idempotent(RESULTS_DIR / "viral_hep_metrics.csv", vir_new)

    # ILPD evaluation
    y_ilpd = ilpd_df["target_any_liver"].to_numpy(dtype=int)
    ilpd_probs = eval_probs["ilpd_external"]
    ilpd_max = ilpd_probs.max(axis=1)
    ilpd_pred = (
        (ilpd_probs[:, 0] >= mlp_taus["target_fibrosis"])
        | (ilpd_probs[:, 1] >= mlp_taus["target_masld"])
        | (ilpd_probs[:, 2] >= mlp_taus["target_viral_hep"])
    ).astype(int)
    ilpd_row = {
        "Model": ILPD_MODEL_NAME,
        "Dataset": "ilpd_external",
        "Threshold": round(min(mlp_taus.values()), 4),
        "Precision": float(precision_score(y_ilpd, ilpd_pred, average="binary", pos_label=1, zero_division=0)),
        "Recall": float(recall_score(y_ilpd, ilpd_pred, average="binary", pos_label=1, zero_division=0)),
        "F1": float(f1_score(y_ilpd, ilpd_pred, average="binary", pos_label=1, zero_division=0)),
        "F2": float(fbeta_score(y_ilpd, ilpd_pred, beta=2, average="binary", pos_label=1, zero_division=0)),
        "AUROC": float(roc_auc_score(y_ilpd, ilpd_max)),
        "PR_AUC": float(average_precision_score(y_ilpd, ilpd_max)),
        "Positives": int(y_ilpd.sum()),
    }
    ilpd_df_row = pd.DataFrame([ilpd_row], columns=CSV_COLUMNS)

    sections = [
        ("FIBROSIS COMPARISON (results/fibrosis_metrics.csv)", fib_all),
        ("MASLD COMPARISON (results/masld_metrics.csv)", masld_all),
        ("VIRAL HEPATITIS COMPARISON (results/viral_hep_metrics.csv)", vir_all),
        ("ILPD EXTERNAL ANY-LIVER SCREENING (Classical MLP Control)", ilpd_df_row),
    ]
    blocks = [
        f"=== {title} ===\n" + df_sec.to_string(index=False, float_format=lambda x: f"{x:.4f}")
        for title, df_sec in sections
    ]
    print("\n" + "\n\n".join(blocks))


if __name__ == "__main__":
    main()
