"""Preprocess NHANES 2017-2020, UCI HCV, and ILPD datasets into harmonized CSVs.

Outputs written to ``data/processed/``:
- ``nhanes_train.csv`` (80% stratified split on combined target tuple)
- ``nhanes_test.csv`` (20% stratified split on combined target tuple)
- ``uci_hcv_external.csv``
- ``ilpd_external.csv``
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
NHANES_DIR = DATA_DIR / "nhanes_2017_2020"
UCI_HCV_PATH = DATA_DIR / "external_uci_hcv" / "hcvdat0.csv"
ILPD_DIR = DATA_DIR / "external_ilpd"
PROCESSED_DIR = DATA_DIR / "processed"

RANDOM_STATE = 42
TEST_SIZE = 0.20

STANDARD_FEATURES = [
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

NHANES_BASELINE_COLS = ["FIB4", "APRI"]
NHANES_TARGET_COLS = ["target_fibrosis", "target_masld", "target_viral_hep"]

NHANES_TABLES = [
    "P_LUX.xpt",
    "P_BMX.xpt",
    "P_BIOPRO.xpt",
    "P_CBC.xpt",
    "P_GHB.xpt",
    "P_HEPBD.xpt",
    "P_HEPC.xpt",
    "P_ALQ.xpt",
    "P_DIQ.xpt",
]

NHANES_LABEL_AND_LEAKAGE_COLS = [
    "LUXSMED",
    "LUAXSTAT",
    "LUXCAPM",
    "LUARXNC",
    "LUARXND",
    "LUARXIN",
    "LUAPNME",
    "LUANMVGP",
    "LUANMTGP",
    "LUXSIQR",
    "LUXSIQRM",
    "LUXCPIQR",
    "LBXHBS",
    "LBDHBG",
    "LBXHBC",
    "LBDHD",
    "SSLBDHD",
    "LBXHCR",
    "LBDHCI",
    "LBXHCG",
]


def clean_sas_zeros(df: pd.DataFrame, tol: float = 1e-12) -> pd.DataFrame:
    """Replace SAS XPT mainframe near-zero float artifacts (~5.3976e-79) with 0.0."""
    df = df.copy()
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        mask = df[col].notna() & (df[col].abs() > 0) & (df[col].abs() < tol)
        if mask.any():
            df.loc[mask, col] = 0.0
    return df


def align_schema(
    df: pd.DataFrame,
    leading_cols: list[str],
    target_cols: list[str],
) -> pd.DataFrame:
    """Align DataFrame to ``leading_cols + STANDARD_FEATURES + target_cols``."""
    out = pd.DataFrame(index=df.index)
    for col in leading_cols:
        out[col] = df[col]
    for col in STANDARD_FEATURES:
        out[col] = df[col] if col in df.columns else np.nan
    for col in target_cols:
        out[col] = df[col]
    return out


def load_and_merge_nhanes(nhanes_dir: Path) -> pd.DataFrame:
    """Load NHANES 2017-2020 XPT files and left-join onto P_DEMO on SEQN."""
    merged = pd.read_sas(nhanes_dir / "P_DEMO.xpt")
    for filename in NHANES_TABLES:
        table = pd.read_sas(nhanes_dir / filename)
        merged = merged.merge(table, on="SEQN", how="left", validate="one_to_one")
    return clean_sas_zeros(merged)


def build_nhanes_cohort(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Filter NHANES cohort, create targets, compute baselines, and standardize columns."""
    df = raw_df[
        (raw_df["RIDAGEYR"] >= 18) & (raw_df["LUAXSTAT"] == 1)
    ].dropna(subset=["LBXSASSI", "LBXSATSI", "LBXPLTSI"]).copy()

    # Replace NHANES refused/don't-know sentinel codes before target & feature derivation.
    df["ALQ121"] = df["ALQ121"].replace({77.0: np.nan, 99.0: np.nan})
    df["ALQ130"] = df["ALQ130"].replace({777.0: np.nan, 999.0: np.nan})
    df["DIQ010"] = df["DIQ010"].replace({7.0: np.nan, 9.0: np.nan})

    # Targets
    df["target_fibrosis"] = (df["LUXSMED"] >= 8.0).astype(int)

    metabolic_risk = (
        (df["BMXBMI"] >= 25.0)
        | (df["LBXGH"] >= 5.7)
        | (df["DIQ010"] == 1.0)
        | (df["LBXSTR"] >= 150.0)
    )
    heavy_alcohol = df["ALQ121"].isin([1.0, 2.0, 3.0]) & (
        ((df["RIAGENDR"] == 1.0) & (df["ALQ130"] >= 3.0))
        | ((df["RIAGENDR"] == 2.0) & (df["ALQ130"] >= 2.0))
    )
    df["target_masld"] = (
        (df["LUXCAPM"] >= 285.0) & metabolic_risk & (~heavy_alcohol)
    ).astype(int)

    # P_HEPBD.xpt in NHANES 2017-2020 encodes HBsAg as LBDHBG (LBXHBS is not present).
    hbsag_col = "LBXHBS" if "LBXHBS" in df.columns else "LBDHBG"
    df["target_viral_hep"] = (
        (df[hbsag_col] == 1.0)
        | (df["LBXHCR"] == 1.0)
        | (df["LBDHCI"] == 1.0)
    ).astype(int)

    df = df.drop(columns=NHANES_LABEL_AND_LEAKAGE_COLS, errors="ignore")

    # Baseline clinical scores (ALB/AST/ALT/PLT units: U/L and 1000 cells/uL = 10^9/L).
    df["FIB4"] = (df["RIDAGEYR"] * df["LBXSASSI"]) / (
        df["LBXPLTSI"] * np.sqrt(df["LBXSATSI"])
    )
    df["APRI"] = ((df["LBXSASSI"] / 40.0) * 100.0) / df["LBXPLTSI"]

    # Standardize features & units
    df["SEQN"] = df["SEQN"].astype(int)
    df["is_male"] = (df["RIAGENDR"] == 1.0).astype(int)
    df["diabetes"] = df["DIQ010"].map({1.0: 1.0, 2.0: 0.0, 3.0: 0.0})

    rename_map = {
        "RIDAGEYR": "age",
        "LBXSASSI": "ast",
        "LBXSATSI": "alt",
        "LBXSAPSI": "alp",
        "LBXSGTSI": "ggt",
        "LBXSTB": "total_bilirubin",
        "LBXSAL": "albumin",
        "LBXSTP": "total_protein",
        "LBXPLTSI": "platelets",
        "BMXBMI": "bmi",
        "BMXWAIST": "waist",
        "LBXGH": "hba1c",
        "LBXSTR": "triglycerides",
        "ALQ121": "alc_freq",
        "ALQ130": "alc_drinks",
    }
    df = df.rename(columns=rename_map)

    return align_schema(
        df,
        leading_cols=["SEQN"] + NHANES_BASELINE_COLS,
        target_cols=NHANES_TARGET_COLS,
    )


def load_uci_hcv(path: Path) -> pd.DataFrame:
    """Load UCI HCV dataset, harmonize units (g/L->g/dL, umol/L->mg/dL), and map targets."""
    raw = pd.read_csv(path)
    df = pd.DataFrame(index=raw.index)
    df["age"] = raw["Age"]
    df["is_male"] = raw["Sex"].map({"m": 1, "f": 0}).astype(int)
    df["ast"] = raw["AST"]
    df["alt"] = raw["ALT"]
    df["alp"] = raw["ALP"]
    df["ggt"] = raw["GGT"]
    df["total_bilirubin"] = raw["BIL"] / 17.1
    df["albumin"] = raw["ALB"] / 10.0
    df["total_protein"] = raw["PROT"] / 10.0

    confirmed_hcv = ["1=Hepatitis", "2=Fibrosis", "3=Cirrhosis"]
    df["target_viral_hep"] = raw["Category"].isin(confirmed_hcv).astype(int)
    df["target_fibrosis"] = raw["Category"].isin(["2=Fibrosis", "3=Cirrhosis"]).astype(int)
    df["target_any_liver"] = df["target_viral_hep"]

    return align_schema(
        df,
        leading_cols=[],
        target_cols=["target_viral_hep", "target_fibrosis", "target_any_liver"],
    )


def resolve_ilpd_path(ilpd_dir: Path) -> Path:
    """Resolve ILPD CSV path, supporting both canonical and legacy filenames."""
    legacy_path = ilpd_dir / "Indian Liver Patient Dataset (ILPD).csv"
    actual_path = ilpd_dir / "ilpd.csv"
    if legacy_path.exists():
        return legacy_path
    return actual_path


def load_ilpd(path: Path) -> pd.DataFrame:
    """Load ILPD dataset with explicit column headers and harmonize sex/target."""
    ilpd_cols = [
        "age",
        "Gender",
        "total_bilirubin",
        "direct_bilirubin",
        "alp",
        "alt",
        "ast",
        "total_protein",
        "albumin",
        "ag_ratio",
        "Selector",
    ]
    raw = pd.read_csv(path, header=None, names=ilpd_cols)
    df = raw.copy()
    df["is_male"] = df["Gender"].map({"Male": 1, "Female": 0}).astype(int)
    df["target_any_liver"] = (df["Selector"] == 1).astype(int)

    return align_schema(
        df,
        leading_cols=[],
        target_cols=["target_any_liver"],
    )


def print_dataset_summary(name: str, df: pd.DataFrame) -> None:
    """Print row count, positive class percentages, and min/median/max stats."""
    print(f"\n{'=' * 72}")
    print(f"DATASET: {name} | Rows: {len(df)} | Columns: {len(df.columns)}")
    print(f"{'=' * 72}")

    target_cols = [c for c in df.columns if c.startswith("target_")]
    print("Targets (positive count / positive %):")
    for col in target_cols:
        pos_count = int(df[col].sum())
        pos_pct = 100.0 * df[col].mean()
        print(f"  - {col:<20s}: {pos_count:5d} / {len(df)} ({pos_pct:6.2f}%)")

    stat_cols = [c for c in NHANES_BASELINE_COLS + STANDARD_FEATURES if c in df.columns]
    rows = []
    for col in stat_cols:
        s = df[col].dropna()
        if s.empty:
            rows.append((col, 0, np.nan, np.nan, np.nan))
        else:
            rows.append((col, len(s), float(s.min()), float(s.median()), float(s.max())))

    stats_df = pd.DataFrame(rows, columns=["feature", "non_null", "min", "median", "max"])
    print("\nFeature & Baseline Unit Summary (min / median / max):")
    print(stats_df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    raw_nhanes = load_and_merge_nhanes(NHANES_DIR)
    nhanes_df = build_nhanes_cohort(raw_nhanes)

    strat_tuple = (
        nhanes_df["target_fibrosis"].astype(str)
        + "_"
        + nhanes_df["target_masld"].astype(str)
        + "_"
        + nhanes_df["target_viral_hep"].astype(str)
    )
    nhanes_train, nhanes_test = train_test_split(
        nhanes_df,
        test_size=TEST_SIZE,
        stratify=strat_tuple,
        random_state=RANDOM_STATE,
    )
    nhanes_train = nhanes_train.reset_index(drop=True)
    nhanes_test = nhanes_test.reset_index(drop=True)

    uci_hcv_df = load_uci_hcv(UCI_HCV_PATH)
    ilpd_df = load_ilpd(resolve_ilpd_path(ILPD_DIR))

    outputs = {
        "nhanes_train.csv": nhanes_train,
        "nhanes_test.csv": nhanes_test,
        "uci_hcv_external.csv": uci_hcv_df,
        "ilpd_external.csv": ilpd_df,
    }

    for filename, out_df in outputs.items():
        out_path = PROCESSED_DIR / filename
        out_df.to_csv(out_path, index=False)
        print(f"Saved {out_path} ({len(out_df)} rows, {len(out_df.columns)} cols)")

    print(f"\nRaw merged NHANES rows before filtering: {len(raw_nhanes)}")
    print(f"Filtered NHANES cohort rows: {len(nhanes_df)}")
    for filename, out_df in outputs.items():
        print_dataset_summary(filename, out_df)


if __name__ == "__main__":
    main()
