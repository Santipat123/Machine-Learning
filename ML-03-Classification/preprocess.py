import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from load_data import CSV_DIR, DATASET_HANDLE, load_data

TEST_SIZE = 0.2
RANDOM_STATE = 42
TARGET_COL = None

TRAIN_FILE = Path(CSV_DIR) / "train_data.csv"
TEST_FILE = Path(CSV_DIR) / "test_data.csv"
MODEL_DIR = Path(CSV_DIR).parent / "model"


def detect_target_column(df: pd.DataFrame) -> str | None:
    if TARGET_COL and TARGET_COL in df.columns:
        return TARGET_COL
    for name in ["label", "Label", "target", "Target", "class", "Class", "emotion", "state"]:
        if name in df.columns:
            return name
    last_col = df.columns[-1]
    if not str(last_col).startswith("Unnamed:") and df[last_col].notna().sum() > 0:
        s = df[last_col].dropna()
        if s.dtype == object or s.nunique() <= 20:
            return last_col
    return None


def main():
    os.makedirs(CSV_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    df = load_data()
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")]

    target = detect_target_column(df)
    X = df.select_dtypes(include="number").copy()
    X = X.dropna(axis=1, how="all")
    X = X.fillna(X.median(numeric_only=True))

    if target is not None:
        print("Using target column :", target)
        y_raw = df[target].astype(str)
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y_raw), index=df.index, name="target")
    else:
        # กรณีไม่พบคอลัมน์ label ในไฟล์: ค้นหาไฟล์ label ใน cache ก่อน ถ้าไม่มีให้สร้าง pseudo-label (3 กลุ่ม) เพื่อทดสอบ pipeline
        cache_dir = Path(os.path.expanduser("~/.cache/kagglehub/datasets")) / DATASET_HANDLE / "versions"
        label_files = [p for p in cache_dir.rglob("*.csv") if p.name != "features_raw.csv"]
        if label_files:
            lbl_df = pd.read_csv(label_files[0])
            lbl_col = lbl_df.columns[-1]
            print(f"Using external label file: {label_files[0].name} ({lbl_col})")
            le = LabelEncoder()
            y = pd.Series(le.fit_transform(lbl_df[lbl_col].astype(str).iloc[: len(X)]), name="target")
        else:
            print("WARNING: No target column found -> generating 3-cluster pseudo-labels for pipeline verification.")
            km = KMeans(n_clusters=3, random_state=RANDOM_STATE, n_init=10)
            clusters = km.fit_predict(X)
            le = LabelEncoder()
            le.classes_ = np.array(["Cluster_0", "Cluster_1", "Cluster_2"])
            y = pd.Series(clusters, index=X.index, name="target")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    pd.concat([X_train, y_train], axis=1).to_csv(TRAIN_FILE, index=False)
    pd.concat([X_test, y_test], axis=1).to_csv(TEST_FILE, index=False)
    joblib.dump(le, MODEL_DIR / "label_encoder.pkl")

    class_count = pd.DataFrame({
        "class": le.classes_,
        "train": pd.Series(y_train).value_counts().sort_index().values,
        "test": pd.Series(y_test).value_counts().sort_index().values,
    })
    class_count.to_csv(Path(CSV_DIR) / "03_class_count.csv", index=False)
    print(f"Saved train={len(X_train)}, test={len(X_test)}, features={X.shape[1]}")


if __name__ == "__main__":
    main()