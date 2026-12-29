import os
from pathlib import Path
import kagglehub
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
CSV_DIR = BASE_DIR / "result_csv"
DATASET_HANDLE = "samnikolas/eeg-dataset"


def find_data_file(dataset_path: Path) -> Path:
    candidates = sorted(
        list(dataset_path.rglob("*.csv")) + list(dataset_path.rglob("*.parquet"))
    )
    if not candidates:
        raise FileNotFoundError(f"ไม่พบไฟล์ .csv หรือ .parquet ใน {dataset_path}")
    return candidates[0]


def load_data(dataset_handle: str = DATASET_HANDLE, file_path: Path | None = None) -> pd.DataFrame:
    if file_path is None:
        download_dir = Path(kagglehub.dataset_download(dataset_handle))
        file_path = find_data_file(download_dir)

    print("Loading data from :", file_path)
    df = pd.read_parquet(file_path) if file_path.suffix.lower() == ".parquet" else pd.read_csv(file_path, low_memory=False)
    print("Data shape :", df.shape)
    return df


def data_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "count": df.count(),
        "missing": df.isna().sum(),
        "missing_%": (df.isna().mean() * 100).round(3),
        "nunique": df.nunique(dropna=True),
    })
    num_cols = df.select_dtypes(include="number").columns
    summary["mean"] = df[num_cols].mean().round(4)
    summary["std"] = df[num_cols].std().round(4)
    summary["min"] = df[num_cols].min()
    summary["max"] = df[num_cols].max()
    return summary


def main():
    os.makedirs(CSV_DIR, exist_ok=True)
    df = load_data()
    print("Columns :", list(df.columns))

    summary = data_summary(df)
    summary.to_csv(CSV_DIR / "01_data_summary.csv")
    df.head(20).to_csv(CSV_DIR / "01_data_head.csv", index=False)
    print("Saved result_csv/01_data_summary.csv")


if __name__ == "__main__":
    main()
