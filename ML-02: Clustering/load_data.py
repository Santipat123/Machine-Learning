import kagglehub

# Download latest version
path = kagglehub.dataset_download("shayanfazeli/heartbeat")

print("Path to dataset files:", path)
import pandas as pd


def load_dataset(csv_path: str, label_col=None, has_header: bool = False):
    header_arg = 0 if has_header else None
    df = pd.read_csv(csv_path, header=header_arg)

    if label_col is not None and label_col in df.columns:
        y = df[label_col]
        X = df.drop(columns=[label_col])
    else:
        y = None
        X = df
    return df, X, y