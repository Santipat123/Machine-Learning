import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from load_data import BASE_DIR, load_data
from preprocess import detect_target_column

PLOT_DIR = Path(BASE_DIR) / "result_plot"


def save_fig(name: str):
    path = PLOT_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print("Saved :", path)


def main():
    os.makedirs(PLOT_DIR, exist_ok=True)
    df = load_data()
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")]
    target = detect_target_column(df)

    if target is not None:
        vc = df[target].dropna().astype(str).value_counts()
        if len(vc) > 0:
            plt.figure(figsize=(7, 4))
            vc.plot(kind="bar", color="steelblue")
            plt.title(f"Class distribution ({target})")
            plt.ylabel("Count")
            save_fig("02_class_distribution.png")

    num_cols = df.select_dtypes(include="number").columns[:9]
    if len(num_cols) > 0:
        df[num_cols].hist(bins=30, figsize=(12, 8), edgecolor="black")
        plt.suptitle("Histogram of numeric EEG features")
        save_fig("02_histogram.png")

    corr_cols = list(num_cols[:12])
    if len(corr_cols) >= 2:
        plt.figure(figsize=(9, 7))
        sns.heatmap(df[corr_cols].corr(), cmap="coolwarm", vmin=-1, vmax=1)
        plt.title("Correlation heatmap (subset)")
        save_fig("02_correlation.png")


if __name__ == "__main__":
    main()