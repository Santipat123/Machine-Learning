from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from load_data import CSV_DIR
from preprocess import TEST_FILE

PLOT_DIR = Path(CSV_DIR).parent / "result_plot"
MODEL_DIR = Path(CSV_DIR).parent / "model"


def eval_row(name, model, X_test, y_test):
    pred = model.predict(X_test)
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, average="macro", zero_division=0),
        "recall": recall_score(y_test, pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, pred, average="macro", zero_division=0),
        "depth": model.get_depth(),
        "leaves": model.get_n_leaves(),
    }, pred


def main():
    PLOT_DIR.mkdir(exist_ok=True)
    test_df = pd.read_csv(TEST_FILE)
    X_test, y_test = test_df.drop(columns=["target"]), test_df["target"]

    base = joblib.load(MODEL_DIR / "dt_base.pkl")
    best = joblib.load(MODEL_DIR / "dt_best.pkl")
    le = joblib.load(MODEL_DIR / "label_encoder.pkl")

    row_base, _ = eval_row("baseline", base, X_test, y_test)
    row_best, pred_best = eval_row("tuned", best, X_test, y_test)

    comp = pd.DataFrame([row_base, row_best])
    comp.to_csv(Path(CSV_DIR) / "06_model_comparison.csv", index=False)

    rep = classification_report(
        y_test, pred_best, target_names=le.classes_, output_dict=True, zero_division=0
    )
    pd.DataFrame(rep).transpose().to_csv(Path(CSV_DIR) / "06_per_class_tuned.csv")

    cm = confusion_matrix(y_test, pred_best)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title("Confusion Matrix (Tuned)")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "06_confusion_matrix_tuned.png", dpi=120)
    plt.close()

    comp.set_index("model")[["accuracy", "precision", "recall", "f1_macro"]].plot(kind="bar", figsize=(7, 4))
    plt.ylim(0, 1)
    plt.title("Baseline vs Tuned")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "06_compare_models.png", dpi=120)
    plt.close()

    print(comp.to_string(index=False))


if __name__ == "__main__":
    main()
