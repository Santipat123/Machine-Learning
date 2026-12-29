from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier

from load_data import CSV_DIR
from preprocess import TEST_FILE, TRAIN_FILE

MODEL_DIR = Path(CSV_DIR).parent / "model"


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train, y_train = train_df.drop(columns=["target"]), train_df["target"]
    X_test, y_test = test_df.drop(columns=["target"]), test_df["target"]

    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_DIR / "dt_base.pkl")

    metrics = pd.DataFrame([{
        "model": "baseline",
        "train_acc": accuracy_score(y_train, model.predict(X_train)),
        "test_acc": accuracy_score(y_test, model.predict(X_test)),
        "test_f1_macro": f1_score(y_test, model.predict(X_test), average="macro", zero_division=0),
        "depth": model.get_depth(),
        "leaves": model.get_n_leaves(),
    }])
    metrics.to_csv(Path(CSV_DIR) / "04_baseline_metrics.csv", index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
