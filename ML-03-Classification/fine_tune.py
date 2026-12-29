from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

from load_data import CSV_DIR
from preprocess import TRAIN_FILE

PLOT_DIR = Path(CSV_DIR).parent / "result_plot"
MODEL_DIR = Path(CSV_DIR).parent / "model"


def main():
    PLOT_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    train_df = pd.read_csv(TRAIN_FILE)
    X_train, y_train = train_df.drop(columns=["target"]), train_df["target"]

    param_grid = {
        "criterion": ["gini", "entropy"],
        "max_depth": [4, 6, 8, 10, 12, 15, 20, None],
        "min_samples_leaf": [1, 5, 10, 20],
        "min_samples_split": [2, 10, 20],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid=param_grid,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    results = pd.DataFrame(grid.cv_results_)
    results.to_csv(Path(CSV_DIR) / "05_grid_results.csv", index=False)
    joblib.dump(grid.best_estimator_, MODEL_DIR / "dt_best.pkl")

    imp = pd.Series(grid.best_estimator_.feature_importances_, index=X_train.columns)
    top_imp = imp.sort_values(ascending=False).head(10)
    plt.figure(figsize=(8, 4))
    top_imp.iloc[::-1].plot(kind="barh")
    plt.title("Top 10 Feature Importance (Tuned)")
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "05_best_feature_importance.png", dpi=120)
    plt.close()

    depth_df = (
        results.assign(depth=results["param_max_depth"].fillna(-1))
        .groupby("depth")["mean_test_score"]
        .max()
    )
    plt.figure(figsize=(8, 4))
    depth_df.plot(marker="o")
    plt.title("CV Accuracy vs max_depth (-1 = None)")
    plt.xlabel("max_depth")
    plt.ylabel("Mean CV Accuracy")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "05_depth_curve.png", dpi=120)
    plt.close()

    print("Best params :", grid.best_params_)
    print(f"Best CV acc : {grid.best_score_:.4f}")


if __name__ == "__main__":
    main()
