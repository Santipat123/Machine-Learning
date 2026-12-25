import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def kmeans_numpy(X: np.ndarray, n_clusters: int = 4, max_iter: int = 100, random_state: int = 42):
    rng = np.random.default_rng(random_state)
    n_samples = X.shape[0]
    init_idx = rng.choice(n_samples, size=n_clusters, replace=False)
    centroids = X[init_idx].copy()
    labels = np.zeros(n_samples, dtype=int)

    for _ in range(max_iter):
        diff = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]
        dist_sq = np.sum(diff ** 2, axis=2)
        new_labels = np.argmin(dist_sq, axis=1)

        if np.array_equal(new_labels, labels):
            break
        labels = new_labels

        for k in range(n_clusters):
            mask = labels == k
            if np.any(mask):
                centroids[k] = X[mask].mean(axis=0)
            else:
                centroids[k] = X[rng.integers(0, n_samples)]

    inertia = float(np.sum((X - centroids[labels]) ** 2))
    return labels, centroids, inertia


def simple_silhouette(X: np.ndarray, labels: np.ndarray, sample_size: int = 2000, random_state: int = 42) -> float:
    rng = np.random.default_rng(random_state)
    n = len(X)
    if n > sample_size:
        idx = rng.choice(n, size=sample_size, replace=False)
        X_s = X[idx]
        lbl_s = labels[idx]
    else:
        X_s = X
        lbl_s = labels

    unique_lbls = np.unique(lbl_s)
    if len(unique_lbls) < 2:
        return 0.0

    scores = np.zeros(len(X_s), dtype=float)
    for i in range(len(X_s)):
        dists = np.linalg.norm(X_s - X_s[i], axis=1)
        same_mask = (lbl_s == lbl_s[i])
        same_mask[i] = False
        a_i = np.mean(dists[same_mask]) if np.any(same_mask) else 0.0

        b_i = np.inf
        for c in unique_lbls:
            if c != lbl_s[i]:
                other_mask = lbl_s == c
                if np.any(other_mask):
                    b_i = min(b_i, float(np.mean(dists[other_mask])))

        denom = max(a_i, b_i)
        scores[i] = (b_i - a_i) / denom if denom > 0 else 0.0

    return float(np.mean(scores))


def pca_2d_numpy(X: np.ndarray) -> np.ndarray:
    X_centered = X - np.mean(X, axis=0)
    cov = np.cov(X_centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    top2 = eigvecs[:, order[:2]]
    return X_centered @ top2


def run_pipeline(
    csv_path: str,
    label_col: int | str | None = None,
    has_header: bool = False,
    n_clusters: int = 4,
    results_dir: str = "results",
    figures_dir: str = "figures",
):
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    header_arg = 0 if has_header else None
    df = pd.read_csv(csv_path, header=header_arg)

    if label_col is not None and label_col in df.columns:
        y_true = df[label_col]
        X = df.drop(columns=[label_col])
    else:
        y_true = None
        X = df

    X_num = (
        X.replace(["?", "NA", "null", ""], np.nan)
        .apply(pd.to_numeric, errors="coerce")
        .dropna(axis=1, how="all")
        .dropna(how="any")
    )
    valid_idx = X_num.index

    data_mat = X_num.to_numpy(dtype=float)
    mean = np.mean(data_mat, axis=0)
    std = np.std(data_mat, axis=0)
    std[std == 0] = 1.0
    X_scaled = (data_mat - mean) / std

    clusters, _, inertia = kmeans_numpy(X_scaled, n_clusters=n_clusters, random_state=42)
    sil_approx = simple_silhouette(X_scaled, clusters, sample_size=2000, random_state=42)

    out_df = X_num.copy()
    out_df["cluster"] = clusters
    if y_true is not None:
        out_df["label"] = y_true.loc[valid_idx].values

    out_df.to_csv(os.path.join(results_dir, "clustered_data.csv"), index=False)
    out_df.groupby("cluster")[X_num.columns].mean().to_csv(
        os.path.join(results_dir, "cluster_means.csv")
    )

    with open(os.path.join(results_dir, "metrics.txt"), "w", encoding="utf-8") as f:
        f.write(f"n_clusters: {n_clusters}\n")
        f.write(f"inertia: {inertia:.4f}\n")
        f.write(f"silhouette_approx: {sil_approx:.4f}\n")

    if y_true is not None:
        ct = pd.crosstab(
            pd.Series(clusters, index=y_true.loc[valid_idx].index, name="cluster"),
            y_true.loc[valid_idx],
        )
        ct.to_csv(os.path.join(results_dir, "label_crosstab.csv"))

    coords = pca_2d_numpy(X_scaled)
    plt.figure(figsize=(8, 6))
    scatter = plt.scatter(coords[:, 0], coords[:, 1], c=clusters, cmap="tab10", alpha=0.6, s=12)
    plt.title(f"Heartbeat K-Means Clustering (K={n_clusters}, PCA 2D)")
    plt.xlabel("PC 1")
    plt.ylabel("PC 2")
    plt.colorbar(scatter, label="Cluster")
    plt.tight_layout()
    plt.savefig(os.path.join(figures_dir, "clusters_pca.png"), dpi=150)
    plt.close()

    print("รันเสร็จเรียบร้อย!")
    print(f" - inertia: {inertia:.4f}")
    print(f" - silhouette_approx: {sil_approx:.4f}")
    if y_true is not None:
        print("\nตารางเทียบ Cluster กับ Label:")
        print(ct)


if __name__ == "__main__":
    run_pipeline(
        csv_path="data/eeg_dataset.csv",
        label_col="arousal",
        has_header=True,
        n_clusters=4,
        results_dir="results_eeg",
        figures_dir="figures_eeg",
    )