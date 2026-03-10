from __future__ import annotations

from sklearn.cluster import DBSCAN, KMeans
from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from src.unsupervised_utils import ensure_results_dir, save_cluster_scatter


def main() -> None:
    ensure_results_dir()

    data = load_iris(as_frame=True)
    X = data.data
    y_true = data.target

    X_std = StandardScaler().fit_transform(X)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_std)

    kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
    kmeans.fit(X_pca)
    km_labels = kmeans.labels_

    dbscan = DBSCAN(eps=0.6, min_samples=5)
    dbscan.fit(X_pca)
    db_labels = dbscan.labels_

    print("KMeans intrinsic metrics:")
    print("Silhouette:", round(silhouette_score(X_pca, km_labels), 4))
    print("Calinski-Harabasz:", round(calinski_harabasz_score(X_pca, km_labels), 4))
    print("ARI vs ground truth:", round(adjusted_rand_score(y_true, km_labels), 4))

    valid = db_labels != -1
    print("\nDBSCAN intrinsic metrics:")
    if valid.sum() > 1 and len(set(db_labels[valid])) > 1:
        print("Silhouette:", round(silhouette_score(X_pca[valid], db_labels[valid]), 4))
        print(
            "Calinski-Harabasz:",
            round(calinski_harabasz_score(X_pca[valid], db_labels[valid]), 4),
        )
    else:
        print("Silhouette: not available (insufficient non-noise clustered points)")
        print("Calinski-Harabasz: not available (insufficient cluster structure)")

    print("ARI vs ground truth:", round(adjusted_rand_score(y_true, db_labels), 4))

    save_cluster_scatter(
        X_pca,
        km_labels,
        "KMeans Clusters in PCA Space",
        "results/unsupervised_kmeans_pca.png",
    )
    save_cluster_scatter(
        X_pca,
        db_labels,
        "DBSCAN Clusters in PCA Space",
        "results/unsupervised_dbscan_pca.png",
    )
    save_cluster_scatter(
        X_pca,
        y_true,
        "True Species in PCA Space",
        "results/true_species_pca.png",
    )

    print("\nSaved plots:")
    print("- results/unsupervised_kmeans_pca.png")
    print("- results/unsupervised_dbscan_pca.png")
    print("- results/true_species_pca.png")


if __name__ == "__main__":
    main()
