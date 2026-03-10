from __future__ import annotations

import os

import matplotlib.pyplot as plt


def ensure_results_dir(path: str = "results") -> None:
    os.makedirs(path, exist_ok=True)


def save_cluster_scatter(X2d, labels, title: str, output_path: str) -> None:
    plt.figure(figsize=(6, 5))
    plt.scatter(X2d[:, 0], X2d[:, 1], c=labels)
    plt.title(title)
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()