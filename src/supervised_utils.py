from __future__ import annotations

import os
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def ensure_results_dir(path: str = "results") -> None:
    os.makedirs(path, exist_ok=True)


def evaluate_classifier(model: Any, X_test, y_test, target_names) -> dict:
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_f1": f1_score(y_test, y_pred, average="macro"),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(
            y_test, y_pred, target_names=target_names
        ),
        "y_pred": y_pred,
    }
    return metrics


def save_confusion_matrix(y_test, y_pred, target_names, output_path: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, display_labels=target_names, ax=ax
    )
    plt.title("Confusion Matrix - Best Supervised Model")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_feature_scatter(df: pd.DataFrame, output_path: str) -> None:
    plt.figure(figsize=(6, 5))
    scatter = plt.scatter(
        df["petal length (cm)"],
        df["petal width (cm)"],
        c=df["target"],
    )
    plt.xlabel("Petal Length (cm)")
    plt.ylabel("Petal Width (cm)")
    plt.title("Iris Feature Scatter")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def make_summary_row(
    model_name: str,
    best_params: dict,
    cv_score: float,
    test_accuracy: float,
    test_macro_f1: float,
) -> dict:
    return {
        "Model": model_name,
        "Best Params": str(best_params),
        "CV Score": round(cv_score, 4),
        "Test Accuracy": round(test_accuracy, 4),
        "Test Macro F1": round(test_macro_f1, 4),
    }