from __future__ import annotations

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.supervised_utils import (
    ensure_results_dir,
    evaluate_classifier,
    make_summary_row,
    save_confusion_matrix,
    save_feature_scatter,
)


def main() -> None:
    ensure_results_dir()

    data = load_iris(as_frame=True)
    X = data.data
    y = data.target

    df = X.copy()
    df["target"] = y

    print("Dataset shape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum())
    print("\nClass balance:\n", y.value_counts().sort_index())

    save_feature_scatter(df, "results/supervised_feature_scatter.png")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    grid_knn = GridSearchCV(
        estimator=KNeighborsClassifier(),
        param_grid={"n_neighbors": [1, 3, 5, 7, 9]},
        cv=5,
        scoring="f1_macro",
    )
    grid_knn.fit(X_train, y_train)
    best_knn = grid_knn.best_estimator_

    lr_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    grid_lr = GridSearchCV(
        estimator=lr_pipeline,
        param_grid={"clf__C": [0.01, 0.1, 1, 10, 100]},
        cv=5,
        scoring="f1_macro",
    )
    grid_lr.fit(X_train, y_train)
    best_lr = grid_lr.best_estimator_

    knn_metrics = evaluate_classifier(best_knn, X_test, y_test, data.target_names)
    lr_metrics = evaluate_classifier(best_lr, X_test, y_test, data.target_names)

    summary = pd.DataFrame(
        [
            make_summary_row(
                "KNN",
                grid_knn.best_params_,
                grid_knn.best_score_,
                knn_metrics["accuracy"],
                knn_metrics["macro_f1"],
            ),
            make_summary_row(
                "Logistic Regression",
                grid_lr.best_params_,
                grid_lr.best_score_,
                lr_metrics["accuracy"],
                lr_metrics["macro_f1"],
            ),
        ]
    )

    print("\nModel Summary:")
    print(summary.to_string(index=False))

    if lr_metrics["macro_f1"] >= knn_metrics["macro_f1"]:
        best_name = "Logistic Regression"
        best_metrics = lr_metrics
        best_model = best_lr
    else:
        best_name = "KNN"
        best_metrics = knn_metrics
        best_model = best_knn

    print(f"\nBest model selected: {best_name}")
    print(f"Accuracy: {best_metrics['accuracy']:.4f}")
    print(f"Macro F1: {best_metrics['macro_f1']:.4f}")
    print("\nClassification report:")
    print(best_metrics["classification_report"])

    save_confusion_matrix(
        y_test,
        best_metrics["y_pred"],
        data.target_names,
        "results/supervised_confusion_matrix.png",
    )

    print("\nSaved plots:")
    print("- results/supervised_feature_scatter.png")
    print("- results/supervised_confusion_matrix.png")


if __name__ == "__main__":
    main()
