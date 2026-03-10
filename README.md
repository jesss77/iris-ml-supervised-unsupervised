# Iris ML Study: Supervised Classification and Unsupervised Clustering in scikit-learn

This project explores the Iris dataset with both supervised and unsupervised machine learning methods using Python and scikit-learn.

## Project Structure

- `notebooks/partA_supervised.ipynb` — supervised classification workflow
- `notebooks/partB_unsupervised.ipynb` — unsupervised clustering workflow
- `train_supervised.py` — script version of supervised experiments
- `train_unsupervised.py` — script version of unsupervised experiments
- `src/` — helper functions for plots and evaluation
- `results/` — saved figures

## Setup

Use Python 3.9+.

Install dependencies:

```bash
pip install -r requirements.txt
```

## How to Run

Run supervised experiments:

```bash
python train_supervised.py
```

Run unsupervised experiments:

```bash
python train_unsupervised.py
```

Open notebooks:

```bash
jupyter notebook
```

## Dataset

This project uses the built-in Iris dataset from scikit-learn. It contains 150 samples, 4 numerical features, and 3 species labels.

## What I Tried

For supervised learning, I compared K-Nearest Neighbors and Logistic Regression. I used stratified train/test splitting, feature scaling where needed, and GridSearchCV for hyperparameter tuning. Evaluation used accuracy, macro F1, classification report, and a confusion matrix.

For unsupervised learning, I standardized the data, reduced it to 2D with PCA, then applied KMeans and DBSCAN. I evaluated clusters with silhouette score and Calinski-Harabasz score, then compared them to the true species labels afterward using Adjusted Rand Index for insight only.

## Key Findings

In the supervised setting, both models performed strongly on Iris, but the most likely confusion remained between versicolor and virginica because these classes overlap more than setosa in feature space.

In the unsupervised setting, KMeans produced more coherent cluster structure than DBSCAN on this small dataset after PCA. This project highlights the difference between learning from labels and discovering structure without labels.

## Author

Jessy Karamaoun
