"""Phase 4 PCA and normal-only k-Means anomaly detection for UNSW-NB15."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from .unsw import SEED, features, preprocessor, save_json


def train_unsupervised(train, output):
    """Fit both analyses on official training rows only; no test argument exists."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    X = features(train)
    pca_pre = preprocessor()
    with threadpool_limits(limits=2):
        encoded = pca_pre.fit_transform(X)
        pca = PCA(n_components=20, svd_solver='randomized', random_state=SEED)
        projected = pca.fit_transform(encoded)
    variance = pd.DataFrame({
        'components': [2, 10, 20],
        'cumulative_explained_variance': [float(pca.explained_variance_ratio_[:n].sum())
                                          for n in [2, 10, 20]],
    })
    variance.to_csv(out / 'pca_variance.csv', index=False)
    sample, _ = train_test_split(np.arange(len(train)), train_size=min(10000, len(train)-1),
                                 stratify=train.label, random_state=SEED)
    fig, ax = plt.subplots(figsize=(8, 6))
    for value, label, color in [(0, 'Normal', '#287f9e'), (1, 'Attack', '#e68a39')]:
        selected = sample[train.label.iloc[sample].to_numpy() == value]
        ax.scatter(projected[selected, 0], projected[selected, 1], s=5, alpha=.3,
                   label=label, color=color)
    ax.set(xlabel='Principal component 1', ylabel='Principal component 2',
           title='PCA of training flows (10,000-row stratified display sample)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'pca_training_2d.png', dpi=160)
    plt.close(fig)
    joblib.dump({'preprocess': pca_pre, 'pca': pca}, out / 'pca.joblib')

    # The normal-only preprocessing and centroids do not see attack or test rows.
    normal = train.loc[train.label.eq(0)]
    normal_pre = preprocessor()
    with threadpool_limits(limits=2):
        normal_encoded = normal_pre.fit_transform(features(normal))
        km = KMeans(n_clusters=8, n_init=5, max_iter=100, random_state=SEED)
        km.fit(normal_encoded)
        distances = km.transform(normal_encoded).min(axis=1)
    threshold = float(np.quantile(distances, .99))
    artifact = {'preprocess': normal_pre, 'kmeans': km, 'threshold': threshold}
    joblib.dump(artifact, out / 'normal_kmeans.joblib')
    summary = {'pca_training_rows': len(train), 'pca_encoded_features': int(encoded.shape[1]),
               'normal_training_rows': len(normal), 'kmeans_clusters': 8,
               'threshold_training_percentile': 99, 'threshold': threshold,
               'threshold_source': 'normal official training distances only',
               'test_evaluated': False}
    save_json(out / 'training_summary.json', summary)
    return variance, summary


def evaluate_unsupervised(test, output):
    """Score every official test row once with the frozen normal-only detector."""
    out = Path(output)
    artifact = joblib.load(out / 'normal_kmeans.joblib')  # project-generated file only
    X = features(test)
    with threadpool_limits(limits=2):
        encoded = artifact['preprocess'].transform(X)
        distances = artifact['kmeans'].transform(encoded).min(axis=1)
    pred = (distances > artifact['threshold']).astype(int)
    y = test.label.to_numpy()
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    summary = {'test_rows': len(test), 'precision': float(precision_score(y, pred, zero_division=0)),
               'recall': float(recall_score(y, pred, zero_division=0)),
               'f1': float(f1_score(y, pred, zero_division=0)),
               'false_positive_rate': float(fp / (fp + tn)),
               'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp),
               'threshold': artifact['threshold']}
    save_json(out / 'official_test_metrics.json', summary)
    pd.DataFrame({'row_position': np.arange(len(test)), 'truth': y,
                  'anomaly_prediction': pred, 'distance': distances}).to_csv(
                      out / 'official_test_predictions.csv', index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    limit = float(np.quantile(distances, .995))
    for value, label, color in [(0, 'Normal', '#287f9e'), (1, 'Attack', '#e68a39')]:
        ax.hist(distances[y == value], bins=60, range=(0, limit), histtype='step',
                density=True, label=label, color=color)
    ax.axvline(artifact['threshold'], color='black', linestyle='--', label='Training threshold')
    ax.set(xlabel='Distance to nearest normal-training centroid', ylabel='Density',
           title='Normal-only k-Means detector on official test flows')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'kmeans_test_distances.png', dpi=160)
    plt.close(fig)
    return summary
