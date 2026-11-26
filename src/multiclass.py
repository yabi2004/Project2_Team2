"""UNSW Phase 3: train-only comparison of three imbalance treatments.

The same random-forest family and search grid are used throughout. Sampling,
imputation and encoding happen inside each cross-validation training fold.
"""
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, f1_score, ConfusionMatrixDisplay
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from threadpoolctl import threadpool_limits

from .unsw import CATEGORICAL, CATEGORIES, NUMERIC, SEED, features, groups, save_json

STRATEGIES = ('class_weight', 'undersampling', 'smotenc')
LABELS = ['Normal', 'Analysis', 'Backdoor', 'DoS', 'Exploits',
          'Fuzzers', 'Generic', 'Reconnaissance', 'Shellcode', 'Worms']


def _undersample_target(y):
    """Keep every rare-class row; cap each large class at 2,000 rows per fold."""
    counts = pd.Series(y).value_counts()
    return {key: min(int(value), 2000) for key, value in counts.items()}


def _smote_target(y):
    """Grow rare classes to 2,000 rows, without expanding large classes."""
    counts = pd.Series(y).value_counts()
    return {key: max(int(value), 2000) for key, value in counts.items()
            if int(value) < 2000}


def make_pipeline(strategy):
    if strategy not in STRATEGIES:
        raise ValueError(f'Choose one of {STRATEGIES}')
    # Ordinal codes are temporary: SMOTENC needs to know which fields are
    # categorical. They are one-hot encoded *after* resampling, so SMOTE never
    # interpolates artificial one-hot columns.
    before = ColumnTransformer([
        ('numeric', SimpleImputer(strategy='median', keep_empty_features=True), NUMERIC),
        ('categorical', Pipeline([
            ('impute', SimpleImputer(strategy='most_frequent', keep_empty_features=True)),
            ('ordinal', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)),
        ]), CATEGORICAL),
    ], sparse_threshold=0)
    cat_positions = list(range(len(NUMERIC), len(NUMERIC) + len(CATEGORICAL)))
    after = ColumnTransformer([
        ('numeric', 'passthrough', list(range(len(NUMERIC)))),
        ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_positions),
    ], sparse_threshold=0)
    if strategy == 'undersampling':
        sampler = RandomUnderSampler(sampling_strategy=_undersample_target, random_state=SEED)
    elif strategy == 'smotenc':
        sampler = SMOTENC(categorical_features=cat_positions,
                          sampling_strategy=_smote_target, k_neighbors=1,
                          random_state=SEED)
    else:
        sampler = 'passthrough'
    forest = RandomForestClassifier(n_estimators=60, n_jobs=1, random_state=SEED,
                                    class_weight='balanced' if strategy == 'class_weight' else None)
    return Pipeline([('before', before), ('sample', sampler),
                     ('after', after), ('model', forest)])


def tune_multiclass(train, output, mode='development', folds=None):
    """Tune all strategies using only official training rows; never reads test.

    Development uses 15,000 stratified rows and 3 grouped folds. Final uses
    all 175,341 training rows and 5 grouped folds. Rare-class support is
    checked before fitting; no metrics are fabricated if a fold cannot work.
    """
    if mode not in ('development', 'final'):
        raise ValueError('mode must be development or final')
    folds = folds or (3 if mode == 'development' else 5)
    if folds < 2:
        raise ValueError('At least two folds required')
    out = Path(output) / mode
    out.mkdir(parents=True, exist_ok=True)
    positions = np.arange(len(train))
    if mode == 'development' and len(train) > 15000:
        positions, _ = train_test_split(positions, train_size=15000,
                                        stratify=train.attack_cat, random_state=SEED)
    X, y = features(train.iloc[positions]), train.attack_cat.iloc[positions]
    if set(y) != set(LABELS):
        raise ValueError('All ten attack categories must occur in training')
    cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=SEED)
    splits = list(cv.split(X, y, groups(X)))
    for tr, va in splits:
        if set(y.iloc[tr]) != set(LABELS) or set(y.iloc[va]) != set(LABELS):
            raise ValueError('A grouped fold is missing an attack category; increase development sample')
        if y.iloc[tr].value_counts().min() < 2:
            raise ValueError('SMOTENC needs at least two examples of every class in each training fold')
        assert not set(groups(X.iloc[tr])) & set(groups(X.iloc[va]))
    np.save(out / 'training_positions.npy', positions)
    records = []
    for strategy in STRATEGIES:
        print(f'{strategy}: {len(X):,} training rows, {folds} grouped folds', flush=True)
        search = GridSearchCV(make_pipeline(strategy),
                              {'model__min_samples_leaf': [1, 5]},
                              scoring='f1_macro', cv=splits, n_jobs=1,
                              refit=True, error_score='raise', return_train_score=False)
        with threadpool_limits(limits=2):
            started = time.perf_counter()
            search.fit(X, y)
            seconds = time.perf_counter() - started
        best = search.best_index_
        record = dict(strategy=strategy, mode=mode, training_rows=len(X),
                      folds=folds, best_parameters=search.best_params_,
                      cv_macro_f1_mean=float(search.cv_results_['mean_test_score'][best]),
                      cv_macro_f1_std=float(search.cv_results_['std_test_score'][best]),
                      search_and_refit_seconds=seconds)
        joblib.dump(search.best_estimator_, out / f'{strategy}.joblib')
        save_json(out / f'{strategy}.json', record)
        pd.DataFrame(search.cv_results_).to_csv(out / f'{strategy}_cv.csv', index=False)
        records.append(record)
        pd.DataFrame(records).to_csv(out / 'comparison_cv.csv', index=False)
    return pd.DataFrame(records).sort_values('cv_macro_f1_mean', ascending=False)


def evaluate_multiclass(train, test, model_folder, output):
    """One official-test pass after final CV choices are frozen."""
    folder, out = Path(model_folder) / 'final', Path(output)
    out.mkdir(parents=True, exist_ok=True)
    cv_table = pd.read_csv(folder / 'comparison_cv.csv')
    if set(cv_table.strategy) != set(STRATEGIES) or set(cv_table['mode']) != {'final'}:
        raise ValueError('Complete all three final training searches first')
    chosen = cv_table.sort_values('cv_macro_f1_mean', ascending=False).iloc[0].strategy
    X, y = features(test), test.attack_cat
    unseen = ~np.isin(groups(X), groups(features(train)))
    records, class_records = [], []
    for strategy in STRATEGIES:
        model = joblib.load(folder / f'{strategy}.joblib')  # project-generated artifacts only
        with threadpool_limits(limits=2):
            pred = model.predict(X)
        report = classification_report(y, pred, labels=LABELS, output_dict=True, zero_division=0)
        meta = json.loads((folder / f'{strategy}.json').read_text())
        records.append({**meta, 'test_rows': len(test),
                        'test_macro_precision': report['macro avg']['precision'],
                        'test_macro_recall': report['macro avg']['recall'],
                        'test_macro_f1': report['macro avg']['f1-score'],
                        'selected_by_training_cv': strategy == chosen,
                        'overlap_free_test_rows': int(unseen.sum()),
                        'overlap_free_macro_f1': f1_score(y[unseen], pred[unseen],
                                                          labels=LABELS, average='macro', zero_division=0)})
        for label in LABELS:
            class_records.append(dict(strategy=strategy, attack_cat=label,
                                      support=int(report[label]['support']),
                                      precision=report[label]['precision'],
                                      recall=report[label]['recall'],
                                      f1=report[label]['f1-score']))
        pd.DataFrame({'row_position': np.arange(len(test)), 'truth': y.to_numpy(),
                      'prediction': pred, 'seen_in_train': ~unseen}).to_csv(
                          out / f'{strategy}_predictions.csv', index=False)
        matrix = confusion_matrix(y, pred, labels=LABELS, normalize='true')
        fig, ax = plt.subplots(figsize=(11, 9))
        ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(
            ax=ax, xticks_rotation=45, values_format='.2f', colorbar=True)
        ax.set_title(f'{strategy}: official test, row-normalized confusion')
        fig.tight_layout()
        fig.savefig(out / f'{strategy}_confusion_normalized.png', dpi=160)
        plt.close(fig)
        pd.DataFrame(records).to_csv(out / 'comparison_test.csv', index=False)
        pd.DataFrame(class_records).to_csv(out / 'per_class_test.csv', index=False)
    per_class = pd.DataFrame(class_records)
    fig, ax = plt.subplots(figsize=(11, 5))
    for strategy in STRATEGIES:
        subset = per_class[per_class.strategy == strategy].set_index('attack_cat').reindex(LABELS)
        ax.plot(LABELS, subset.recall, marker='o', label=strategy)
    ax.set(ylabel='Recall on official test', ylim=(0, 1.05), title='Recall by attack category')
    ax.tick_params(axis='x', rotation=45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'per_class_recall.png', dpi=160)
    plt.close(fig)
    return pd.DataFrame(records).sort_values('cv_macro_f1_mean', ascending=False), per_class
