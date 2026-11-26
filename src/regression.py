"""Phase 4 normal-flow destination-byte regression and residual detection."""
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import (f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits

from .unsw import SEED, groups, save_json

# These are source-side or contextual predictors available without observing
# destination bytes. In particular, dbytes, dpkts, dload and dmean are absent.
REGRESSION_FEATURES = ('dur proto service state spkts sbytes sttl sload sloss '
                       'sinpkt sjit swin stcpb smean ct_srv_src ct_state_ttl '
                       'ct_src_ltm ct_srv_dst is_ftp_login ct_ftp_cmd '
                       'ct_flw_http_mthd is_sm_ips_ports').split()
REGRESSION_CATEGORICAL = ['proto', 'service', 'state']
REGRESSION_NUMERIC = [c for c in REGRESSION_FEATURES if c not in REGRESSION_CATEGORICAL]
POLYNOMIAL_NUMERIC = ['spkts', 'sbytes', 'sttl', 'sload', 'sloss', 'sinpkt',
                      'sjit', 'swin', 'stcpb', 'smean']
OTHER_NUMERIC = [c for c in REGRESSION_NUMERIC if c not in POLYNOMIAL_NUMERIC]
NAMES = ('linear', 'ridge', 'lasso', 'polynomial')


def regression_features(df):
    return df.loc[:, REGRESSION_FEATURES].replace([np.inf, -np.inf], np.nan).copy()


def make_pipeline(name):
    if name not in NAMES:
        raise ValueError(f'Choose one of {NAMES}')
    basic_numeric = Pipeline([
        ('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('scale', StandardScaler()),
    ])
    categorical = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent', keep_empty_features=True)),
        ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    if name == 'polynomial':
        poly_numeric = Pipeline([
            ('impute', SimpleImputer(strategy='median', keep_empty_features=True)),
            ('polynomial', PolynomialFeatures(degree=2, include_bias=False)),
            ('scale', StandardScaler()),
        ])
        pre = ColumnTransformer([
            ('polynomial_numeric', poly_numeric, POLYNOMIAL_NUMERIC),
            ('other_numeric', basic_numeric, OTHER_NUMERIC),
            ('categorical', categorical, REGRESSION_CATEGORICAL),
        ], sparse_threshold=0)
        model = Ridge()
    else:
        pre = ColumnTransformer([
            ('numeric', basic_numeric, REGRESSION_NUMERIC),
            ('categorical', categorical, REGRESSION_CATEGORICAL),
        ], sparse_threshold=0)
        model = {'linear': LinearRegression(), 'ridge': Ridge(),
                 'lasso': Lasso(max_iter=5000, tol=1e-3, random_state=SEED)}[name]
    return Pipeline([('preprocess', pre), ('model', model)])


def _grid(name):
    return {'linear': {}, 'ridge': {'model__alpha': [1.0, 10.0]},
            'lasso': {'model__alpha': [0.01, 0.1]},
            'polynomial': {'model__alpha': [1.0, 10.0]}}[name]


def tune_regression(train, output, mode='development'):
    """Tune using normal official training rows only, grouped by predictors.

    Regress log(1 + dbytes) to limit the influence of extremely large flows.
    Development uses the first 5,000 sampled normal rows; final uses all.
    """
    if mode not in ('development', 'final'):
        raise ValueError('mode must be development or final')
    out = Path(output) / mode
    out.mkdir(parents=True, exist_ok=True)
    normal = train.loc[train.label.eq(0)]
    if mode == 'development' and len(normal) > 5000:
        normal = normal.sample(n=5000, random_state=SEED)
    X, y = regression_features(normal), np.log1p(normal.dbytes.astype(float))
    if not np.isfinite(y).all() or (normal.dbytes < 0).any():
        raise ValueError('Destination bytes must be finite and nonnegative')
    splitter = GroupKFold(n_splits=3)
    splits = list(splitter.split(X, y, groups(X)))
    for tr, va in splits:
        assert not set(groups(X.iloc[tr])) & set(groups(X.iloc[va]))
    # Train-only cap prevents exp overflow at inference without viewing test.
    byte_cap = float(max(1.0, normal.dbytes.max() * 2))
    records = []
    for name in NAMES:
        print(f'{name}: {len(normal):,} normal training rows, 3 grouped folds', flush=True)
        search = GridSearchCV(make_pipeline(name), _grid(name), cv=splits,
                              scoring='neg_mean_absolute_error', refit=True,
                              n_jobs=1, error_score='raise')
        with threadpool_limits(limits=2):
            started = time.perf_counter()
            search.fit(X, y)
            seconds = time.perf_counter() - started
        i = search.best_index_
        fitted = search.best_estimator_
        residual = np.abs(np.log1p(normal.dbytes.to_numpy()) - fitted.predict(X))
        residual_threshold = float(np.quantile(residual, .99))
        record = dict(model=name, mode=mode, normal_training_rows=len(normal),
                      folds=3, best_parameters=search.best_params_,
                      cv_log_mae=float(-search.cv_results_['mean_test_score'][i]),
                      cv_log_mae_std=float(search.cv_results_['std_test_score'][i]),
                      search_and_refit_seconds=seconds, byte_cap=byte_cap,
                      residual_threshold_99pct_train=residual_threshold)
        joblib.dump(fitted, out / f'{name}.joblib')
        save_json(out / f'{name}.json', record)
        pd.DataFrame(search.cv_results_).to_csv(out / f'{name}_cv.csv', index=False)
        records.append(record)
        pd.DataFrame(records).to_csv(out / 'comparison_cv.csv', index=False)
    return pd.DataFrame(records).sort_values('cv_log_mae')


def evaluate_regression(test, model_folder, output):
    """One official-test pass after all four final regression choices are fixed."""
    folder, out = Path(model_folder) / 'final', Path(output)
    out.mkdir(parents=True, exist_ok=True)
    cv_table = pd.read_csv(folder / 'comparison_cv.csv')
    if set(cv_table.model) != set(NAMES) or set(cv_table['mode']) != {'final'}:
        raise ValueError('Complete all four final regression searches first')
    winner = cv_table.sort_values('cv_log_mae').iloc[0].model
    X = regression_features(test)
    y_attack = test.label.to_numpy()
    normal = y_attack == 0
    actual = test.dbytes.astype(float).to_numpy()
    if not np.isfinite(actual).all() or (actual < 0).any():
        raise ValueError('Destination bytes must be finite and nonnegative')
    records = []
    for name in NAMES:
        meta = json.loads((folder / f'{name}.json').read_text())
        model = joblib.load(folder / f'{name}.joblib')  # project-generated file only
        with threadpool_limits(limits=2):
            log_prediction = model.predict(X)
        clipped = np.clip(log_prediction, 0, np.log1p(meta['byte_cap']))
        predicted_bytes = np.expm1(clipped)
        residual = np.abs(np.log1p(actual) - log_prediction)
        anomaly_pred = (residual > meta['residual_threshold_99pct_train']).astype(int)
        record = {**meta, 'test_normal_rows': int(normal.sum()),
                  'normal_test_mae_bytes': float(mean_absolute_error(actual[normal], predicted_bytes[normal])),
                  'normal_test_rmse_bytes': float(np.sqrt(mean_squared_error(actual[normal], predicted_bytes[normal]))),
                  'normal_test_r2_bytes': float(r2_score(actual[normal], predicted_bytes[normal])),
                  'normal_test_mae_log': float(mean_absolute_error(np.log1p(actual[normal]), log_prediction[normal])),
                  'residual_attack_precision': float(precision_score(y_attack, anomaly_pred, zero_division=0)),
                  'residual_attack_recall': float(recall_score(y_attack, anomaly_pred, zero_division=0)),
                  'residual_attack_f1': float(f1_score(y_attack, anomaly_pred, zero_division=0)),
                  'selected_by_training_cv': name == winner}
        records.append(record)
        pd.DataFrame({'row_position': np.arange(len(test)), 'truth_attack': y_attack,
                      'actual_dbytes': actual, 'predicted_dbytes': predicted_bytes,
                      'log_residual': residual, 'anomaly_prediction': anomaly_pred}).to_csv(
                          out / f'{name}_predictions.csv', index=False)
        pd.DataFrame(records).to_csv(out / 'comparison_test.csv', index=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    table = pd.DataFrame(records)
    ax.bar(table.model, table.normal_test_mae_log)
    ax.set(ylabel='Mean absolute log(1 + bytes) error on normal test flows',
           title='Normal-flow destination-byte regression')
    fig.tight_layout()
    fig.savefig(out / 'normal_test_log_mae.png', dpi=160)
    plt.close(fig)
    return pd.DataFrame(records).sort_values('cv_log_mae')
