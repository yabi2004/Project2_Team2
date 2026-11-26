"""UNSW-NB15 loading, audit and fold-local preprocessing. No network downloads."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
SEED = 42
CATEGORICAL = ['proto', 'service', 'state']
FEATURES = "dur proto service state spkts dpkts sbytes dbytes rate sttl dttl sload dload sloss dloss sinpkt dinpkt sjit djit swin stcpb dtcpb dwin tcprtt synack ackdat smean dmean trans_depth response_body_len ct_srv_src ct_state_ttl ct_dst_ltm ct_src_dport_ltm ct_dst_sport_ltm ct_dst_src_ltm is_ftp_login ct_ftp_cmd ct_flw_http_mthd ct_src_ltm ct_srv_dst is_sm_ips_ports".split()
NUMERIC = [x for x in FEATURES if x not in CATEGORICAL]
CATEGORIES = {'Normal','Analysis','Backdoor','DoS','Exploits','Fuzzers','Generic','Reconnaissance','Shellcode','Worms'}
EXPECTED = {'training':175341, 'testing':82332}

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def load_one(path, role, strict=True):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    if df.columns.duplicated().any(): raise ValueError('Duplicate column names')
    required = set(FEATURES + ['id','label','attack_cat'])
    if set(df.columns) != required:
        raise ValueError(f'Unexpected schema. Missing: {required-set(df.columns)}; extra: {set(df.columns)-required}')
    if strict and len(df) != EXPECTED[role]:
        raise ValueError(f'{path.name}: {len(df):,} rows; assignment expects {EXPECTED[role]:,}. Check source/partition with instructor; do not silently swap files or resplit.')
    df['attack_cat'] = df['attack_cat'].astype('string').str.strip().replace({'Backdoors':'Backdoor'})
    if df[['label','attack_cat']].isna().any().any(): raise ValueError('Missing target')
    if not set(df.label.unique()) <= {0,1}: raise ValueError('label must be 0=normal, 1=attack')
    if not set(df.attack_cat) <= CATEGORIES: raise ValueError('Unknown attack categories')
    if not ((df.label == 0) == (df.attack_cat == 'Normal')).all(): raise ValueError('Targets disagree')
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors='raise')
    for c in CATEGORICAL:
        # '-' is a legitimate "no service" category, not a missing-value marker.
        df[c] = df[c].map(lambda v: str(v).strip() if pd.notna(v) else np.nan)
    return df

def load_data(root, strict=True):
    folder = Path(root)/'data/raw/unsw'
    paths = {r:folder/f'UNSW_NB15_{r}-set.csv' for r in EXPECTED}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing: raise FileNotFoundError('Download the official files first (data/README.md):\n'+'\n'.join(missing))
    train, test = [load_one(paths[r], r, strict) for r in EXPECTED]
    manifest = []
    for role, df in [('training',train),('testing',test)]:
        p = paths[role]
        manifest.append(dict(role=role,file=p.name,bytes=p.stat().st_size,rows=len(df),columns=len(df.columns),sha256=sha256(p),label_counts=df.label.value_counts().to_dict(),attack_counts=df.attack_cat.value_counts().to_dict()))
    return train, test, manifest

def features(df):
    # Explicit allowlist prevents IDs, either target, IP addresses and timestamps entering a model.
    return df.loc[:,FEATURES].replace([np.inf,-np.inf],np.nan).copy()

def groups(X):
    # Equal predictor vectors stay together even if their labels disagree.
    return pd.util.hash_pandas_object(X, index=False).to_numpy()

def preprocessor():
    numeric = Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())])
    categorical = Pipeline([('impute',SimpleImputer(strategy='most_frequent',keep_empty_features=True)),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False,dtype=np.float32))])
    # Dense output supports GaussianNB and histogram boosting; ~200 encoded columns is modest here.
    return ColumnTransformer([('numeric',numeric,NUMERIC),('categorical',categorical,CATEGORICAL)],remainder='drop',sparse_threshold=0)

def audit(train,test):
    a,b = features(train),features(test)
    ga,gb = groups(a),groups(b)
    return dict(training_duplicate_predictor_rows=int(a.duplicated().sum()),testing_duplicate_predictor_rows=int(b.duplicated().sum()),test_rows_with_predictors_seen_in_train=int(np.isin(gb,ga).sum()),training_missing_cells=int(a.isna().sum().sum()),testing_missing_cells=int(b.isna().sum().sum()),training_infinite_cells=int(np.isinf(train[NUMERIC]).sum().sum()),testing_infinite_cells=int(np.isinf(test[NUMERIC]).sum().sum()),dropped_columns=['id','label','attack_cat'],policy='Keep official partitions intact; group identical predictors within training CV; disclose train/test overlap, never delete official test rows.')

def development_split(train):
    X,y=features(train),train.label
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    tr,va=next(cv.split(X,y,groups(X)))
    assert not set(groups(X.iloc[tr])) & set(groups(X.iloc[va]))
    return tr,va

def save_json(path,obj):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    Path(path).write_text(json.dumps(obj,indent=2,default=str)+'\n')
