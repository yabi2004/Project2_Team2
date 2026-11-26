"""UNSW-only fitting and frozen-model transfer to CIC-IDS2017."""
import hashlib
import json
import time
import zipfile
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, ConfusionMatrixDisplay,
                             precision_score, recall_score, f1_score, roc_auc_score,
                             RocCurveDisplay, classification_report)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

from .unsw import load_data, save_json, sha256

SEED = 42
FEATURES = ['duration_s', 'total_packets', 'total_bytes_proxy', 'packets_per_s', 'bytes_per_s_proxy']
VARIANTS = {
    'packet_duration_primary': ['duration_s', 'total_packets', 'packets_per_s'],
    'with_byte_proxies_sensitivity': FEATURES,
}
GRID = {'model__max_depth': [12, None], 'model__min_samples_leaf': [1, 5]}


def common_features(frame, dataset):
    """Use bidirectional totals; byte fields are explicitly approximate proxies."""
    if dataset == 'unsw':
        duration = pd.to_numeric(frame['dur'], errors='coerce')
        packets = frame['spkts'] + frame['dpkts']
        byte_total = frame['sbytes'] + frame['dbytes']
    elif dataset == 'cic':
        duration = pd.to_numeric(frame['Flow Duration'], errors='coerce') / 1_000_000
        packets = frame['Total Fwd Packets'] + frame['Total Backward Packets']
        byte_total = frame['Total Length of Fwd Packets'] + frame['Total Length of Bwd Packets']
    else:
        raise ValueError('dataset must be unsw or cic')
    out = pd.DataFrame({'duration_s': duration, 'total_packets': packets,
                        'total_bytes_proxy': byte_total}, index=frame.index, dtype=float)
    out = out.replace([np.inf, -np.inf], np.nan).mask(out < 0)
    denominator = out.duration_s.where(out.duration_s > 0)
    out['packets_per_s'] = out.total_packets / denominator
    out['bytes_per_s_proxy'] = out.total_bytes_proxy / denominator
    return out[FEATURES].replace([np.inf, -np.inf], np.nan)


def capped_indices(clean, indices, cap):
    """Match the existing CIC notebook's category-stratified capped partition."""
    if len(indices) <= cap:
        return np.asarray(indices)
    pieces = []
    for _, group in clean.loc[indices].groupby('Label'):
        count = max(1, int(np.floor(cap * len(group) / len(indices))))
        pieces.extend(group.sample(n=min(count, len(group)), random_state=SEED).index)
    remaining = np.setdiff1d(np.asarray(indices), np.asarray(pieces))
    extra = np.random.default_rng(SEED).choice(remaining, cap - len(pieces), replace=False)
    return np.concatenate([np.asarray(pieces), extra])


def prepare_cic(root):
    """Stream full features for original cleaning; retain only transfer inputs.

    Hashes use canonical float64 numeric values and serve as compact row keys.
    Match the existing cleaning totals and held-out label counts before using
    the sample. Sampling order, seed and category allocation match that notebook.
    """
    root = Path(root)
    archive = next((p for p in [root/'data/MachineLearningCSV.zip',
                                Path.home()/'Downloads/MachineLearningCSV.zip'] if p.is_file()), None)
    if archive is None:
        raise FileNotFoundError('Place MachineLearningCSV.zip in data/ or Downloads.')
    out = root/'results/cross_dataset'; out.mkdir(parents=True, exist_ok=True)
    cache = root/'data/cross_dataset'; cache.mkdir(parents=True, exist_ok=True)
    archive_hash = sha256(archive)
    manifest_path = out/'cic_sample_manifest.json'
    sample_path = cache/'cic_heldout_100000.csv.gz'
    if manifest_path.exists() and sample_path.exists():
        meta = json.loads(manifest_path.read_text())
        if (meta['archive_sha256'] == archive_hash and
                meta['sample_sha256'] == sha256(sample_path) and meta.get('protocol_version') == 1):
            return pd.read_csv(sample_path,float_precision='round_trip'), meta
    retained = []; inventory = []; invalid = 0; raw_rows = 0
    selected_columns = ['Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
                        'Total Length of Fwd Packets', 'Total Length of Bwd Packets']
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            if not item.filename.lower().endswith('.csv'):
                continue
            count = 0
            with z.open(item) as stream:
                for frame in pd.read_csv(stream, encoding='cp1252', low_memory=False, chunksize=100000):
                    frame.columns = frame.columns.str.strip()
                    if 'Fwd Header Length.1' in frame:
                        if not frame['Fwd Header Length'].equals(frame['Fwd Header Length.1']):
                            raise ValueError('Duplicated CIC header columns differ')
                        frame = frame.drop(columns='Fwd Header Length.1')
                    labels = frame.Label.str.strip().str.replace(
                        r'Web Attack.*? (Brute Force|XSS|Sql Injection)$', r'Web Attack - \1', regex=True)
                    numeric = frame.drop(columns='Label').apply(pd.to_numeric, errors='coerce').astype('float64')
                    numeric[numeric == 0] = 0.0
                    good = np.isfinite(numeric.to_numpy()).all(axis=1)
                    invalid += int((~good).sum()); raw_rows += len(frame); count += len(frame)
                    part = numeric.loc[good, selected_columns].copy()
                    part['Label'] = labels.loc[good]
                    part['source_file'] = Path(item.filename).name
                    part['source_row'] = frame.index[good].to_numpy()
                    part['predictor_hash'] = pd.util.hash_pandas_object(numeric.loc[good], index=False).to_numpy()
                    retained.append(part)
            inventory.append({'file':Path(item.filename).name,'bytes':item.file_size,'rows':count})
            print('Read',Path(item.filename).name,count,'rows',flush=True)
    clean = pd.concat(retained, ignore_index=True); del retained
    duplicated = clean.duplicated(subset=['predictor_hash','Label'])
    duplicate_count = int(duplicated.sum()); clean = clean.loc[~duplicated].copy()
    conflicting = clean.duplicated(subset='predictor_hash', keep=False)
    conflict_count = int(conflicting.sum()); clean = clean.loc[~conflicting].reset_index(drop=True)
    audit = dict(raw_rows=raw_rows, invalid_rows_removed=invalid,
                 exact_duplicates_removed_after_invalid=duplicate_count,
                 conflicting_label_rows_removed=conflict_count, clean_rows=len(clean))
    expected = pd.read_csv(root/'results/cleaning_audit.csv', index_col=0).iloc[:,0].astype(int).to_dict()
    if audit != expected:
        raise ValueError(f'CIC cleaning differs from original notebook: {audit} versus {expected}')
    train_idx, hold_idx = train_test_split(clean.index, test_size=.30, stratify=clean.Label, random_state=SEED)
    val_idx, test_idx = train_test_split(hold_idx, test_size=.50, stratify=clean.loc[hold_idx,'Label'], random_state=SEED)
    test_idx = capped_indices(clean, test_idx, 100000)
    if set(test_idx) & (set(train_idx) | set(val_idx)):
        raise AssertionError('CIC held-out rows overlap training or validation partitions')
    sample = clean.loc[test_idx].copy()
    sample.insert(0, 'clean_row', test_idx)
    expected_counts = pd.read_csv(root/'results/split_counts.csv', index_col=0)['test'].astype(int)
    counts = sample.Label.value_counts().reindex(expected_counts.index, fill_value=0)
    if not counts.equals(expected_counts):
        raise AssertionError('CIC held-out label counts do not match previous notebook')
    sample.to_csv(sample_path,index=False,compression='gzip')
    manifest = dict(protocol_version=1,archive_sha256=archive_hash,archive_bytes=archive.stat().st_size,
                    sample_sha256=sha256(sample_path),seed=SEED,rows=len(sample),
                    sampling='Original cleaned CIC 70/15/15 category-stratified split, held-out 15% capped at 100000 by category; same seed/order as CIC notebook.',
                    attack_counts=sample.Label.value_counts().to_dict(),cleaning=audit,files=inventory,
                    deduplication='Canonical float64 full-predictor pandas hashes; counts match original full-row cleaning. Hash collisions are theoretically possible.',
                    prior_exposure='This target sample was used in the earlier within-CIC benchmark. No target rows, labels or earlier scores select transfer settings.')
    save_json(manifest_path,manifest)
    sample[['clean_row','source_file','source_row','Label','predictor_hash']].to_csv(out/'cic_sample_positions.csv',index=False)
    return sample,manifest


def make_pipeline():
    return Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),
                     ('log',FunctionTransformer(np.log1p,feature_names_out='one-to-one')),
                     ('scale',StandardScaler()),
                     ('model',RandomForestClassifier(n_estimators=100,class_weight='balanced',
                                                      random_state=SEED,n_jobs=2))])


def tune_source(train, columns, output):
    """Accept source TRAINING only. Target outcomes cannot choose settings."""
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    X=common_features(train,'unsw')[columns]; y=train.label
    group_ids=pd.util.hash_pandas_object(X,index=False).to_numpy()
    splits=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED).split(X,y,group_ids))
    for tr,va in splits:
        assert not set(group_ids[tr]) & set(group_ids[va])
        assert y.iloc[tr].nunique()==y.iloc[va].nunique()==2
    search=GridSearchCV(make_pipeline(),GRID,scoring='f1',cv=splits,refit=False,n_jobs=1,error_score='raise')
    with threadpool_limits(limits=2):
        started=time.perf_counter(); search.fit(X,y); search_seconds=time.perf_counter()-started
        model=clone(search.estimator).set_params(**search.best_params_)
        started=time.perf_counter(); model.fit(X,y); fit_seconds=time.perf_counter()-started
    best=search.best_index_
    meta=dict(model='Random Forest',training_rows=len(X),cv_folds=3,
              features=columns,best_parameters=search.best_params_,
              cv_f1_mean=float(search.cv_results_['mean_test_score'][best]),
              cv_f1_std=float(search.cv_results_['std_test_score'][best]),
              search_seconds=search_seconds,training_seconds=fit_seconds,
              threshold=.5,selection='UNSW training grouped-CV F1 only',
              duplicate_predictor_rows=int(X.duplicated().sum()))
    pd.DataFrame(search.cv_results_).to_csv(output/'cv_results.csv',index=False)
    save_json(output/'model_selection.json',meta)
    joblib.dump(model,output/'fitted_model.joblib')
    return model,meta


def metric_values(y,pred,score):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(test_rows=len(y),precision=float(precision_score(y,pred,zero_division=0)),
                recall=float(recall_score(y,pred)),f1=float(f1_score(y,pred)),
                false_positive_rate=float(fp/(fp+tn)),roc_auc=float(roc_auc_score(y,score)),
                accuracy=float(accuracy_score(y,pred)),balanced_accuracy=float((tp/(tp+fn)+tn/(tn+fp))/2),
                attack_prevalence=float(np.mean(y)),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))


def evaluate_frozen(model,meta,train,test,cic,root,variant,output_base=None,figure_base=None):
    """No fit or threshold selection here; same model applied to both tests."""
    root=Path(root); out=(Path(output_base) if output_base is not None else root/'results/cross_dataset')/variant
    figs=Path(figure_base) if figure_base is not None else root/'figures/cross_dataset'; figs.mkdir(parents=True,exist_ok=True)
    source=common_features(train,'unsw')[meta['features']]
    source_hash=pd.util.hash_pandas_object(source,index=False).to_numpy()
    model_before=joblib.hash(model)
    rows=[]; predictions={}; shifts=[]
    datasets=[('UNSW official test',common_features(test,'unsw'),test.label.to_numpy(),test.attack_cat.to_numpy()),
              ('CIC held-out 100000',common_features(cic,'cic'),(cic.Label!='BENIGN').astype(int).to_numpy(),cic.Label.to_numpy())]
    for label,all_X,y,categories in datasets:
        X=all_X[meta['features']]
        with threadpool_limits(limits=2):
            score=model.predict_proba(X)[:,list(model.classes_).index(1)]
            pred=model.predict(X)
            batch=X.iloc[:10000]; model.predict(batch.iloc[:100])
            durations=[]
            for _ in range(3):
                started=time.perf_counter();model.predict(batch);durations.append(time.perf_counter()-started)
        values=metric_values(y,pred,score)
        observed=pd.util.hash_pandas_object(X,index=False).to_numpy()
        seen=np.isin(observed,source_hash)
        row=dict(variant=variant,dataset=label,**meta,**values,
                 prediction_seconds_per_10000=float(np.median(durations)*10000/len(batch)),
                 seen_source_feature_vectors=int(seen.sum()),unseen_rows=int((~seen).sum()),
                 unseen_f1=float(f1_score(y[~seen],pred[~seen],zero_division=0)) if (~seen).any() else None)
        rows.append(row)
        key='unsw' if label.startswith('UNSW') else 'cic'
        frame=pd.DataFrame({'row_position':np.arange(len(y)),'truth':y,'prediction':pred,'score':score,
                            'attack_category':categories,'seen_source_feature_vector':seen})
        frame.to_csv(out/f'{key}_predictions.csv.gz',index=False,compression='gzip')
        predictions[key]=(y,pred,score)
        per=[]
        for category in np.unique(categories):
            mask=categories==category
            per.append({'category':category,'rows':int(mask.sum()),
                        'attack_flag_rate':float(pred[mask].mean()),
                        'correct_binary_fraction':float((pred[mask]==y[mask]).mean())})
        pd.DataFrame(per).to_csv(out/f'{key}_by_category.csv',index=False)
        for col in meta['features']:
            lo,hi=source[col].min(),source[col].max()
            shifts.append(dict(dataset=label,feature=col,source_train_median=float(source[col].median()),
                               test_median=float(X[col].median()),missing_fraction=float(X[col].isna().mean()),
                               outside_source_range_fraction=float(((X[col]<lo)|(X[col]>hi)).mean())))
    assert model_before==joblib.hash(model),'Evaluation mutated the fitted model'
    pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False)
    pd.DataFrame(shifts).to_csv(out/'feature_shift.csv',index=False)
    delta={k:rows[0][k]-rows[1][k] for k in ['precision','recall','f1','roc_auc','balanced_accuracy']}
    delta['false_positive_rate_increase']=rows[1]['false_positive_rate']-rows[0]['false_positive_rate']
    delta['direction']='positive drop means UNSW metric exceeds CIC metric; FPR increase uses CIC minus UNSW'
    save_json(out/'performance_drop.json',delta)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,(key,(y,pred,score)) in zip(axes,predictions.items()):
        ConfusionMatrixDisplay.from_predictions(y,pred,labels=[0,1],display_labels=['Normal','Attack'],ax=ax,colorbar=False)
        ax.set_title(key.upper())
    fig.suptitle(variant.replace('_',' '));fig.tight_layout();fig.savefig(figs/f'{variant}_confusions.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5))
    for key,(y,pred,score) in predictions.items():RocCurveDisplay.from_predictions(y,score,name=key.upper(),ax=ax)
    ax.set_title('Frozen UNSW-trained Random Forest');fig.tight_layout();fig.savefig(figs/f'{variant}_roc.png',dpi=150);plt.close(fig)
    return rows,delta


def write_protocol(root):
    root=Path(root); out=root/'results/cross_dataset';out.mkdir(parents=True,exist_ok=True)
    save_json(out/'protocol.json',dict(seed=SEED,variants=VARIANTS,grid=GRID,trees=100,
               training='Full official UNSW train; 3 folds grouped by shared predictor vector',
               target='Same 100000-row held-out CIC sample as original within-CIC notebook',
               primary='packet_duration_primary',sensitivity='with_byte_proxies_sensitivity',
               byte_warning='CIC payload bytes are not established as equivalent to UNSW byte totals; byte variants are approximate only.',
               zero_duration='Duration retained as zero; undefined rates set missing and imputed from each source training fold.',
               fixed_before_target_evaluation=True))


def summarize(root,rows,drops):
    root=Path(root);out=root/'results/cross_dataset'
    table=pd.DataFrame(rows);table.to_csv(out/'comparison.csv',index=False)
    save_json(out/'performance_drops.json',drops)
    plot_comparison(root,table)
    return table


def plot_comparison(root,table):
    root=Path(root)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,metric in zip(axes,['f1','false_positive_rate']):
        table.pivot(index='variant',columns='dataset',values=metric).plot.bar(ax=ax,rot=0)
        ax.set_xticklabels(['Packet/duration','With byte proxies']);ax.set_ylim(0,1);ax.set_ylabel('F1' if metric=='f1' else 'False-positive rate');ax.set_xlabel('')
        ax.get_legend().remove()
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=2,frameon=False)
    fig.tight_layout(rect=[0,0,1,.90]);fig.savefig(root/'figures/cross_dataset/performance_comparison.png',dpi=150);plt.close(fig)


def run(root):
    root=Path(root); out=root/'results/cross_dataset';out.mkdir(parents=True,exist_ok=True)
    train,test,manifest=load_data(root)
    save_json(out/'unsw_manifest.json',manifest)
    write_protocol(root)
    # Complete BOTH source-only searches before loading/evaluating the CIC sample.
    fitted={}
    for variant,columns in VARIANTS.items():
        print('Tuning',variant,'on UNSW training only',flush=True)
        fitted[variant]=tune_source(train,columns,out/variant)
    cic,meta=prepare_cic(root)
    rows=[];drops={}
    for variant,(model,selection) in fitted.items():
        comparison,delta=evaluate_frozen(model,selection,train,test,cic,root,variant)
        rows.extend(comparison);drops[variant]=delta
        print(variant,json.dumps(delta),flush=True)
    table=summarize(root,rows,drops)
    print(table[['variant','dataset','f1','recall','false_positive_rate','roc_auc']].to_string(index=False),flush=True)
    return table


if __name__=='__main__':
    run(Path(__file__).resolve().parents[1])
