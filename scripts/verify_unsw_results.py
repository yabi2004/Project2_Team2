"""Independently reconcile delivered outputs with the bundled UNSW partitions."""
import ast
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import nbformat
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report,
                             mean_absolute_error, mean_squared_error, r2_score)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.unsw import load_data, audit, features, groups, development_split
from src.multiclass import LABELS

checks = []
def check(name, condition):
    if not bool(condition):
        raise AssertionError(name)
    checks.append(name)
def close(name, actual, expected):
    check(name, np.isclose(actual, expected, rtol=1e-9, atol=1e-10))
def read(path):
    return json.loads((ROOT/path).read_text())

train, test, manifest = load_data(ROOT)
check('file hashes, sizes, labels and row counts match manifest',
      json.loads(json.dumps(manifest)) == read('results/unsw/phase1/manifest.json'))
check('duplicate, overlap and missing-value audit matches',
      audit(train,test) == read('results/unsw/phase1/quality_audit.json'))
for p in (ROOT/'src').glob('*.py'):
    ast.parse(p.read_text())
    checks.append('syntax: '+p.name)
n=nbformat.read(ROOT/'notebooks/Project2_UNSWNB15.ipynb',as_version=4)
nbformat.validate(n)
for c in n.cells:
    if c.cell_type=='code':
        ast.parse(c.source)
        check('notebook saved cell has no error',not any(o.output_type=='error' for o in c.get('outputs',[])))
for actual, name in zip(development_split(train),['development_positions','validation_positions']):
    check(name, np.array_equal(actual,np.load(ROOT/f'results/unsw/phase1/{name}.npy',allow_pickle=False)))

y=test.label.to_numpy()
unseen=~np.isin(groups(features(test)),groups(features(train)))
def predictions(path, truth=y, truth_column='truth'):
    p=pd.read_csv(ROOT/path)
    check(str(path)+' row positions',np.array_equal(p.row_position,np.arange(len(test))))
    check(str(path)+' true labels',np.array_equal(p[truth_column],truth))
    if 'seen_in_train' in p:
        check(str(path)+' overlap flags',np.array_equal(p.seen_in_train,~unseen))
    return p
def binary_values(pred, score=None):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    d=dict(precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred),
           f1=f1_score(y,pred),false_positive_rate=fp/(fp+tn),
           tn=tn,fp=fp,fn=fn,tp=tp,accuracy=accuracy_score(y,pred))
    if score is not None: d['roc_auc']=roc_auc_score(y,score)
    return d

table=pd.read_csv(ROOT/'results/unsw/test/comparison.csv')
for _,r in table.iterrows():
    p=predictions(f'results/unsw/test/{r.model}_test_predictions.csv')
    for k,v in binary_values(p.prediction,p.score).items(): close(f'{r.model} {k}',v,r[k])
    close(r.model+' overlap-free F1',f1_score(y[unseen],p.prediction[unseen]),r.unseen_test_f1)
    close(r.model+' overlap-free rows',unseen.sum(),r.unseen_test_rows)
    check(r.model+' predicted binary labels',set(p.prediction)<= {0,1})

for _,r in pd.read_csv(ROOT/'results/unsw/multiclass/test/comparison_test.csv').iterrows():
    p=predictions(f'results/unsw/multiclass/test/{r.strategy}_predictions.csv',test.attack_cat.to_numpy())
    report=classification_report(p.truth,p.prediction,labels=LABELS,output_dict=True,zero_division=0)
    for k,col in [('precision','test_macro_precision'),('recall','test_macro_recall'),('f1-score','test_macro_f1')]:
        close(r.strategy+' '+col,report['macro avg'][k],r[col])
    close(r.strategy+' overlap-free F1',f1_score(p.truth[unseen],p.prediction[unseen],labels=LABELS,average='macro',zero_division=0),r.overlap_free_macro_f1)
    per=pd.read_csv(ROOT/'results/unsw/multiclass/test/per_class_test.csv')
    for _,c in per[per.strategy.eq(r.strategy)].iterrows():
        for k,out in [('precision','precision'),('recall','recall'),('f1-score','f1'),('support','support')]:
            close(r.strategy+' '+c.attack_cat+' '+k,report[c.attack_cat][k],c[out])

p=predictions('results/unsw/unsupervised/official_test_predictions.csv')
meta=read('results/unsw/unsupervised/official_test_metrics.json')
check('kmeans threshold rule',np.array_equal(p.anomaly_prediction,(p.distance>meta['threshold']).astype(int)))
for k,v in binary_values(p.anomaly_prediction).items():
    if k in meta: close('kmeans '+k,v,meta[k])

normal=y==0
for _,r in pd.read_csv(ROOT/'results/unsw/regression/test/comparison_test.csv').iterrows():
    p=predictions(f'results/unsw/regression/test/{r.model}_predictions.csv',truth_column='truth_attack')
    check(r.model+' actual bytes',np.array_equal(p.actual_dbytes,test.dbytes))
    check(r.model+' residual threshold',np.array_equal(p.anomaly_prediction,(p.log_residual>r.residual_threshold_99pct_train).astype(int)))
    vals={'normal_test_mae_bytes':mean_absolute_error(p.actual_dbytes[normal],p.predicted_dbytes[normal]),
          'normal_test_rmse_bytes':np.sqrt(mean_squared_error(p.actual_dbytes[normal],p.predicted_dbytes[normal])),
          'normal_test_r2_bytes':r2_score(p.actual_dbytes[normal],p.predicted_dbytes[normal]),
          'normal_test_mae_log':p.log_residual[normal].mean()}
    for k in ['precision','recall','f1']:
        vals['residual_attack_'+k]=binary_values(p.anomaly_prediction)[k]
    for k,v in vals.items(): close(r.model+' '+k,v,r[k])

for section, key, mean, std, sign in [('models','best_hyperparameters','cv_f1_mean','cv_f1_std',1),
    ('multiclass','best_parameters','cv_macro_f1_mean','cv_macro_f1_std',1),
    ('regression','best_parameters','cv_log_mae','cv_log_mae_std',-1)]:
    for mode in ['development','final']:
        for path in (ROOT/f'results/unsw/{section}/{mode}').glob('*.json'):
            meta=json.loads(path.read_text()); cv=pd.read_csv(path.with_name(path.stem+'_cv.csv'))
            best=cv.loc[cv.mean_test_score.idxmax()]
            close(str(path.relative_to(ROOT))+' CV mean',sign*best.mean_test_score,meta[mean])
            close(str(path.relative_to(ROOT))+' CV std',best.std_test_score,meta[std])
            check(str(path.relative_to(ROOT))+' selected parameters',
                  json.loads(json.dumps(ast.literal_eval(best.params)))==meta[key])
            cols=[c for c in cv if c.startswith('split') and c.endswith('_test_score')]
            check(str(path.relative_to(ROOT))+' fold score mean',np.allclose(cv[cols].mean(axis=1),cv.mean_test_score))
            check(str(path.relative_to(ROOT))+' fold score std',np.allclose(cv[cols].std(axis=1,ddof=0),cv.std_test_score))
for path in (ROOT/'results').rglob('*positions.npy'):
    pos=np.load(path,allow_pickle=False)
    check(str(path.relative_to(ROOT))+' valid unique training positions',
          len(np.unique(pos))==len(pos) and pos.min()>=0 and pos.max()<len(train))
out={'passed_checks':len(checks),'checks':checks,'binary_models':len(table),
     'official_train_rows':len(train),'official_test_rows':len(test),
     'limitations':['Saved predictions and CV arithmetic verified; full searches not independently replayed.',
     'Historical hardware timings cannot be reproduced from tables.',
     'No model binaries supplied; prediction-to-fitted-model provenance cannot be established from the handoff alone.',
     'SHA256 matches handoff manifest, not an author-published authenticity checksum.']}
(ROOT/'docs/verification/current_unsw_checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='checks'},indent=2))
