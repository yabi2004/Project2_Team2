"""Reconcile the executed final notebook, exported predictions and report."""
import ast
import hashlib
import json
import re
import sys
from pathlib import Path
import nbformat
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report,
                             mean_absolute_error, mean_squared_error, r2_score)

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.unsw import load_data, audit
from src.cross_dataset import metric_values
from src.multiclass import LABELS
BASE=ROOT/'results/final'
checks=[]
def check(name,value):
    if not bool(value): raise AssertionError(name)
    checks.append(name)
def close(name,a,b):check(name,np.isclose(a,b,rtol=1e-8,atol=1e-10))
def read(p):return json.loads(p.read_text(encoding='utf-8'))

n=nbformat.read(ROOT/'notebooks/Project2_Team2.ipynb',as_version=4)
nbformat.validate(n)
code=[c for c in n.cells if c.cell_type=='code']
check('every code cell executed in order',[c.execution_count for c in code]==list(range(1,len(code)+1)))
check('no cell execution errors',not any(o.output_type=='error' for c in code for o in c.outputs))
for c in code:ast.parse(c.source)
headings=[int(m.group(1)) for c in n.cells if c.cell_type=='markdown' for m in re.finditer(r'^#{1,2} ([1-9])\. ',c.source,re.M)]
check('all nine ordered sections',headings==list(range(1,10)))
check('all code cells have outputs',all(c.outputs for c in code if 'architecture' not in c.source and 'residual_block' not in c.source))
image_count=sum('image/png' in o.get('data',{}) for c in code for o in c.outputs)
check('at least eighteen EDA/analysis images',image_count>=18)
completion=read(BASE/'completion.json')
check('fresh execution completed',completion['binary_models']==24 and completion['transfer_rows']==100000)

train,test,manifest=load_data(ROOT)
check('UNSW input manifest',json.loads(json.dumps(manifest))==read(BASE/'unsw/phase1/manifest.json'))
check('UNSW quality audit',audit(train,test)==read(BASE/'unsw/phase1/quality_audit.json'))
all_models=pd.read_csv(BASE/'all_binary_models.csv')
check('eight classifiers on each dataset',all_models.groupby('dataset').size().eq(8).all() and len(all_models)==24)
for _,r in all_models.iterrows():
    name=f'{r.dataset}/{r.model}'
    check(name+' metric bounds',all(0<=r[k]<=1 for k in ['cv_f1_mean','accuracy','precision','recall','f1','false_positive_rate','roc_auc']))
    close(name+' F1 arithmetic',2*r.precision*r.recall/(r.precision+r.recall),r.f1)
    check(name+' nonnegative time and CV spread',all(r[k]>=0 for k in ['cv_f1_std','search_seconds','training_seconds','prediction_seconds_per_10000']))

binary=pd.read_csv(BASE/'unsw/test/comparison.csv')
for _,r in binary.iterrows():
    p=pd.read_csv(BASE/f'unsw/test/{r.model}_test_predictions.csv',float_precision='round_trip')
    check(r.model+' official test labels',np.array_equal(p.truth,test.label))
    check(r.model+' row order',np.array_equal(p.row_position,np.arange(len(test))))
    vals=metric_values(p.truth,p.prediction,p.score)
    for k,v in vals.items():
        if k in r:close(r.model+' '+k,v,r[k])
    cv=pd.read_csv(BASE/f'unsw/models/final/{r.model}_cv.csv')
    selected=cv.loc[cv.mean_test_score.idxmax()]
    close(r.model+' CV selection',selected.mean_test_score,r.cv_f1_mean)
    close(r.model+' CV standard deviation',selected.std_test_score,r.cv_f1_std)

mc=pd.read_csv(BASE/'unsw/multiclass/test/comparison_test.csv')
per=pd.read_csv(BASE/'unsw/multiclass/test/per_class_test.csv')
for _,r in mc.iterrows():
    p=pd.read_csv(BASE/f'unsw/multiclass/test/{r.strategy}_predictions.csv')
    check(r.strategy+' official multiclass labels',np.array_equal(p.truth,test.attack_cat))
    report=classification_report(p.truth,p.prediction,labels=LABELS,output_dict=True,zero_division=0)
    for key,col in [('precision','test_macro_precision'),('recall','test_macro_recall'),('f1-score','test_macro_f1')]:
        close(r.strategy+' '+key,report['macro avg'][key],r[col])
    for _,row in per[per.strategy.eq(r.strategy)].iterrows():
        for key,col in [('precision','precision'),('recall','recall'),('f1-score','f1'),('support','support')]:
            close(r.strategy+'/'+row.attack_cat+'/'+key,report[row.attack_cat][key],row[col])

normal=test.label.eq(0).to_numpy()
p=pd.read_csv(BASE/'unsw/unsupervised/official_test_predictions.csv',float_precision='round_trip')
km=read(BASE/'unsw/unsupervised/official_test_metrics.json')
check('K-Means official test labels',np.array_equal(p.truth,test.label))
check('K-Means threshold rule',np.array_equal(p.anomaly_prediction,(p.distance>km['threshold']).astype(int)))
for k,v in metric_values(p.truth,p.anomaly_prediction,p.distance).items():
    if k in km:close('K-Means '+k,v,km[k])
for folder in ['unsw/unsupervised','cic','phishing']:
    variance=pd.read_csv(BASE/folder/'pca_variance.csv')
    check(folder+' PCA component counts',variance.iloc[:,0].tolist()==[2,10,20])
    vals=variance.iloc[:,1].to_numpy()
    check(folder+' PCA valid cumulative variance',np.all((vals>=0)&(vals<=1)) and np.all(np.diff(vals)>=0))
for _,r in pd.read_csv(BASE/'unsw/regression/test/comparison_test.csv').iterrows():
    p=pd.read_csv(BASE/f'unsw/regression/test/{r.model}_predictions.csv',float_precision='round_trip')
    check(r.model+' true destination bytes',np.array_equal(p.actual_dbytes,test.dbytes))
    check(r.model+' residual rule',np.array_equal(p.anomaly_prediction,(p.log_residual>r.residual_threshold_99pct_train).astype(int)))
    for key,v in {'normal_test_mae_bytes':mean_absolute_error(p.actual_dbytes[normal],p.predicted_dbytes[normal]),
                  'normal_test_rmse_bytes':np.sqrt(mean_squared_error(p.actual_dbytes[normal],p.predicted_dbytes[normal])),
                  'normal_test_r2_bytes':r2_score(p.actual_dbytes[normal],p.predicted_dbytes[normal]),
                  'normal_test_mae_log':p.log_residual[normal].mean(),
                  'residual_attack_f1':f1_score(test.label,p.anomaly_prediction)}.items():close(r.model+'/'+key,v,r[key])

transfer=pd.read_csv(BASE/'transfer/comparison.csv')
cic=pd.read_csv(ROOT/'data/cross_dataset/cic_heldout_100000.csv.gz',float_precision='round_trip')
for _,r in transfer.iterrows():
    key='unsw' if r.dataset.startswith('UNSW') else 'cic'
    p=pd.read_csv(BASE/f'transfer/{r.variant}/{key}_predictions.csv.gz',float_precision='round_trip')
    truth=test.label.to_numpy() if key=='unsw' else (cic.Label!='BENIGN').astype(int).to_numpy()
    check(r.variant+'/'+key+' true labels',np.array_equal(p.truth,truth))
    for k,v in metric_values(truth,p.prediction,p.score).items():close(r.variant+'/'+key+'/'+k,v,r[k])
for variant,part in transfer.groupby('variant'):
    source=part[part.dataset.str.startswith('UNSW')].iloc[0];target=part[part.dataset.str.startswith('CIC')].iloc[0]
    delta=read(BASE/f'transfer/{variant}/performance_drop.json')
    for k in ['precision','recall','f1','roc_auc','balanced_accuracy']:close(variant+'/'+k+' drop',source[k]-target[k],delta[k])

build=read(ROOT/'report/report_build.json')
check('report is final',not build['preview'])
check('report page count',8<=build['pages']<=12)
check('abstract word count',150<=build['abstract_words']<=200)
check('report hash',hashlib.sha256((ROOT/'report/Project2_Team2_Report.pdf').read_bytes()).hexdigest()==build['pdf_sha256'])
text=(ROOT/'report/Project2_Team2_Report.txt').read_text(encoding='utf-8')
check('no unresolved report placeholders','{{' not in text and 'TODO' not in text)
check('references and contributions included',all(s in text for s in ['[1]','[2]','[3]','[4]','Author Contributions','Erick Reyes','Yabiel J Vazquez']))
for dataset,prefix in [('UNSW-NB15','UNSW'),('CIC-IDS2017','CIC'),('PhiUSIIL','PHISH')]:
    winner=all_models[all_models.dataset.eq(dataset)].sort_values('cv_f1_mean',ascending=False).iloc[0]
    check(dataset+' report F1',build['metrics'][prefix+'_F1']==f'{winner.f1:.4f}')
stderr='\n'.join(o.get('text','') for c in code for o in c.outputs if o.get('name')=='stderr')
summary={'passed_checks':len(checks),'code_cells':len(code),'embedded_images':image_count,
         'pages':build['pages'],'abstract_words':build['abstract_words'],'binary_models':24,
         'convergence_warning_present':'ConvergenceWarning' in stderr,
         'execution':completion,'checks':checks,
         'limitations':['Local Anaconda run verified; a clean Colab/Kaggle run remains unverified.',
                        'CIC and phishing metrics checked for table consistency; individual prediction exports are not retained by those workflows.']}
(ROOT/'docs/verification/final_delivery_checks.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in summary.items() if k not in ['checks','execution']},indent=2))
