"""Refit handoff-selected settings, without a new hyperparameter search."""
import sys,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import f1_score,mean_absolute_error
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.unsw import load_data,features,preprocessor
from src.models import specifications,scores
from src.multiclass import make_pipeline as multi_pipe
from src.regression import make_pipeline as reg_pipe,regression_features
from src.unsupervised import train_unsupervised,evaluate_unsupervised
train,test,_=load_data(ROOT)
out=ROOT/'data/verification_refits'; out.mkdir(parents=True,exist_ok=True)
records=[]
def save(record):
    records.append(record)
    (out/'reproduction.json').write_text(json.dumps(records,indent=2)+'\n')
    print(json.dumps(record),flush=True)
with threadpool_limits(limits=2):
    for name,(model,_) in specifications().items():
        meta=json.loads((ROOT/f'results/unsw/models/final/{name}.json').read_text())
        pos=np.load(ROOT/f'results/unsw/models/final/{name}_training_positions.npy',allow_pickle=False)
        params=meta['best_hyperparameters']
        if 'model__hidden_layer_sizes' in params: params['model__hidden_layer_sizes']=tuple(params['model__hidden_layer_sizes'])
        fitted=Pipeline([('preprocess',preprocessor()),('model',model)]).set_params(**params)
        start=time.perf_counter();fitted.fit(features(train.iloc[pos]),train.label.iloc[pos])
        pred=fitted.predict(features(test));score=scores(fitted,features(test))
        old=pd.read_csv(ROOT/f'results/unsw/test/{name}_test_predictions.csv')
        save(dict(section='binary',model=name,seconds=time.perf_counter()-start,
                  changed_predictions=int(np.sum(pred!=old.prediction)),
                  f1=float(f1_score(test.label,pred)),saved_f1=float(f1_score(test.label,old.prediction)),
                  max_score_difference=float(np.max(np.abs(score-old.score)))))
    for strategy in ['class_weight','undersampling','smotenc']:
        meta=json.loads((ROOT/f'results/unsw/multiclass/final/{strategy}.json').read_text())
        model=multi_pipe(strategy).set_params(**meta['best_parameters'])
        start=time.perf_counter();model.fit(features(train),train.attack_cat)
        pred=model.predict(features(test))
        old=pd.read_csv(ROOT/f'results/unsw/multiclass/test/{strategy}_predictions.csv')
        save(dict(section='multiclass',model=strategy,seconds=time.perf_counter()-start,
                  changed_predictions=int(np.sum(pred!=old.prediction)),
                  macro_f1=float(f1_score(test.attack_cat,pred,average='macro')),
                  saved_macro_f1=float(f1_score(test.attack_cat,old.prediction,average='macro'))))
    normal=train[train.label.eq(0)]
    for name in ['linear','ridge','lasso','polynomial']:
        meta=json.loads((ROOT/f'results/unsw/regression/final/{name}.json').read_text())
        model=reg_pipe(name).set_params(**meta['best_parameters'])
        model.fit(regression_features(normal),np.log1p(normal.dbytes))
        resid=np.abs(np.log1p(test.dbytes)-model.predict(regression_features(test)))
        old=pd.read_csv(ROOT/f'results/unsw/regression/test/{name}_predictions.csv')
        save(dict(section='regression',model=name,max_log_residual_difference=float(np.max(np.abs(resid-old.log_residual))),
                  normal_log_mae=float(resid[test.label.eq(0)].mean()),saved_normal_log_mae=float(old.log_residual[test.label.eq(0)].mean())))
    variance,summary=train_unsupervised(train,out/'unsupervised')
    metrics=evaluate_unsupervised(test,out/'unsupervised')
    old=pd.read_csv(ROOT/'results/unsw/unsupervised/official_test_predictions.csv')
    new=pd.read_csv(out/'unsupervised/official_test_predictions.csv')
    save(dict(section='unsupervised',model='kmeans',changed_predictions=int(np.sum(new.anomaly_prediction!=old.anomaly_prediction)),
              max_distance_difference=float(np.max(np.abs(new.distance-old.distance))),f1=metrics['f1']))
    oldvar=pd.read_csv(ROOT/'results/unsw/unsupervised/pca_variance.csv')
    save(dict(section='unsupervised',model='pca',max_variance_difference=float(np.max(np.abs(variance.cumulative_explained_variance-oldvar.cumulative_explained_variance)))))
