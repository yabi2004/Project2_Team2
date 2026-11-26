"""Phase 2: tune using training-only grouped CV, then evaluate frozen models."""
import json
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from threadpoolctl import threadpool_limits
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, accuracy_score, confusion_matrix, RocCurveDisplay, ConfusionMatrixDisplay
from .unsw import SEED, features, groups, preprocessor, save_json

def specifications():
    return {
      'logistic_regression':(LogisticRegression(max_iter=2000,random_state=SEED),{'model__C':[0.1,1,10]}),
      'knn':(KNeighborsClassifier(n_jobs=1),{'model__n_neighbors':[5,15], 'model__weights':['uniform','distance']}),
      'naive_bayes':(GaussianNB(),{'model__var_smoothing':[1e-9,1e-7,1e-5]}),
      'svm':(SVC(kernel='rbf',cache_size=512,random_state=SEED),{'model__C':[0.1,1,10],'model__gamma':['scale',0.01]}),
      'decision_tree':(DecisionTreeClassifier(random_state=SEED),{'model__max_depth':[10,20,None],'model__min_samples_leaf':[1,5]}),
      'random_forest':(RandomForestClassifier(n_estimators=150,n_jobs=1,random_state=SEED),{'model__max_depth':[20,None],'model__min_samples_leaf':[1,3]}),
      'gradient_boosting':(HistGradientBoostingClassifier(max_iter=150,early_stopping=False,random_state=SEED),{'model__learning_rate':[0.05,0.1],'model__max_leaf_nodes':[15,31]}),
      'mlp':(MLPClassifier(max_iter=500,tol=1e-3,n_iter_no_change=15,early_stopping=False,random_state=SEED),{'model__hidden_layer_sizes':[(64,),(64,32)],'model__alpha':[0.0001,0.01]})}

def tune(train, names, output, mode='development', folds=5, slow_cap=10000):
    """Development: 5k official training rows. Final: all rows except SVM/kNN cap.
    Minimal grids are intentional first searches; extend only on training CV evidence.
    No official test data is accepted by this function.
    """
    if mode not in ('development','final'): raise ValueError('Unknown mode')
    if not 0 < slow_cap <= 50000: raise ValueError('SVM/kNN cap must be 1..50000')
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    fullX,fully=features(train),train.label
    records=[]
    for name in names:
        model,grid=specifications()[name]
        n=min(len(train),5000) if mode=='development' else len(train)
        if name in ('svm','knn'): n=min(n,slow_cap)
        indices=np.arange(len(train))
        if n<len(train):
            indices,_=train_test_split(indices,train_size=n,stratify=fully,random_state=SEED)
        X,y=fullX.iloc[indices],fully.iloc[indices]
        cv=StratifiedGroupKFold(n_splits=folds,shuffle=True,random_state=SEED)
        splits=list(cv.split(X,y,groups(X)))
        for tr,va in splits:
            if len(set(y.iloc[tr]))<2 or len(set(y.iloc[va]))<2: raise ValueError('A fold lacks a class')
            assert not set(groups(X.iloc[tr])) & set(groups(X.iloc[va]))
        pipe=Pipeline([('preprocess',preprocessor()),('model',model)])
        # refit=False lets us measure final fit separately from search time.
        search=GridSearchCV(pipe,grid,scoring='f1',cv=splits,refit=False,n_jobs=1,error_score='raise',return_train_score=False)
        print(f'{name}: {len(X):,} training rows; {folds} folds; mode={mode}',flush=True)
        with threadpool_limits(limits=2):
            t=time.perf_counter(); search.fit(X,y); search_seconds=time.perf_counter()-t
            fitted=clone(pipe).set_params(**search.best_params_)
            t=time.perf_counter(); fitted.fit(X,y); fit_seconds=time.perf_counter()-t
        i=search.best_index_
        record=dict(model=name,mode=mode,training_rows=len(X),cv_folds=folds,best_hyperparameters=search.best_params_,cv_f1_mean=float(search.cv_results_['mean_test_score'][i]),cv_f1_std=float(search.cv_results_['std_test_score'][i]),search_seconds=search_seconds,training_seconds=fit_seconds)
        joblib.dump(fitted,out/f'{name}.joblib')
        save_json(out/f'{name}.json',record)
        np.save(out/f'{name}_training_positions.npy',indices)
        pd.DataFrame(search.cv_results_).to_csv(out/f'{name}_cv.csv',index=False)
        records.append(record)
    return pd.DataFrame(records)

def scores(model,X):
    if hasattr(model,'predict_proba'):
        return model.predict_proba(X)[:,list(model.classes_).index(1)]
    return model.decision_function(X)

def evaluate(train,test,names,model_folder,output):
    """Call only after the search space is frozen. Always evaluates ALL official test rows."""
    folder=Path(model_folder); out=Path(output); out.mkdir(parents=True,exist_ok=True)
    X,y=features(test),test.label
    unseen=~np.isin(groups(X),groups(features(train)))
    records=[]; curves=[]
    for name in names:
        meta=json.loads((folder/f'{name}.json').read_text())
        if meta['mode']!='final': raise ValueError('Development models must not be used for final test reporting')
        model=joblib.load(folder/f'{name}.joblib') # Only load files generated by this project.
        with threadpool_limits(limits=2):
            pred=model.predict(X); score=scores(model,X)
            batch=X.iloc[:min(10000,len(X))]
            model.predict(batch.iloc[:min(100,len(batch))]) # warm-up
            durations=[]
            for _ in range(3):
                t=time.perf_counter(); model.predict(batch); durations.append(time.perf_counter()-t)
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        row={**meta,'test_rows':len(X),'precision':precision_score(y,pred,zero_division=0),'recall':recall_score(y,pred,zero_division=0),'f1':f1_score(y,pred,zero_division=0),'false_positive_rate':fp/(fp+tn) if fp+tn else float('nan'),'roc_auc':roc_auc_score(y,score),'accuracy':accuracy_score(y,pred),'prediction_seconds_per_10000':float(np.median(durations)*10000/len(batch)),'timing_batch_rows':len(batch),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'unseen_test_rows':int(unseen.sum()),'unseen_test_f1':f1_score(y[unseen],pred[unseen],zero_division=0) if unseen.any() else float('nan')}
        # Full-test metrics remain primary; overlap-free slice is disclosed separately.
        records.append(row); curves.append((name,score))
        pd.DataFrame({'row_position':np.arange(len(test)),'truth':y.to_numpy(),'prediction':pred,'score':score,'seen_in_train':~unseen}).to_csv(out/f'{name}_test_predictions.csv',index=False)
        ConfusionMatrixDisplay.from_predictions(y,pred,labels=[0,1],display_labels=['Normal','Attack'])
        plt.title(name); plt.tight_layout(); plt.savefig(out/f'{name}_confusion.png',dpi=160); plt.close()
        # Save after every model so an interruption retains completed evaluations.
        pd.DataFrame(records).to_csv(out/'comparison.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,6))
    for name,score in curves: RocCurveDisplay.from_predictions(y,score,name=name,ax=ax)
    fig.tight_layout(); fig.savefig(out/'roc_curves.png',dpi=160); plt.close(fig)
    table=pd.DataFrame(records)
    fig,ax=plt.subplots(figsize=(8,5)); ax.scatter(table.prediction_seconds_per_10000,table.accuracy)
    for _,r in table.iterrows(): ax.annotate(r.model,(r.prediction_seconds_per_10000,r.accuracy),fontsize=8)
    ax.set(xlabel='Prediction seconds / 10,000 flows (warm median)',ylabel='Official test accuracy',xscale='log')
    fig.tight_layout(); fig.savefig(out/'accuracy_vs_prediction_time.png',dpi=160); plt.close(fig)
    return table
