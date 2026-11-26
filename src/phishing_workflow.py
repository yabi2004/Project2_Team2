"""Reproducible phishing stages used by the final Team 2 notebook.

Refactored from the verified dataset notebook; model grids and splits are unchanged.
Each stage retains its dataset state in this module. Call initialize first.
"""

EDA_CAPTIONS = {}

def initialize():
    global BaseEstimator, CV, ClassifierMixin, ColumnTransformer, ConfusionMatrixDisplay, Counter, DATA_URL, DataLoader, DecisionTreeClassifier, FIGURES, FunctionTransformer, GaussianNB, GridSearchCV, ImbPipeline, KMeans, LabelEncoder, LogisticRegression, Markdown, OneHotEncoder, PCA, Path, Pipeline, RESULTS, ROOT, RandomForestClassifier, RandomUnderSampler, RocCurveDisplay, SEED, SMOTE, SVC, SimpleImputer, StandardScaler, StratifiedKFold, TRAIN_CAP, TensorDataset, VarianceThreshold, ZIP_PATH, accuracy_score, classification_report, clone, confusion_matrix, display, f1_score, finish, hashlib, json, nn, np, os, p, pd, permutation_importance, platform, plt, precision_score, re, recall_score, roc_auc_score, sns, time, torch, train_test_split, urllib, warnings, zipfile
    from pathlib import Path
    import os, re, json, time, zipfile, platform, warnings
    from collections import Counter
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    from IPython.display import display, Markdown
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler, FunctionTransformer, LabelEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
    from sklearn.metrics import (precision_score, recall_score, f1_score, accuracy_score, roc_auc_score,
        confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, classification_report)
    from sklearn.svm import SVC
    from sklearn.naive_bayes import GaussianNB
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.over_sampling import SMOTE
    import torch
    from torch import nn
    from torch.utils.data import TensorDataset, DataLoader


    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.base import clone
    from sklearn.inspection import permutation_importance
    import hashlib, urllib.request

    SEED=42
    TRAIN_CAP=30000
    CV=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED)
    np.random.seed(SEED); torch.manual_seed(SEED); torch.set_num_threads(4)
    sns.set_theme(style='whitegrid')
    ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents)
                if (p / 'requirements.txt').is_file() and (p / 'data').is_dir())
    FIGURES=ROOT/'figures/final/phishing'; FIGURES.mkdir(parents=True, exist_ok=True)
    RESULTS=ROOT/'results/final/phishing'; RESULTS.mkdir(parents=True, exist_ok=True)
    ZIP_PATH=ROOT/'data'/'PhiUSIIL.zip'; ZIP_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATA_URL='https://archive.ics.uci.edu/static/public/967/phiusiil%2Bphishing%2Burl%2Bdataset.zip'
    if not ZIP_PATH.exists(): urllib.request.urlretrieve(DATA_URL,ZIP_PATH)
    print('Archive bytes:',ZIP_PATH.stat().st_size)
    print('SHA256:',hashlib.sha256(ZIP_PATH.read_bytes()).hexdigest())
    print('Python:',platform.python_version(),'| torch:',torch.__version__)
    def finish(name):
        plt.tight_layout(); plt.savefig(FIGURES/(name+'.png'),dpi=150,bbox_inches='tight'); plt.show()
        if name in EDA_CAPTIONS: display(Markdown(EDA_CAPTIONS[name]))


def load_clean_split():
    global X_test, X_train, X_val, _, audit, c, clean, conflict_url_rows, conflict_urls, csv_bytes, csv_name, domain_overlap, drop_columns, feature_conflict, feature_conflict_rows, feature_duplicates, features, i, infinite, missing, n, numeric_features, pool_idx, raw, raw_counts, split_table, stream, test_idx, train_domains, train_idx, unused_idx, url_conflicts, url_duplicates, val_idx, y_all, y_test, y_train, y_val, z
    with zipfile.ZipFile(ZIP_PATH) as z:
        csv_name=next(n for n in z.namelist() if n.lower().endswith('.csv'))
        csv_bytes=z.getinfo(csv_name).file_size
        with z.open(csv_name) as stream: raw=pd.read_csv(stream)
    assert set(raw.label.unique())=={0,1}
    raw_counts=raw.label.value_counts().rename(index={1:'Legitimate',0:'Phishing'})
    display(raw_counts.rename('raw_count').to_frame())
    drop_columns=['FILENAME','URL','Domain','Title','label']
    features=[c for c in raw.columns if c not in drop_columns]
    numeric_features=[c for c in features if c!='TLD']
    clean=raw.copy()
    clean['TLD']=clean.TLD.astype(str).str.lower().str.strip()
    missing=int(clean[features].isna().any(axis=1).sum())
    infinite=int(np.isinf(clean[numeric_features].to_numpy()).any(axis=1).sum())
    clean[numeric_features]=clean[numeric_features].replace([np.inf,-np.inf],np.nan)
    url_conflicts=clean.groupby('URL').label.nunique()
    conflict_urls=set(url_conflicts[url_conflicts>1].index)
    conflict_url_rows=int(clean.URL.isin(conflict_urls).sum())
    clean=clean.loc[~clean.URL.isin(conflict_urls)]
    url_duplicates=int(clean.duplicated('URL').sum())
    clean=clean.drop_duplicates('URL')
    feature_duplicates=int(clean.duplicated(features+['label']).sum())
    clean=clean.drop_duplicates(features+['label'])
    feature_conflict=clean.duplicated(features,keep=False)
    feature_conflict_rows=int(feature_conflict.sum())
    clean=clean.loc[~feature_conflict].reset_index(drop=True)
    audit=pd.Series(dict(raw_rows=len(raw),raw_columns=raw.shape[1],csv_bytes=csv_bytes,
        missing_feature_rows=missing,infinite_feature_rows=infinite,conflicting_url_rows_removed=conflict_url_rows,
        duplicate_url_rows_removed=url_duplicates,duplicate_feature_rows_removed=feature_duplicates,
        conflicting_feature_rows_removed=feature_conflict_rows,clean_rows=len(clean)))
    display(audit); audit.to_csv(RESULTS/'cleaning_audit.csv')
    y_all=(1-clean.label).astype(int)
    pool_idx,test_idx=train_test_split(clean.index,test_size=.2,stratify=y_all,random_state=SEED)
    train_idx,unused_idx=train_test_split(pool_idx,train_size=TRAIN_CAP,stratify=y_all.loc[pool_idx],random_state=SEED)
    val_idx,_=train_test_split(unused_idx,train_size=30000,stratify=y_all.loc[unused_idx],random_state=SEED)
    X_train,X_val,X_test=[clean.loc[i,features].copy() for i in [train_idx,val_idx,test_idx]]
    y_train,y_val,y_test=[y_all.loc[i].copy() for i in [train_idx,val_idx,test_idx]]
    assert not set(train_idx)&set(test_idx) and not set(val_idx)&set(test_idx)
    split_table=pd.DataFrame({'training_pool_80pct':y_all.loc[pool_idx].value_counts(),
        'model_training_sample':y_train.value_counts(),'validation_sample':y_val.value_counts(),
        'held_out_test_20pct':y_test.value_counts()}).rename(index={0:'Legitimate',1:'Phishing'})
    display(split_table); split_table.to_csv(RESULTS/'split_counts.csv')
    train_domains=set(clean.loc[train_idx,'Domain'].str.lower())
    domain_overlap=clean.loc[test_idx,'Domain'].str.lower().isin(train_domains)
    print('Test rows sharing an exact domain with model-training rows:',int(domain_overlap.sum()),'of',len(test_idx))


def run_eda():
    global corr_cols, data, eda, feature, https, number
    plt.figure(figsize=(7,4)); raw_counts.plot.bar(rot=0); plt.ylabel('URLs'); plt.title('1. Original class distribution'); finish('01_classes')
    eda=X_train.copy(); eda['Class']=np.where(y_train==1,'Phishing','Legitimate')
    for number,feature in enumerate(['URLLength','DomainLength','LineOfCode'],start=2):
        data=pd.DataFrame({'log1p(value)':np.log1p(eda[feature]),'Class':eda.Class})
        plt.figure(figsize=(8,4)); sns.histplot(data=data,x='log1p(value)',hue='Class',bins=50,stat='density',common_norm=False,element='step')
        plt.title(f'{number}. {feature} by class'); finish(f'{number:02d}_distribution')
    https=pd.crosstab(eda.Class,eda.IsHTTPS,normalize='index')
    https.plot.bar(stacked=True,figsize=(7,4),rot=0); plt.ylabel('Proportion'); plt.title('5. HTTPS usage by class'); finish('05_https')
    corr_cols=['URLLength','DomainLength','URLSimilarityIndex','URLCharProb','TLDLegitimateProb',
               'LineOfCode','NoOfImage','NoOfJS','NoOfExternalRef','DomainTitleMatchScore','URLTitleMatchScore']
    plt.figure(figsize=(10,8)); sns.heatmap(X_train[corr_cols].corr(),vmin=-1,vmax=1,cmap='coolwarm')
    plt.title('6. Selected feature correlations (training only)'); finish('06_correlations')


def preprocessing():
    global fitted, metrics, pipeline, predictions, preprocessor, records, scores, signed_log, tune_evaluate
    def signed_log(x):
        x=np.asarray(x,dtype=np.float64)
        return np.sign(x)*np.log1p(np.abs(x))
    def preprocessor(columns=None):
        selected=features if columns is None else list(columns)
        num=[c for c in selected if c!='TLD']; cat=[c for c in selected if c=='TLD']
        numeric=Pipeline([('impute',SimpleImputer(strategy='median')),
            ('log',FunctionTransformer(signed_log,feature_names_out='one-to-one')),('scale',StandardScaler())])
        categorical=Pipeline([('impute',SimpleImputer(strategy='most_frequent')),
            ('onehot',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=.01,max_categories=16,sparse_output=False))])
        return ColumnTransformer([('num',numeric,num),('cat',categorical,cat)],sparse_threshold=0)
    def pipeline(model): return Pipeline([('preprocess',preprocessor()),('model',model)])
    records, fitted, scores, predictions = [], {}, {}, {}
    def metrics(y, pred, score=None):
        tn,fp,fn,tp = confusion_matrix(y,pred,labels=[0,1]).ravel()
        return dict(accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),
            recall=recall_score(y,pred,zero_division=0),f1=f1_score(y,pred,zero_division=0),
            false_positive_rate=fp/max(1,fp+tn),roc_auc=roc_auc_score(y,score) if score is not None else np.nan)
    def tune_evaluate(name, model, grid):
        search = GridSearchCV(pipeline(model),grid,cv=CV,scoring='f1',n_jobs=1,refit=True,error_score='raise')
        start=time.perf_counter(); search.fit(X_train,y_train); tuning_time=time.perf_counter()-start
        best=search.best_estimator_
        start=time.perf_counter(); pred=best.predict(X_test); predict_time=time.perf_counter()-start
        score=best.decision_function(X_test) if hasattr(best,'decision_function') else best.predict_proba(X_test)[:,1]
        row=dict(model=name,best_parameters=json.dumps(search.best_params_),cv_mean=search.best_score_,
            cv_std=search.cv_results_['std_test_score'][search.best_index_],
            tuning_seconds=tuning_time,training_seconds=search.refit_time_,
            predict_seconds_per_10000=predict_time/len(X_test)*10000,**metrics(y_test,pred,score))
        records.append(row); fitted[name]=best; scores[name]=score; predictions[name]=pred
        display(pd.DataFrame([row]))
        pd.DataFrame(records).to_csv(RESULTS/'binary_comparison.csv',index=False)
        return search


def run_pca():
    global n, pca_model, pca_pre, projection, variance, ztrain
    pca_pre=preprocessor(); ztrain=pca_pre.fit_transform(X_train)
    pca_model=PCA(n_components=20,random_state=SEED).fit(ztrain)
    variance=pd.Series({n:pca_model.explained_variance_ratio_[:n].sum() for n in [2,10,20]})
    display(variance.rename('explained_variance')); variance.to_csv(RESULTS/'pca_variance.csv')
    projection=pca_model.transform(ztrain)
    plt.figure(figsize=(8,5)); plt.scatter(projection[:,0],projection[:,1],c=y_train,cmap='coolwarm',s=3,alpha=.3)
    plt.xlabel('PC1'); plt.ylabel('PC2'); plt.title('PCA: blue legitimate / red phishing'); finish('07_pca')


def kmeans():
    global anomaly_metrics, distance, km, normal_pre, normal_z, threshold
    normal_pre=preprocessor(); normal_z=normal_pre.fit_transform(X_train.loc[y_train==0])
    km=KMeans(n_clusters=8,n_init=10,random_state=SEED).fit(normal_z)
    threshold=np.quantile(km.transform(normal_z).min(axis=1),.99)
    distance=km.transform(normal_pre.transform(X_test)).min(axis=1)
    anomaly_metrics=metrics(y_test,(distance>threshold).astype(int),distance)
    display(pd.Series(anomaly_metrics,name='K-Means')); pd.Series(anomaly_metrics).to_csv(RESULTS/'kmeans_metrics.csv')


def svm():
    global search
    search = tune_evaluate('Support Vector Machine', SVC(kernel='rbf',class_weight='balanced',cache_size=1000), {'model__C':[1,10]})


def naive_bayes():
    global search
    search = tune_evaluate('Naive Bayes', GaussianNB(), {'model__var_smoothing':[1e-9,1e-5]})


def logistic_regression():
    global search
    search = tune_evaluate('Logistic Regression', LogisticRegression(max_iter=3000,class_weight='balanced',random_state=SEED), {'model__C':[.1,1]})


def decision_tree():
    global search
    search = tune_evaluate('Decision Tree', DecisionTreeClassifier(class_weight='balanced',min_samples_leaf=3,random_state=SEED), {'model__max_depth':[10,20]})


def random_forest():
    global search
    search = tune_evaluate('Random Forest', RandomForestClassifier(n_estimators=150,class_weight='balanced',n_jobs=4,random_state=SEED), {'model__min_samples_leaf':[1,3]})


def residual_block():
    global ResidualBlock
    class ResidualBlock(nn.Module):
        def __init__(self,width):
            super().__init__(); self.layers=nn.Sequential(nn.Linear(width,width),nn.ReLU(),nn.Linear(width,width))
        def forward(self,x): return torch.relu(x+self.layers(x))


def cnn_architecture():
    global ConvNetwork
    class ConvNetwork(nn.Module):
        def __init__(self,p):
            super().__init__()
            self.layers=nn.Sequential(nn.Conv1d(1,16,3,padding=1),nn.ReLU(),nn.Conv1d(16,32,3,padding=1),
                nn.ReLU(),nn.Flatten(),nn.Linear(32*p,32),nn.ReLU(),nn.Linear(32,1))
        def forward(self,x): return self.layers(x.unsqueeze(1))


def neural_classifier():
    global TorchBinary
    class TorchBinary(ClassifierMixin,BaseEstimator):
        def __init__(self,architecture='mlp',lr=.001,epochs=12,batch_size=512,random_state=42):
            self.architecture=architecture; self.lr=lr; self.epochs=epochs
            self.batch_size=batch_size; self.random_state=random_state
        def fit(self,X,y):
            torch.manual_seed(self.random_state)
            self.classes_=np.array([0,1]); self.n_features_in_=X.shape[1]
            p=X.shape[1]
            if self.architecture=='mlp':
                self.net_=nn.Sequential(nn.Linear(p,128),nn.ReLU(),nn.Dropout(.15),nn.Linear(128,64),
                    nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))
            elif self.architecture=='residual':
                self.net_=nn.Sequential(nn.Linear(p,64),nn.ReLU(),ResidualBlock(64),ResidualBlock(64),nn.Linear(64,1))
            else: self.net_=ConvNetwork(p)
            xt=torch.tensor(np.asarray(X),dtype=torch.float32)
            yt=torch.tensor(np.asarray(y),dtype=torch.float32).reshape(-1,1)
            loss_fn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(y)-np.sum(y))/max(1,np.sum(y))],dtype=torch.float32))
            optimizer=torch.optim.Adam(self.net_.parameters(),lr=self.lr)
            loader=DataLoader(TensorDataset(xt,yt),batch_size=self.batch_size,shuffle=True,
                generator=torch.Generator().manual_seed(self.random_state))
            self.loss_curve_=[]
            for epoch in range(self.epochs):
                self.net_.train(); total=0
                for xb,yb in loader:
                    optimizer.zero_grad(); loss=loss_fn(self.net_(xb),yb); loss.backward(); optimizer.step()
                    total+=loss.item()*len(xb)
                self.loss_curve_.append(total/len(y))
            return self
        def predict_proba(self,X):
            self.net_.eval(); parts=[]
            with torch.no_grad():
                for start in range(0,len(X),4096):
                    batch=torch.tensor(np.asarray(X[start:start+4096]),dtype=torch.float32)
                    parts.append(torch.sigmoid(self.net_(batch)).numpy().ravel())
            p=np.concatenate(parts); return np.column_stack([1-p,p])
        def predict(self,X): return (self.predict_proba(X)[:,1]>=.5).astype(int)


def deep_mlp():
    global search
    search=tune_evaluate('Deep MLP',TorchBinary(architecture='mlp'),{'model__lr':[.001,.0003]})


def deep_residual():
    global search
    search=tune_evaluate('Deep Residual Network',TorchBinary(architecture='residual'),{'model__lr':[.001,.0003]})


def deep_cnn():
    global search
    search=tune_evaluate('Deep 1D CNN',TorchBinary(architecture='cnn'),{'model__lr':[.001,.0003]})


def run_comparison():
    global best, comparison, winner
    comparison=pd.DataFrame(records).sort_values('cv_mean',ascending=False).reset_index(drop=True)
    display(comparison); winner=comparison.iloc[0]['model']; best=fitted[winner]


def roc():
    global ax, fig, name, score
    fig,ax=plt.subplots(figsize=(9,6))
    for name,score in scores.items(): RocCurveDisplay.from_predictions(y_test,score,name=name,ax=ax)
    ax.plot([0,1],[0,1],'k--'); plt.title('Phishing ROC curves'); finish('08_roc')


def confusions():
    global ax, axes, fig, name, pred
    fig,axes=plt.subplots(2,4,figsize=(16,8))
    for ax,(name,pred) in zip(axes.ravel(),predictions.items()):
        ConfusionMatrixDisplay.from_predictions(y_test,pred,display_labels=['Legitimate','Phishing'],ax=ax,colorbar=False)
        ax.grid(False); ax.grid(False); ax.set_title(name)
    finish('09_confusion_matrices')


def accuracy_time():
    global _, j, row
    plt.figure(figsize=(11,6))
    for j,(_,row) in enumerate(comparison.iterrows()):
        plt.scatter(row.predict_seconds_per_10000,row.accuracy,s=65,marker=['o','s','^','D','v','P','X','*'][j],label=row.model)
    plt.xscale('log'); plt.xlabel('Seconds / 10,000 predictions'); plt.ylabel('Accuracy')
    plt.legend(loc='center left',bbox_to_anchor=(1.02,.5)); plt.title('Accuracy and prediction cost'); finish('10_accuracy_time')


def class_recall():
    global report
    report=pd.DataFrame(classification_report(y_test,predictions[winner],target_names=['Legitimate','Phishing'],output_dict=True,zero_division=0)).T
    display(report); report.to_csv(RESULTS/'best_model_class_report.csv')
    report.loc[['Legitimate','Phishing'],'recall'].plot.bar(rot=0,ylim=(0,1),figsize=(6,4)); plt.ylabel('Recall'); plt.title('CV-selected model: class recall'); finish('11_class_recall')


def loss_curves():
    global name
    plt.figure(figsize=(8,4))
    for name in ['Deep MLP','Deep Residual Network','Deep 1D CNN']:
        plt.plot(fitted[name].named_steps['model'].loss_curve_,label=name)
    plt.xlabel('Epoch (zero-based)'); plt.ylabel('Weighted training loss'); plt.legend(); finish('12_deep_loss')


def run_importance():
    global forest, importance, name, names, raw_name, transformed_importance, value
    forest=fitted['Random Forest']
    names=forest.named_steps['preprocess'].get_feature_names_out()
    transformed_importance=pd.Series(forest.named_steps['model'].feature_importances_,index=names)
    importance=pd.Series(0.0,index=features)
    for name,value in transformed_importance.items():
        raw_name='TLD' if name.startswith('cat__') else name.removeprefix('num__')
        importance.loc[raw_name]+=value
    importance=importance.sort_values(ascending=False)
    display(importance.head(15)); importance.to_csv(RESULTS/'feature_importance.csv')
    plt.figure(figsize=(9,5)); importance.head(15).sort_values().plot.barh(); plt.xlabel('Summed impurity importance'); finish('13_importance')


def feature_subset():
    global X, ablated, c, cols, derived, fit_time, model, name, pred, predict_time, score, split, start, top10, variant_models, variant_rows, variants, y
    top10=importance.head(10).index.tolist()
    derived=['URLSimilarityIndex','TLDLegitimateProb','URLCharProb','DomainTitleMatchScore','URLTitleMatchScore']
    ablated=[c for c in features if c not in derived]
    variant_rows=[]; variant_models={}
    for name,cols in [('All features',features),('Top 10',top10),('Without selected derived scores',ablated)]:
        start=time.perf_counter()
        model=best if name=='All features' else Pipeline([('preprocess',preprocessor(cols)),('model',clone(best.named_steps['model']))]).fit(X_train[cols],y_train)
        fit_time=0.0 if name=='All features' else time.perf_counter()-start
        variant_models[name]=model
        for split,X,y in [('Validation',X_val,y_val),('Test',X_test,y_test)]:
            start=time.perf_counter(); pred=model.predict(X[cols]); predict_time=time.perf_counter()-start
            score=model.decision_function(X[cols]) if hasattr(model,'decision_function') else model.predict_proba(X[cols])[:,1]
            variant_rows.append(dict(variant=name,split=split,features=len(cols),
                extra_fit_seconds=fit_time,predict_seconds_per_10000=predict_time/len(X)*10000,**metrics(y,pred,score)))
    variants=pd.DataFrame(variant_rows); display(variants); variants.to_csv(RESULTS/'feature_subset_comparison.csv',index=False)
    (RESULTS/'top10_features.json').write_text(json.dumps(top10,indent=2))


def single_feature():
    global diagnostic, feature, model, pred, screen_winner, single, suspicious
    single=[]
    for feature in features:
        model=Pipeline([('preprocess',preprocessor([feature])),('model',DecisionTreeClassifier(max_depth=3,random_state=SEED))])
        model.fit(X_train[[feature]],y_train); pred=model.predict(X_val[[feature]])
        single.append(dict(feature=feature,validation_accuracy=accuracy_score(y_val,pred),validation_f1=f1_score(y_val,pred)))
    single=pd.DataFrame(single).sort_values('validation_accuracy',ascending=False)
    display(single.head(12)); single.to_csv(RESULTS/'single_feature_screen.csv',index=False)
    suspicious=single.loc[single.validation_accuracy>=.99,'feature'].tolist()
    screen_winner=single.iloc[0].feature
    if screen_winner!='TLD':
        diagnostic=X_train[[screen_winner]].copy(); diagnostic['Class']=np.where(y_train==1,'Phishing','Legitimate')
        display(diagnostic.groupby('Class')[screen_winner].describe())
        plt.figure(figsize=(8,4)); sns.histplot(data=diagnostic,x=screen_winner,hue='Class',bins=50,stat='density',common_norm=False,element='step')
        plt.title('Most predictive single feature: training distribution'); finish('14_single_feature')


def error_analysis():
    global error_table
    error_table=pd.DataFrame({'true_class':np.where(y_test==1,'Phishing','Legitimate'),
        'error':predictions[winner]!=y_test,'shared_exact_domain':domain_overlap.to_numpy()})
    display(error_table.groupby(['true_class','shared_exact_domain']).agg(rows=('error','size'),error_rate=('error','mean')))
    error_table.groupby(['true_class','shared_exact_domain']).agg(rows=('error','size'),error_rate=('error','mean')).to_csv(RESULTS/'error_analysis.csv')


def run_summary():
    global row, summary, test_variants
    display(comparison[['model','precision','recall','f1','false_positive_rate']])
    row=comparison.iloc[0]
    test_variants=variants.loc[variants.split=='Test'].set_index('variant')
    summary=dict(winner=winner,train_rows=len(X_train),test_rows=len(X_test),clean_rows=len(clean),
        best_metrics=row.to_dict(),top10=top10,suspicious_features=suspicious,
        shared_domain_fraction=float(domain_overlap.mean()),kmeans=anomaly_metrics)
    (RESULTS/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
