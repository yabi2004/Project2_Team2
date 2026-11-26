"""Reproducible cic stages used by the final Team 2 notebook.

Refactored from the verified dataset notebook; model grids and splits are unchanged.
Each stage retains its dataset state in this module. Call initialize first.
"""

EDA_CAPTIONS = {}

def initialize():
    global BaseEstimator, CV, ClassifierMixin, ConfusionMatrixDisplay, Counter, DataLoader, DecisionTreeClassifier, FIGURES, FunctionTransformer, GaussianNB, GridSearchCV, ImbPipeline, KMeans, LabelEncoder, LogisticRegression, Markdown, PCA, Path, Pipeline, RESULTS, ROOT, RandomForestClassifier, RandomUnderSampler, RocCurveDisplay, SEED, SMOTE, SVC, SimpleImputer, StandardScaler, StratifiedKFold, TEST_CAP, TRAIN_CAP, TensorDataset, VALID_CAP, VarianceThreshold, ZIP_PATH, accuracy_score, candidates, classification_report, confusion_matrix, display, f1_score, finish, json, nn, np, os, p, pd, platform, plt, precision_score, re, recall_score, roc_auc_score, sns, time, torch, train_test_split, warnings, zipfile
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

    SEED = 42
    TRAIN_CAP, TEST_CAP, VALID_CAP = 30000, 100000, 30000
    CV = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    sns.set_theme(style='whitegrid')
    ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents)
                if (p / 'requirements.txt').is_file() and (p / 'data').is_dir())
    FIGURES = ROOT / 'figures/final/cic'; FIGURES.mkdir(parents=True, exist_ok=True)
    RESULTS = ROOT / 'results/final/cic'; RESULTS.mkdir(parents=True, exist_ok=True)
    candidates = [ROOT/'data'/'MachineLearningCSV.zip', Path.home()/'Downloads'/'MachineLearningCSV.zip']
    ZIP_PATH = next((p for p in candidates if p.exists()), None)
    if ZIP_PATH is None:
        raise FileNotFoundError('Place MachineLearningCSV.zip in data/ or Downloads, then rerun.')
    print('Python:', platform.python_version(), '| PyTorch:', torch.__version__)
    print('Archive:', ZIP_PATH, '| bytes:', ZIP_PATH.stat().st_size)
    def finish(name):
        plt.tight_layout()
        plt.savefig(FIGURES / (name+'.png'), dpi=150, bbox_inches='tight')
        plt.show()
        if name in EDA_CAPTIONS: display(Markdown(EDA_CAPTIONS[name]))


def load_clean():
    global archive, audit, bad, c, clean, conflict, conflicting_count, duplicate_count, features, frame, frames, invalid_count, inventory, item, raw, raw_counts, stream
    frames, inventory = [], []
    with zipfile.ZipFile(ZIP_PATH) as archive:
        for item in archive.infolist():
            if not item.filename.lower().endswith('.csv'): continue
            with archive.open(item) as stream:
                frame = pd.read_csv(stream, encoding='cp1252', low_memory=False)
            frame.columns = frame.columns.str.strip()
            if 'Fwd Header Length.1' in frame:
                assert frame['Fwd Header Length'].equals(frame['Fwd Header Length.1'])
                frame = frame.drop(columns='Fwd Header Length.1')
            frame['Label'] = frame['Label'].str.strip().str.replace(r'Web Attack.*? (Brute Force|XSS|Sql Injection)$', r'Web Attack - \1', regex=True)
            inventory.append({'file':Path(item.filename).name,'bytes':item.file_size,
                              'rows':len(frame),'features':frame.shape[1]-1})
            frame['_source'] = Path(item.filename).name
            frames.append(frame)
    raw = pd.concat(frames, ignore_index=True); del frames, frame
    inventory = pd.DataFrame(inventory)
    raw_counts = raw['Label'].value_counts()
    features = [c for c in raw if c not in ['Label','_source']]
    raw[features] = raw[features].apply(pd.to_numeric, errors='coerce')
    bad = ~np.isfinite(raw[features].to_numpy()).all(axis=1)
    invalid_count = int(bad.sum())
    clean = raw.loc[~bad].copy()
    duplicate_count = int(clean.duplicated(subset=features+['Label']).sum())
    clean = clean.drop_duplicates(subset=features+['Label'])
    conflict = clean.duplicated(subset=features, keep=False)
    conflicting_count = int(conflict.sum())
    clean = clean.loc[~conflict].reset_index(drop=True)
    audit = pd.Series({'raw_rows':len(raw),'invalid_rows_removed':invalid_count,
        'exact_duplicates_removed_after_invalid':duplicate_count,
        'conflicting_label_rows_removed':conflicting_count,'clean_rows':len(clean)})
    display(inventory); display(audit); display(raw_counts.rename('raw_count').to_frame())
    inventory.to_csv(RESULTS/'file_inventory.csv', index=False)
    audit.to_csv(RESULTS/'cleaning_audit.csv')
    del raw


def split():
    global X_test, X_train, X_val, capped_indices, cat_test, cat_train, cat_val, hold_idx, i, s, split_counts, test_idx, train_idx, val_idx, y_test, y_train, y_val
    train_idx, hold_idx = train_test_split(clean.index, test_size=.30, stratify=clean.Label, random_state=SEED)
    val_idx, test_idx = train_test_split(hold_idx, test_size=.50, stratify=clean.loc[hold_idx,'Label'], random_state=SEED)
    def capped_indices(indices, cap):
        if len(indices) <= cap: return np.asarray(indices)
        grouped = clean.loc[indices].groupby('Label')
        pieces = []
        for label, group in grouped:
            n = max(1, int(np.floor(cap * len(group)/len(indices))))
            pieces.extend(group.sample(n=min(n,len(group)), random_state=SEED).index)
        remaining = np.setdiff1d(np.asarray(indices), np.asarray(pieces))
        extra = np.random.default_rng(SEED).choice(remaining, cap-len(pieces), replace=False)
        return np.concatenate([np.asarray(pieces), extra])
    train_idx = capped_indices(train_idx, TRAIN_CAP)
    val_idx = capped_indices(val_idx, VALID_CAP)
    test_idx = capped_indices(test_idx, TEST_CAP)
    X_train, X_val, X_test = [clean.loc[i,features].copy() for i in [train_idx,val_idx,test_idx]]
    cat_train, cat_val, cat_test = [clean.loc[i,'Label'].copy() for i in [train_idx,val_idx,test_idx]]
    y_train, y_val, y_test = [(s!='BENIGN').astype(int) for s in [cat_train,cat_val,cat_test]]
    assert not set(train_idx)&set(test_idx) and not set(val_idx)&set(test_idx)
    split_counts = pd.concat([cat_train.value_counts().rename('train'),cat_val.value_counts().rename('validation'),cat_test.value_counts().rename('test')],axis=1).fillna(0).astype(int)
    display(split_counts)
    split_counts.to_csv(RESULTS/'split_counts.csv')
    print('Train / validation / test:',len(X_train),len(X_val),len(X_test))


def run_eda():
    global corr_cols, eda, feature, medians, number, plot_data
    plt.figure(figsize=(10,5)); raw_counts.sort_values().plot.barh(logx=True)
    plt.xlabel('Raw flows (log scale)'); plt.title('1. Attack categories in the complete archive'); finish('01_labels')
    eda = X_train.copy(); eda['Traffic'] = np.where(y_train==1,'Attack','Benign')
    for number, feature in enumerate(['Flow Duration','Total Length of Fwd Packets','Total Fwd Packets'],start=2):
        plot_data = pd.DataFrame({'log1p(value)':np.log1p(eda[feature].clip(lower=0)), 'Traffic':eda.Traffic})
        plt.figure(figsize=(8,4)); sns.histplot(data=plot_data,x='log1p(value)',hue='Traffic',stat='density',common_norm=False,bins=50,element='step')
        plt.title(f'{number}. {feature}: benign versus attack'); finish(f'{number:02d}_distribution')
        medians = eda.groupby('Traffic')[feature].median()
    corr_cols = X_train.var().sort_values(ascending=False).head(15).index
    plt.figure(figsize=(11,8)); sns.heatmap(X_train[corr_cols].corr(),cmap='coolwarm',vmin=-1,vmax=1)
    plt.title('5. Correlation of 15 high-variance training features'); finish('05_correlation')
    plt.figure(figsize=(9,4)); sns.boxplot(data=eda,x='Traffic',y=np.log1p(eda['Flow Packets/s'].clip(lower=0)),showfliers=False)
    plt.ylabel('log1p(packets per second)'); plt.title('6. Traffic rate by binary class'); finish('06_rate')
    del eda


def preprocessing():
    global fitted, metrics, pipeline, predictions, preprocessor, records, scores, signed_log, tune_evaluate
    def signed_log(x):
        x = np.asarray(x,dtype=np.float64)
        return np.sign(x)*np.log1p(np.abs(x))
    def preprocessor():
        return Pipeline([('impute',SimpleImputer(strategy='median')),
                         ('log',FunctionTransformer(signed_log)),
                         ('constant',VarianceThreshold()),('scale',StandardScaler())])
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
    global Z_train, k, pca_model, pca_pre, projection, variance
    pca_pre = preprocessor(); Z_train = pca_pre.fit_transform(X_train)
    pca_model = PCA(n_components=20,random_state=SEED).fit(Z_train)
    variance = pd.Series({k: pca_model.explained_variance_ratio_[:k].sum() for k in [2,10,20]},name='cumulative_variance')
    display(variance)
    projection = pca_model.transform(Z_train)
    plt.figure(figsize=(8,5)); plt.scatter(projection[:,0],projection[:,1],c=y_train,cmap='coolwarm',s=3,alpha=.3)
    plt.xlabel('PC1'); plt.ylabel('PC2'); plt.title('PCA: blue benign / red attack'); finish('07_pca')


def kmeans():
    global anomaly_metrics, distance, km, normal_pre, normal_z, threshold
    normal_pre=preprocessor(); normal_z=normal_pre.fit_transform(X_train.loc[y_train==0])
    km=KMeans(n_clusters=8,n_init=10,random_state=SEED).fit(normal_z)
    threshold=np.quantile(km.transform(normal_z).min(axis=1),.99)
    distance=km.transform(normal_pre.transform(X_test)).min(axis=1)
    anomaly_metrics=metrics(y_test,(distance>threshold).astype(int),distance)
    display(pd.Series(anomaly_metrics,name='K-Means'))
    pd.Series(anomaly_metrics).to_csv(RESULTS/'kmeans_metrics.csv')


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


def multiclass_data():
    global X_mc, available, counts, eligible, existing, group, keep, label, mc_fitted, mc_indices, mc_rows, original_train, y_mc
    original_train = np.setdiff1d(clean.index,np.concatenate([hold_idx]))
    mc_indices=set(train_idx.tolist())
    for label,group in clean.loc[original_train].groupby('Label'):
        existing=sum(clean.loc[list(mc_indices),'Label']==label)
        if existing<12:
            available=group.loc[~group.index.isin(mc_indices)]
            mc_indices.update(available.sample(n=min(12-existing,len(available)),random_state=SEED).index.tolist())
    mc_indices=sorted(mc_indices)
    X_mc=clean.loc[mc_indices,features]; y_mc=clean.loc[mc_indices,'Label']
    counts=y_mc.value_counts(); eligible=counts[counts>=3].index
    display(counts.rename('multiclass_training_support').to_frame())
    keep=y_mc.isin(eligible); X_mc=X_mc.loc[keep]; y_mc=y_mc.loc[keep]
    mc_rows=[]; mc_fitted={}


def class_weights():
    global elapsed, estimator, latency, pred_mc, sampler, search_mc, start, strategy, weight
    strategy, sampler, weight = 'Class weights', 'passthrough', 'balanced'
    estimator=ImbPipeline(preprocessor().steps + [('resample',sampler),
        ('model',RandomForestClassifier(n_estimators=100,n_jobs=4,class_weight=weight,random_state=SEED))])
    search_mc=GridSearchCV(estimator,{'model__max_depth':[15,None]},cv=CV,scoring='f1_macro',n_jobs=1,error_score='raise')
    start=time.perf_counter(); search_mc.fit(X_mc,y_mc); elapsed=time.perf_counter()-start
    start=time.perf_counter(); pred_mc=search_mc.predict(X_test); latency=time.perf_counter()-start
    mc_rows.append(dict(strategy=strategy,cv_macro_f1=search_mc.best_score_,
        cv_std=search_mc.cv_results_['std_test_score'][search_mc.best_index_],best_parameters=str(search_mc.best_params_),
        test_macro_precision=precision_score(cat_test,pred_mc,average='macro',zero_division=0),
        test_macro_recall=recall_score(cat_test,pred_mc,average='macro',zero_division=0),
        test_macro_f1=f1_score(cat_test,pred_mc,average='macro',zero_division=0),training_seconds=search_mc.refit_time_,
        tuning_seconds=elapsed,predict_seconds_per_10000=latency/len(X_test)*10000))
    mc_fitted[strategy]=search_mc.best_estimator_
    display(pd.DataFrame([mc_rows[-1]]))


def undersampling():
    global elapsed, estimator, latency, pred_mc, sampler, search_mc, start, strategy, weight
    strategy, sampler, weight = 'Undersampling', RandomUnderSampler(random_state=SEED), None
    estimator=ImbPipeline(preprocessor().steps + [('resample',sampler),
        ('model',RandomForestClassifier(n_estimators=100,n_jobs=4,class_weight=weight,random_state=SEED))])
    search_mc=GridSearchCV(estimator,{'model__max_depth':[15,None]},cv=CV,scoring='f1_macro',n_jobs=1,error_score='raise')
    start=time.perf_counter(); search_mc.fit(X_mc,y_mc); elapsed=time.perf_counter()-start
    start=time.perf_counter(); pred_mc=search_mc.predict(X_test); latency=time.perf_counter()-start
    mc_rows.append(dict(strategy=strategy,cv_macro_f1=search_mc.best_score_,
        cv_std=search_mc.cv_results_['std_test_score'][search_mc.best_index_],best_parameters=str(search_mc.best_params_),
        test_macro_precision=precision_score(cat_test,pred_mc,average='macro',zero_division=0),
        test_macro_recall=recall_score(cat_test,pred_mc,average='macro',zero_division=0),
        test_macro_f1=f1_score(cat_test,pred_mc,average='macro',zero_division=0),training_seconds=search_mc.refit_time_,
        tuning_seconds=elapsed,predict_seconds_per_10000=latency/len(X_test)*10000))
    mc_fitted[strategy]=search_mc.best_estimator_
    display(pd.DataFrame([mc_rows[-1]]))


def smote():
    global elapsed, estimator, latency, pred_mc, sampler, search_mc, start, strategy, weight
    strategy, sampler, weight = 'SMOTE', SMOTE(k_neighbors=1,random_state=SEED), None
    estimator=ImbPipeline(preprocessor().steps + [('resample',sampler),
        ('model',RandomForestClassifier(n_estimators=100,n_jobs=4,class_weight=weight,random_state=SEED))])
    search_mc=GridSearchCV(estimator,{'model__max_depth':[15,None]},cv=CV,scoring='f1_macro',n_jobs=1,error_score='raise')
    start=time.perf_counter(); search_mc.fit(X_mc,y_mc); elapsed=time.perf_counter()-start
    start=time.perf_counter(); pred_mc=search_mc.predict(X_test); latency=time.perf_counter()-start
    mc_rows.append(dict(strategy=strategy,cv_macro_f1=search_mc.best_score_,
        cv_std=search_mc.cv_results_['std_test_score'][search_mc.best_index_],best_parameters=str(search_mc.best_params_),
        test_macro_precision=precision_score(cat_test,pred_mc,average='macro',zero_division=0),
        test_macro_recall=recall_score(cat_test,pred_mc,average='macro',zero_division=0),
        test_macro_f1=f1_score(cat_test,pred_mc,average='macro',zero_division=0),training_seconds=search_mc.refit_time_,
        tuning_seconds=elapsed,predict_seconds_per_10000=latency/len(X_test)*10000))
    mc_fitted[strategy]=search_mc.best_estimator_
    display(pd.DataFrame([mc_rows[-1]]))


def multiclass_results():
    global ax, class_report, fig, mc_pred, mc_table, mc_winner
    mc_table=pd.DataFrame(mc_rows); display(mc_table); mc_table.to_csv(RESULTS/'multiclass_comparison.csv',index=False)
    mc_winner=mc_table.sort_values('cv_macro_f1',ascending=False).iloc[0]['strategy']
    mc_pred=mc_fitted[mc_winner].predict(X_test)
    class_report=pd.DataFrame(classification_report(cat_test,mc_pred,output_dict=True,zero_division=0)).T
    display(class_report); class_report.to_csv(RESULTS/'per_class_metrics.csv')
    fig,ax=plt.subplots(figsize=(13,11))
    ConfusionMatrixDisplay.from_predictions(cat_test,mc_pred,normalize='true',xticks_rotation=90,ax=ax,colorbar=False,values_format='.2f')
    ax.grid(False)
    plt.title('Normalized multiclass confusion matrix: CV-selected strategy'); finish('08_multiclass_confusion')


def run_comparison():
    global best, comparison, winner
    comparison=pd.DataFrame(records).sort_values('cv_mean',ascending=False).reset_index(drop=True)
    display(comparison)
    winner=comparison.iloc[0]['model']; best=fitted[winner]


def roc():
    global ax, fig, name, score
    fig,ax=plt.subplots(figsize=(8,6))
    for name,score in scores.items(): RocCurveDisplay.from_predictions(y_test,score,name=name,ax=ax)
    ax.plot([0,1],[0,1],'k--'); plt.title('Held-out ROC curves'); finish('09_roc')


def class_recall():
    global recall_by_class
    recall_by_class=class_report.loc[sorted(cat_test.unique()),'recall']
    plt.figure(figsize=(10,5)); recall_by_class.sort_values().plot.barh(); plt.xlim(0,1)
    plt.xlabel('Recall'); plt.title('Per-class recall: CV-selected multiclass model'); finish('10_class_recall')


def accuracy_time():
    global _, j, row
    plt.figure(figsize=(11,6))
    for j,(_,row) in enumerate(comparison.iterrows()):
        plt.scatter(row.predict_seconds_per_10000,row.accuracy,s=65,
                    marker=['o','s','^','D','v','P','X','*'][j],label=row.model)
    plt.xscale('log'); plt.xlabel('Prediction seconds / 10,000 flows (log scale)'); plt.ylabel('Accuracy')
    plt.legend(loc='center left',bbox_to_anchor=(1.02,.5),frameon=True)
    plt.title('Accuracy versus prediction cost'); finish('11_accuracy_time')


def confusions():
    global ax, axes, fig, name, pred
    fig,axes=plt.subplots(2,4,figsize=(16,8))
    for ax,(name,pred) in zip(axes.ravel(),predictions.items()):
        ConfusionMatrixDisplay.from_predictions(y_test,pred,display_labels=['Benign','Attack'],ax=ax,colorbar=False)
        ax.grid(False); ax.set_title(name)
    finish('12_binary_confusions')


def loss_curves():
    global name
    plt.figure(figsize=(8,4))
    for name in ['Deep MLP','Deep Residual Network','Deep 1D CNN']:
        plt.plot(fitted[name].named_steps['model'].loss_curve_,label=name)
    plt.xlabel('Epoch (zero-based)'); plt.ylabel('Weighted training loss'); plt.legend(); finish('13_deep_loss')


def run_importance():
    global forest, importance, mask
    forest=fitted['Random Forest']
    mask=forest.named_steps['preprocess'].named_steps['constant'].get_support()
    importance=pd.Series(forest.named_steps['model'].feature_importances_,index=np.array(features)[mask]).sort_values(ascending=False)
    display(importance.head(15)); importance.to_csv(RESULTS/'feature_importance.csv')
    plt.figure(figsize=(9,5)); importance.head(15).sort_values().plot.barh(); plt.xlabel('Impurity importance'); finish('14_importance')


def feature_subset():
    global clone, reduced, top10
    from sklearn.base import clone
    top10=importance.head(10).index.tolist()
    reduced=clone(best).fit(X_train[top10],y_train)
    display(pd.DataFrame([dict(version='All features / validation',**metrics(y_val,best.predict(X_val))),
        dict(version='Top 10 / validation',**metrics(y_val,reduced.predict(X_val[top10])))]))


def single_feature():
    global feature, pred, single, stump, suspicious
    single=[]
    for feature in features:
        stump=DecisionTreeClassifier(max_depth=1,random_state=SEED).fit(X_train[[feature]],y_train)
        pred=stump.predict(X_val[[feature]])
        single.append({'feature':feature,'validation_accuracy':accuracy_score(y_val,pred),'validation_f1':f1_score(y_val,pred,zero_division=0)})
    single=pd.DataFrame(single).sort_values('validation_f1',ascending=False)
    display(single.head(10)); single.to_csv(RESULTS/'single_feature_screen.csv',index=False)
    suspicious=single.loc[single.validation_accuracy>=.99]


def error_analysis():
    global error_frame, hardest, winning_row
    error_frame=pd.DataFrame({'category':cat_test,'true':y_test,'predicted':predictions[winner]})
    error_frame['error']=error_frame.true!=error_frame.predicted
    display(error_frame.groupby('category').agg(support=('error','size'),binary_error_rate=('error','mean')))
    hardest=recall_by_class.idxmin(); winning_row=comparison.iloc[0]


def run_summary():
    global summary
    display(comparison[['model','precision','recall','f1','false_positive_rate']])
    summary={'selected_by':'mean training CV F1','binary_winner':winner,
        'multiclass_strategy':mc_winner,'training_rows':len(X_train),'test_rows':len(X_test),
        'binary_results':comparison.iloc[0].to_dict(),'kmeans':anomaly_metrics}
    (RESULTS/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
