"""Comparison tables and interpretations for the final notebook and report."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report
from threadpoolctl import threadpool_limits
import joblib


def eda_captions(cic,phishing):
    cic.EDA_CAPTIONS={'01_labels':f"Benign flows account for {cic.raw_counts['BENIGN']/cic.raw_counts.sum():.1%} of the raw archive. The log count scale exposes the much smaller attack categories.",
        '05_correlation':'The heatmap uses the 15 highest-variance training features. Strongly correlated measurements can duplicate information, so individual importance values should not be interpreted as causal effects.',
        '06_rate':'Traffic rates have long tails, so the display uses log compression and omits boxplot outliers. Overlapping class distributions mean a single rate threshold is not a complete detector.'}
    for number,feature in enumerate(['Flow Duration','Total Length of Fwd Packets','Total Fwd Packets'],start=2):
        med=cic.X_train.assign(traffic=np.where(cic.y_train==1,'Attack','Benign')).groupby('traffic')[feature].median()
        cic.EDA_CAPTIONS[f'{number:02d}_distribution']=f"Training median {feature}: benign {med['Benign']:.3g}, attack {med['Attack']:.3g}. Log compression exposes the long tail without removing class overlap."
    phishing.EDA_CAPTIONS={'01_classes':f"The raw dataset contains {phishing.raw_counts['Legitimate']:,} legitimate and {phishing.raw_counts['Phishing']:,} phishing URLs. Accuracy alone can hide errors in the smaller class.",
        '06_correlations':'Several webpage and derived URL features are correlated. These associations motivate grouped interpretation of features and the later derived-score ablation.'}
    for number,feature in enumerate(['URLLength','DomainLength','LineOfCode'],start=2):
        med=phishing.X_train.assign(label=phishing.y_train).groupby('label')[feature].median()
        phishing.EDA_CAPTIONS[f'{number:02d}_distribution']=f"Training median {feature}: legitimate {med[0]:.3g}, phishing {med[1]:.3g}. The distribution is measured within this dataset and is not a universal rule for phishing."
    rates=phishing.X_train.assign(label=phishing.y_train).groupby('label').IsHTTPS.mean()
    phishing.EDA_CAPTIONS['05_https']=f"HTTPS occurs in {rates[0]:.1%} of legitimate and {rates[1]:.1%} of phishing training examples. HTTPS protects transport; its presence does not establish that a website is legitimate."
    return pd.DataFrame([{'dataset':name,'figure':key,'interpretation':value}
                         for name,obj in [('CIC',cic),('PhiUSIIL',phishing)] for key,value in obj.EDA_CAPTIONS.items()])


def comparison_table(final):
    final=Path(final)
    parts=[]
    for dataset,folder in [('CIC-IDS2017','cic'),('PhiUSIIL','phishing')]:
        t=pd.read_csv(final/folder/'binary_comparison.csv').rename(columns={'cv_mean':'cv_f1_mean','cv_std':'cv_f1_std','predict_seconds_per_10000':'prediction_seconds_per_10000','tuning_seconds':'search_seconds'})
        t.insert(0,'dataset',dataset);parts.append(t)
    t=pd.read_csv(final/'unsw/test/comparison.csv').rename(columns={'best_hyperparameters':'best_parameters'})
    t.insert(0,'dataset','UNSW-NB15');parts.insert(0,t)
    cols=['dataset','model','best_parameters','cv_f1_mean','cv_f1_std','precision','recall','f1','false_positive_rate','roc_auc','accuracy','search_seconds','training_seconds','prediction_seconds_per_10000']
    table=pd.concat(parts,ignore_index=True)[cols]
    table.to_csv(final/'all_binary_models.csv',index=False)
    return table


def unsw_interpretation(train,test,final,figures):
    """Importance and category errors after training-only model selection."""
    from .unsw import features, groups
    final,figures=Path(final),Path(figures);figures.mkdir(parents=True,exist_ok=True)
    table=pd.read_csv(final/'unsw/test/comparison.csv')
    winner=table.sort_values('cv_f1_mean',ascending=False).iloc[0].model
    model=joblib.load(final/'unsw/models/final'/f'{winner}.joblib')
    # Grouped official-training validation for a separate interpretive fit;
    # the official test does not rank features or set model parameters.
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedGroupKFold,train_test_split
    X,y=features(train),train.label
    tr,va=next(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(X,y,groups(X)))
    sample,_=train_test_split(va,train_size=min(5000,len(va)-1),stratify=y.iloc[va],random_state=42)
    interpretive=clone(model)
    with threadpool_limits(limits=2):
        interpretive.fit(X.iloc[tr],y.iloc[tr])
        result=permutation_importance(interpretive,X.iloc[sample],y.iloc[sample],scoring='f1',n_repeats=3,random_state=42,n_jobs=1)
    importance=pd.DataFrame({'feature':X.columns,'mean_f1_drop':result.importances_mean,'std_f1_drop':result.importances_std}).sort_values('mean_f1_drop',ascending=False)
    importance.to_csv(final/'unsw/feature_importance.csv',index=False)
    plt.figure(figsize=(7,4));shown=importance.head(12).sort_values('mean_f1_drop');plt.barh(shown.feature,shown.mean_f1_drop);plt.xlabel('Training-validation F1 decrease after permutation');plt.tight_layout();plt.savefig(figures/'unsw_importance.png',dpi=180);plt.close()
    pred=pd.read_csv(final/'unsw/test'/f'{winner}_test_predictions.csv')
    errors=pd.DataFrame({'category':test.attack_cat,'truth':test.label,'prediction':pred.prediction.to_numpy()})
    errors['error']=errors.truth.ne(errors.prediction)
    errors['attack_flag']=errors.prediction.eq(1)
    by=errors.groupby('category').agg(rows=('error','size'),error_rate=('error','mean'),attack_flag_rate=('attack_flag','mean'))
    by.to_csv(final/'unsw/binary_errors_by_category.csv')
    return winner,importance,by


def operational_table(table,final):
    selected=table.sort_values('cv_f1_mean',ascending=False).groupby('dataset',sort=False).head(1).copy()
    selected['assumed_daily_records']=10_000_000
    selected['record_unit']=np.where(selected.dataset.eq('PhiUSIIL'),'URL','flow')
    selected['assumed_attack_prevalence']=.001
    selected['expected_false_alerts_per_day']=9_990_000*selected.false_positive_rate
    selected['expected_detected_attacks_per_day']=10_000*selected.recall
    selected['estimated_alert_precision']=selected.expected_detected_attacks_per_day/(selected.expected_false_alerts_per_day+selected.expected_detected_attacks_per_day)
    selected.to_csv(Path(final)/'operational_scenario.csv',index=False)
    return selected[['dataset','model','false_positive_rate','expected_false_alerts_per_day','expected_detected_attacks_per_day','estimated_alert_precision']]
