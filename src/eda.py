"""Six required plots using development-training rows only; captions use observed values."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from .unsw import NUMERIC

def make_plots(df, folder):
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=True)
    captions=[]
    def finish(name,caption):
        plt.tight_layout(); plt.savefig(folder/f'{name}.png',dpi=160,bbox_inches='tight')
        plt.show(); plt.close(); captions.append({'figure':name,'interpretation':caption})
        print(caption)
    counts=df.attack_cat.value_counts()
    plt.figure(figsize=(10,4)); counts.plot.bar(logy=True,color='#257c94')
    plt.ylabel('Flows (log scale)'); plt.title('Attack categories — development training only')
    finish('01_attack_categories',f'{counts.idxmax()} has the most rows ({counts.max():,}); {counts.idxmin()} has the fewest ({counts.min():,}). Rare categories need per-class recall rather than accuracy alone.')
    counts=df.label.map({0:'Normal',1:'Attack'}).value_counts()
    plt.figure(figsize=(6,4)); counts.plot.bar(color=['#257c94','#df8a42'])
    plt.ylabel('Flows'); plt.title('Binary label balance')
    finish('02_binary_balance',f'Attack prevalence is {df.label.mean():.1%} in these development rows. This prevalence is dataset-specific and should not be treated as a deployment base rate.')
    for number,col,unit in [(3,'dur','seconds'),(4,'sbytes','source bytes'),(5,'spkts','source packets')]:
        clean=df[[col,'label']].replace([np.inf,-np.inf],np.nan).dropna()
        if (clean[col]<0).any(): raise ValueError(f'Negative {col}; inspect data quality before log transform')
        plot=clean.assign(value=np.log1p(clean[col]),traffic=clean.label.map({0:'Normal',1:'Attack'}))
        plt.figure(figsize=(8,4)); sns.histplot(data=plot,x='value',hue='traffic',stat='density',common_norm=False,element='step',bins=50)
        plt.xlabel(f'log(1 + {unit})'); plt.title(f'{col} by label')
        med=clean.groupby('label')[col].median()
        finish(f'{number:02d}_{col}',f'Median {col}: normal={med.get(0,float("nan")):.3g}, attack={med.get(1,float("nan")):.3g}. The log view makes long tails visible; overlap means this feature alone may not separate the classes.')
    corr=df[NUMERIC].replace([np.inf,-np.inf],np.nan).corr()
    plt.figure(figsize=(14,12)); sns.heatmap(corr,vmin=-1,vmax=1,cmap='vlag',xticklabels=True,yticklabels=True)
    plt.title('Numeric predictor correlations (targets and ID excluded)')
    vals=corr.where(np.triu(np.ones(corr.shape),1).astype(bool)).stack()
    strongest=vals.abs().idxmax()
    finish('06_correlations',f'The strongest absolute pairwise correlation is {strongest[0]} / {strongest[1]} (r={vals.loc[strongest]:.3f}). Correlation can reveal redundant measurements but does not prove causation or leakage.')
    pd.DataFrame(captions).to_csv(folder/'captions.csv',index=False)
    return pd.DataFrame(captions)
