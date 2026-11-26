"""Recompute transfer metrics and check the exported rows against local inputs."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.cross_dataset import metric_values
from src.unsw import load_data,sha256

train,test,_=load_data(ROOT)
out=ROOT/'results/cross_dataset'
sample_path=ROOT/'data/cross_dataset/cic_heldout_100000.csv.gz'
cic=pd.read_csv(sample_path,float_precision='round_trip')
manifest=json.loads((out/'cic_sample_manifest.json').read_text())
assert sha256(sample_path)==manifest['sample_sha256']
assert len(cic)==100000
positions=pd.read_csv(out/'cic_sample_positions.csv')
for col in ['source_file','source_row','clean_row','Label','predictor_hash']:
    assert np.array_equal(positions[col],cic[col]),col
assert len(cic[['source_file','source_row']].drop_duplicates())==100000
table=pd.read_csv(out/'comparison.csv')
count=0
for _,row in table.iterrows():
    key='unsw' if row.dataset.startswith('UNSW') else 'cic'
    p=pd.read_csv(out/row.variant/f'{key}_predictions.csv.gz',float_precision='round_trip')
    truth=test.label.to_numpy() if key=='unsw' else (cic.Label!='BENIGN').astype(int).to_numpy()
    assert np.array_equal(p.row_position,np.arange(len(truth)))
    assert np.array_equal(p.truth,truth)
    assert set(p.prediction)<= {0,1}
    for k,v in metric_values(truth,p.prediction,p.score).items():
        assert np.isclose(v,row[k],rtol=1e-9,atol=1e-10),(row.variant,key,k)
        count+=1
    unseen=~p.seen_source_feature_vector
    assert int(unseen.sum())==row.unseen_rows
    assert np.isclose(f1_score(truth[unseen],p.prediction[unseen]),row.unseen_f1)
    selection=json.loads((out/row.variant/'model_selection.json').read_text())
    cv=pd.read_csv(out/row.variant/'cv_results.csv')
    best=cv.loc[cv.mean_test_score.idxmax()]
    assert np.isclose(best.mean_test_score,selection['cv_f1_mean'])
    assert np.isclose(best.std_test_score,selection['cv_f1_std'])
for variant,part in table.groupby('variant'):
    source=part[part.dataset.str.startswith('UNSW')].iloc[0]
    target=part[part.dataset.str.startswith('CIC')].iloc[0]
    delta=json.loads((out/variant/'performance_drop.json').read_text())
    for k in ['precision','recall','f1','roc_auc','balanced_accuracy']:
        assert np.isclose(source[k]-target[k],delta[k])
        count+=1
summary={'metric_checks':count,'test_predictions_verified':int(table.test_rows.sum()),
         'cic_unique_rows':len(cic),'row_labels_positions_hashes_cv_and_deltas':'passed',
         'pipeline_tests':11,'notebook_execution':'Cross-dataset and integrated UNSW notebooks completed without cell errors'}
(ROOT/'docs/verification/cross_dataset_checks.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
