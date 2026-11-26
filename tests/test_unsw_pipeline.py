"""Synthetic checks only: fixture scores are not project results."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from src.unsw import FEATURES, NUMERIC, CATEGORICAL, features, preprocessor, groups, development_split, load_one, audit
from src.models import specifications, tune, evaluate

def fixture(n=180,seed=42):
    rng=np.random.default_rng(seed)
    data={c:rng.uniform(0,10,n) for c in NUMERIC}
    for c in CATEGORICAL: data[c]=rng.choice(['a','b','-'],n)
    data['id']=np.arange(n)+1
    data['label']=np.arange(n)%2
    data['attack_cat']=np.where(data['label']==0,'Normal','Exploits')
    return pd.DataFrame(data)

class PipelineTests(unittest.TestCase):
    def test_identifiers_targets_excluded(self):
        x=features(fixture())
        self.assertEqual(list(x),FEATURES)
        self.assertFalse(set(x)&{'id','label','attack_cat'})

    def test_unknown_categories_and_fold_local_scaling(self):
        train=fixture(); test=fixture(30,seed=10)
        train.loc[0,'dur']=np.inf
        test.loc[:,'proto']='unseen'; test.loc[:,'dur']=1e9
        pipe=Pipeline([('preprocess',preprocessor()),('model',LogisticRegression(max_iter=500))])
        pipe.fit(features(train),train.label)
        scaler=pipe.named_steps['preprocess'].named_transformers_['numeric'].named_steps['scale']
        before=scaler.mean_.copy()
        self.assertEqual(len(pipe.predict(features(test))),30)
        np.testing.assert_array_equal(before,scaler.mean_)
        self.assertLess(scaler.mean_[NUMERIC.index('dur')],20)
        self.assertTrue(np.isfinite(pipe.named_steps['preprocess'].transform(features(test))).all())

    def test_duplicates_stay_together_and_overlap_is_disclosed(self):
        base=fixture(); train=pd.concat([base,base.iloc[:25]],ignore_index=True)
        tr,va=development_split(train)
        self.assertFalse(set(groups(features(train.iloc[tr])))&set(groups(features(train.iloc[va]))))
        result=audit(train,base.iloc[:10])
        self.assertEqual(result['test_rows_with_predictors_seen_in_train'],10)
        self.assertEqual(result['training_duplicate_predictor_rows'],25)

    def test_loader_rejects_wrong_counts_schema_and_labels(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'training.csv'; df=fixture(); df.to_csv(p,index=False)
            with self.assertRaises(ValueError): load_one(p,'training')
            self.assertEqual(len(load_one(p,'training',strict=False)),len(df))
            df.loc[0,'label']=1; df.to_csv(p,index=False)
            with self.assertRaises(ValueError): load_one(p,'training',strict=False)
            df=fixture().assign(timestamp='unexpected'); df.to_csv(p,index=False)
            with self.assertRaises(ValueError): load_one(p,'training',strict=False)

    def test_all_eight_models_fit_and_score(self):
        train,test=fixture(),fixture(40,seed=19)
        for name,(model,grid) in specifications().items():
            with self.subTest(model=name):
                pipe=Pipeline([('preprocess',preprocessor()),('model',model)])
                pipe.fit(features(train),train.label)
                self.assertEqual(len(pipe.predict(features(test))),len(test))
                self.assertTrue(grid)

    def test_search_and_heldout_exports(self):
        with tempfile.TemporaryDirectory() as d:
            train,test=fixture(),fixture(40,seed=19)
            record=tune(train,['logistic_regression'],Path(d)/'models',mode='final',folds=3)
            self.assertEqual(record.iloc[0].training_rows,len(train))
            result=evaluate(train,test,['logistic_regression'],Path(d)/'models',Path(d)/'test')
            self.assertEqual(result.iloc[0].test_rows,len(test))
            self.assertAlmostEqual(result.iloc[0].false_positive_rate,result.iloc[0].fp/(result.iloc[0].fp+result.iloc[0].tn))
            for key in ['precision','recall','f1','roc_auc','false_positive_rate']:
                self.assertTrue(0<=result.iloc[0][key]<=1)
            self.assertTrue((Path(d)/'test/comparison.csv').exists())
            self.assertTrue((Path(d)/'test/roc_curves.png').exists())

    def test_development_cannot_open_test_and_cap_enforced(self):
        with tempfile.TemporaryDirectory() as d:
            train=fixture(); tune(train,['naive_bayes'],d,mode='development',folds=3)
            with self.assertRaises(ValueError): evaluate(train,fixture(40),['naive_bayes'],d,Path(d)/'test')
            with self.assertRaises(ValueError): tune(train,['svm'],d,slow_cap=50001)

if __name__=='__main__': unittest.main()
