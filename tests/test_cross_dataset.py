import unittest
import numpy as np
import pandas as pd
from src.cross_dataset import common_features, make_pipeline, metric_values, FEATURES


class TransferTests(unittest.TestCase):
    def test_units_totals_and_recomputed_rates(self):
        unsw=pd.DataFrame({'dur':[2.,0.], 'spkts':[3,1], 'dpkts':[5,0],
                           'sbytes':[30,10], 'dbytes':[50,0], 'label':[1,0],
                           'rate':[999.,999.]})
        cic=pd.DataFrame({'Flow Duration':[2000000.,0.], 'Total Fwd Packets':[5,0],
                          'Total Backward Packets':[3,1], 'Total Length of Fwd Packets':[50,0],
                          'Total Length of Bwd Packets':[30,10], 'Label':['BENIGN','Attack'],
                          'Flow Packets/s':[999.,999.]})
        a=common_features(unsw,'unsw');b=common_features(cic,'cic')
        pd.testing.assert_frame_equal(a,b)
        self.assertEqual(a.loc[0,'packets_per_s'],4.)
        self.assertEqual(a.loc[0,'bytes_per_s_proxy'],40.)
        self.assertTrue(np.isnan(a.loc[1,'packets_per_s']))
        self.assertEqual(list(a),FEATURES)

    def test_invalid_measurements_and_unknown_dataset(self):
        a=pd.DataFrame({'dur':[-1,np.inf], 'spkts':[1,2], 'dpkts':[0,0],
                        'sbytes':[1,2], 'dbytes':[0,0]})
        x=common_features(a,'unsw')
        self.assertTrue(x.duration_s.isna().all())
        self.assertTrue(x.packets_per_s.isna().all())
        with self.assertRaises(ValueError):common_features(a,'other')

    def test_target_does_not_change_fitted_preprocessing(self):
        train=pd.DataFrame({'a':[0.,1.,2.,3.,np.nan,5.], 'b':[1.,2.,3.,4.,5.,6.]})
        model=make_pipeline().set_params(model__n_estimators=5)
        model.fit(train,[0,0,0,1,1,1])
        median=model.named_steps['impute'].statistics_.copy()
        mean=model.named_steps['scale'].mean_.copy()
        model.predict(pd.DataFrame({'a':[1e12,np.nan], 'b':[1e13,1e14]}))
        np.testing.assert_array_equal(median,model.named_steps['impute'].statistics_)
        np.testing.assert_array_equal(mean,model.named_steps['scale'].mean_)

    def test_metric_positive_class_and_fpr(self):
        r=metric_values(np.array([0,0,1,1]),np.array([0,1,0,1]),np.array([.1,.8,.3,.9]))
        self.assertEqual(r['false_positive_rate'],.5)
        self.assertEqual(r['recall'],.5)
        self.assertEqual(r['f1'],.5)
        self.assertEqual(r['roc_auc'],.75)


if __name__=='__main__':unittest.main()
