import unittest
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from model import FEATURES, NUMERIC, CATEGORY, EXCLUDED, temporal_split, make_pipeline, threshold_for_f1
class TestModel(unittest.TestCase):
    def test_schema_excludes_leakage(self):
        self.assertTrue(set(FEATURES).isdisjoint(EXCLUDED))
        self.assertNotIn("y",FEATURES)
    def test_temporal_order(self):
        X=pd.DataFrame({"row":range(100)})
        y=pd.Series(range(100))
        splits=temporal_split(X,y)
        self.assertEqual([len(x) for x,_ in splits],[70,15,15])
        self.assertEqual(splits[1][0].row.iloc[0],70)
        self.assertEqual(splits[2][0].row.iloc[-1],99)
    def test_unseen_category_preprocessing(self):
        df=pd.DataFrame({**{c:list(range(12)) for c in NUMERIC},**{c:["a","b"]*6 for c in CATEGORY}})
        pipe=make_pipeline(LogisticRegression()).fit(df,[0,1]*6)
        row=df.iloc[[0]].copy(); row["month"]="unseen"
        score=pipe.predict_proba(row)[0,1]
        self.assertTrue(0<=score<=1)
    def test_threshold(self):
        threshold=threshold_for_f1([0,0,1,1],np.array([.1,.2,.8,.9]))
        self.assertTrue(.2 < threshold <= .8)
if __name__=="__main__":unittest.main()
