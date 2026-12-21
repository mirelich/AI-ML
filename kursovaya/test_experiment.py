import unittest
import numpy as np
import pandas as pd
from experiment import ROOT, load, split, models, validate, evaluate


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.z, cls.g = load()
        cls.dev, cls.test = split(cls.x, cls.g)

    def test_roundtrip(self):
        target = pd.read_csv(ROOT / 'forestfires.csv').area
        np.testing.assert_allclose(np.expm1(self.z), target)

    def test_partition(self):
        a, b = self.dev, self.test
        self.assertFalse(set(self.g[a]) & set(self.g[b]))
        np.testing.assert_array_equal(np.sort(np.r_[a, b]), np.arange(517))

    def test_test_target_isolation(self):
        _, ref = validate(self.x, self.z, self.g, self.dev)
        changed = self.z.copy()
        changed[self.test] += 10
        _, other = validate(self.x, changed, self.g, self.dev)
        pd.testing.assert_frame_equal(ref, other)

    def test_folds(self):
        df = pd.read_csv(ROOT / 'folds.csv')
        self.assertEqual(len(df), 25 * len(list(models())))
        self.assertTrue(df.groupby(['model', 'param']).size().eq(25).all())
        self.assertTrue(np.isfinite(df[['train', 'valid']]).all().all())

    def test_metrics(self):
        pred = pd.read_csv(ROOT / 'predictions.csv')
        stats = pd.read_csv(ROOT / 'validation.csv')
        _, actual = evaluate(self.x, self.z, self.dev, self.test, stats)
        expected = pd.read_csv(ROOT / 'test.csv')
        np.testing.assert_array_equal(pred.row, self.test + 1)
        for row in expected.itertuples():
            err = pred[row.model] - np.log1p(pred.area)
            self.assertAlmostEqual(np.sqrt(np.mean(err ** 2)), row.test)
        pd.testing.assert_frame_equal(actual, expected, rtol=1e-6)


if __name__ == '__main__':
    unittest.main(verbosity=2)
