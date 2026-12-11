import unittest
from unittest.mock import patch
import numpy as np
from sklearn.dummy import DummyClassifier
import predictive_maintenance_model as app


class HoldoutIsolationTests(unittest.TestCase):
    def test_changed_holdout_labels_do_not_refit_baseline_priors(self):
        X, y = app.make_demo_data(200, 42)
        train_X, test_X, train_y, test_y = app.train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y)
        fitted = []
        class RecordedDummy(DummyClassifier):
            def fit(self, X, y, **kwargs):
                result = super().fit(X, y, **kwargs)
                fitted.append(self)
                return result
        for labels in (test_y, 1 - test_y):
            with patch.object(app, 'train_test_split', return_value=(train_X, test_X, train_y, labels)), patch.object(app, 'DummyClassifier', RecordedDummy):
                report = app.run_experiment(200, 42)
            p = train_y.mean()
            expected = np.mean((labels - p)**2)
            self.assertEqual(report['class_prior_baseline']['brier_loss'], round(float(expected), 4))
            self.assertEqual(report['class_prior_baseline']['average_precision'], round(float(labels.mean()), 4))
        self.assertEqual(len(fitted), 4)
        for baseline in fitted:
            np.testing.assert_allclose(baseline.class_prior_, [1 - train_y.mean(), train_y.mean()])
