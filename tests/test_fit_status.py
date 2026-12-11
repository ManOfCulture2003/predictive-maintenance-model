import unittest
import warnings
from unittest.mock import patch

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
import predictive_maintenance_model as app


class FitStatusTests(unittest.TestCase):
    def test_iteration_limit_is_reported_and_warning_remains_visible(self):
        with patch.object(app, 'LogisticRegression', return_value=LogisticRegression(max_iter=1, random_state=42)):
            with warnings.catch_warnings(record=True) as observed:
                warnings.simplefilter('always')
                report = app.run_experiment(200)
        self.assertTrue(any(issubclass(item.category, ConvergenceWarning) for item in observed))
        self.assertEqual(report['fit_status'], {
            'convergence_warning': True, 'iterations': [1], 'max_iterations': 1})

    def test_normal_fit_records_actual_iterations(self):
        report = app.run_experiment(200)
        status = report['fit_status']
        self.assertFalse(status['convergence_warning'])
        self.assertEqual(status['max_iterations'], 1000)
        self.assertTrue(all(0 < count < 1000 for count in status['iterations']))
