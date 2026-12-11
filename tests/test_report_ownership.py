import unittest

from predictive_maintenance_model import FEATURE_NAMES, run_experiment


class ReportOwnershipTests(unittest.TestCase):
    def test_editing_returned_feature_names_does_not_change_later_experiments(self):
        original = FEATURE_NAMES.copy()
        try:
            first = run_experiment(200, 42)
            second = run_experiment(200, 42)
            first['feature_names'].append('caller annotation')
            self.assertEqual(FEATURE_NAMES, original)
            self.assertEqual(second['feature_names'], original)
            self.assertEqual(run_experiment(200, 42), second)
        finally:
            FEATURE_NAMES[:] = original
