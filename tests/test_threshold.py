import contextlib
import io
import json
import unittest
from unittest.mock import patch

import predictive_maintenance_model as app


class ThresholdTests(unittest.TestCase):
    def test_invalid_thresholds_stop_before_data_generation(self):
        for value in (True, None, '0.5', 0, 1, -0.1, float('nan'), float('inf')):
            with self.subTest(value=value), patch.object(app, 'make_demo_data') as data:
                with self.assertRaisesRegex(ValueError, 'threshold'):
                    app.run_experiment(threshold=value)
                data.assert_not_called()

    def test_threshold_changes_decisions_not_training_or_baselines(self):
        low = app.run_experiment(200, include_predictions=True, threshold=0.2)
        high = app.run_experiment(200, include_predictions=True, threshold=0.8)
        for name in ('majority_baseline', 'class_prior_baseline'):
            self.assertEqual(low[name], high[name])
        for a, b in zip(low['model']['predictions'], high['model']['predictions']):
            self.assertEqual(a['probability'], b['probability'])
            self.assertEqual(a['actual'], b['actual'])
            self.assertEqual(a['predicted'], int(a['probability'] > 0.2))
            self.assertEqual(b['predicted'], int(b['probability'] > 0.8))
        self.assertGreater(low['model']['recall'], high['model']['recall'])
        self.assertGreaterEqual(low['model']['false_positive_rate'], high['model']['false_positive_rate'])

    def test_cli_records_threshold_and_default_remains_half(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            app.main(['--samples', '200', '--threshold', '0.3'])
        self.assertEqual(json.loads(output.getvalue())['model_decision_threshold'], 0.3)
        self.assertEqual(app.run_experiment(200), app.run_experiment(200, threshold=0.5))
