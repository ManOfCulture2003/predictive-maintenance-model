import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from predictive_maintenance_model import evaluate, main


class FalsePositiveRateTests(unittest.TestCase):
    def test_denominator_is_actual_negatives_not_all_rows(self):
        labels = [0, 0, 0, 1]
        result = evaluate(labels, [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertEqual(result['false_positive_rate'], 0.3333)
        self.assertEqual(evaluate(labels, [0]*4, [0.0]*4)['false_positive_rate'], 0.0)
        self.assertEqual(evaluate(labels, [1]*4, [1.0]*4)['false_positive_rate'], 1.0)

    def test_saved_rates_match_exported_holdout_predictions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'evaluation.json'
            with contextlib.redirect_stdout(io.StringIO()):
                main(['--samples', '200', '--include-predictions', '--output', str(path)])
            report = json.loads(path.read_text())
        for name in ('model', 'majority_baseline', 'class_prior_baseline'):
            with self.subTest(predictor=name):
                result = report[name]
                negatives = [row for row in result['predictions'] if row['actual'] == 0]
                expected = sum(row['predicted'] == 1 for row in negatives) / len(negatives)
                self.assertEqual(result['false_positive_rate'], round(expected, 4))
