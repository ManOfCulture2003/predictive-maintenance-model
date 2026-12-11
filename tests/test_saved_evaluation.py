import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import predictive_maintenance_model as model


class SavedEvaluationTests(unittest.TestCase):
    def test_saved_metrics_match_stdout_and_failed_replacement_preserves_them(self):
        args = ['--samples', '200', '--seed', '17']
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            model.main(args)
        expected = json.loads(stdout.getvalue())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'report.json'
            with contextlib.redirect_stdout(io.StringIO()):
                model.main(args + ['--output', str(path)])
            original = path.read_bytes()
            actual = json.loads(original)
            self.assertEqual(actual, expected)
            self.assertEqual(actual['train_rows'] + actual['test_rows'], 200)
            prior = actual['train_positive_count'] / actual['train_rows']
            positives = actual['test_positive_count']
            total = actual['test_rows']
            expected_loss = (positives * (1-prior)**2 + (total-positives) * prior**2) / total
            self.assertEqual(actual['class_prior_baseline']['brier_loss'], round(expected_loss, 4))
            for key in ('model', 'majority_baseline', 'class_prior_baseline'):
                result = actual[key]
                self.assertEqual(sum(map(sum, result['confusion_matrix'])), total)
                self.assertEqual(sum(result['confusion_matrix'][1]), positives)
                self.assertIn('average_precision', result)
            errors = io.StringIO()
            with patch.object(model.os, 'replace', side_effect=PermissionError('report locked')), contextlib.redirect_stderr(errors):
                with self.assertRaises(SystemExit) as raised:
                    model.main(['--samples', '200', '--seed', '18', '--output', str(path)])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn('Could not save report', errors.getvalue())
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(path.parent.iterdir()), [path])
