import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from predictive_maintenance_model import main, run_experiment


class PredictionEvidenceTests(unittest.TestCase):
    def test_optional_saved_rows_reconcile_to_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'evaluation.json'
            with contextlib.redirect_stdout(io.StringIO()):
                main(['--samples', '200', '--include-predictions', '--output', str(path)])
            report = json.loads(path.read_text())
        for name in ('model', 'majority_baseline', 'class_prior_baseline'):
            result = report[name]
            rows = result['predictions']
            self.assertEqual(len(rows), report['test_rows'])
            matrix = [[0,0],[0,0]]
            for row in rows:
                matrix[row['actual']][row['predicted']] += 1
                self.assertTrue(0 <= row['probability'] <= 1)
            self.assertEqual(matrix, result['confusion_matrix'])
            accuracy = sum(r['actual'] == r['predicted'] for r in rows) / len(rows)
            brier = sum((r['actual']-r['probability'])**2 for r in rows) / len(rows)
            self.assertEqual(round(accuracy,4), result['accuracy'])
            self.assertEqual(round(brier,4), result['brier_loss'])
        compact = run_experiment(200)
        for name in ('model','majority_baseline','class_prior_baseline'):
            self.assertNotIn('predictions',compact[name])
            expanded = report[name].copy()
            expanded.pop('predictions')
            self.assertEqual(expanded,compact[name])
