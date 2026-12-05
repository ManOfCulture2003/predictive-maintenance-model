import contextlib
import io
import json
import platform
import unittest
from importlib.metadata import version

from predictive_maintenance_model import main


class VersionMetadataTests(unittest.TestCase):
    def test_cli_reports_actual_runtime_versions_with_evaluation(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            main(['--samples', '200', '--seed', '42'])
        report = json.loads(output.getvalue())
        self.assertEqual(report['software_versions'], {
            'python': platform.python_version(),
            'numpy': version('numpy'),
            'scipy': version('scipy'),
            'scikit-learn': version('scikit-learn'),
        })
        self.assertEqual(report['seed'], 42)
        self.assertEqual(report['train_rows'] + report['test_rows'], 200)
