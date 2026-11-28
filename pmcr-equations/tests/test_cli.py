import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from equation_pmcr.cli import audit_upstream, main
from equation_pmcr.registry import AXES, UPSTREAM_COMMIT

ROOT = Path(__file__).resolve().parents[1]


class CliTests(unittest.TestCase):
    def test_pinned_author_tree_is_clean(self):
        report = audit_upstream()
        self.assertEqual(report['commit'], UPSTREAM_COMMIT)
        self.assertTrue(report['clean'])
        self.assertIn('models/alpmodule.py', report['files_sha256'])

    def test_default_plan_does_not_import_torch(self):
        code = "import sys; from equation_pmcr.cli import main; main([]); assert 'torch' not in sys.modules; assert 'torchvision' not in sys.modules"
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['schema'], 'pmcr-equation-interpretations-v1')

    def test_training_plan_loads_no_torch_images_or_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'not-created'
            argv = ['train', '--choices', str(ROOT / 'examples/standard-sinkhorn.json'),
                    '--protocol', str(ROOT / 'examples/protocol.json'),
                    '--episodes', str(ROOT / 'examples/gt-manifest.example.json'),
                    '--out', str(out), '--stage', 'gt', '--pcm', 'off', '--crr', 'off', '--dice', 'off',
                    '--steps', '1', '--seed', '1234', '--momentum', '.9', '--weight-decay', '.0005', '--max-seconds', '30']
            code = f"import sys; from equation_pmcr.cli import main; main({argv!r}); assert 'torch' not in sys.modules"
            result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report['execution'], 'none')
            self.assertEqual(report['class_roles']['novel_classes'], [2])
            self.assertFalse(out.exists())

    def test_plan_is_exclusive_and_reports_unsupported_gradient(self):
        with tempfile.TemporaryDirectory() as temp:
            choices = Path(temp) / 'choices.json'
            out = Path(temp) / 'plan.json'
            choices.write_text(json.dumps({k: v[0].name for k, v in AXES.items()}))
            self.assertEqual(main(['plan', '--choices', str(choices), '--out', str(out)]), 0)
            report = json.loads(out.read_text())
            self.assertEqual(report['execution'], 'none')
            self.assertTrue(any('UNSUPPORTED' in item for item in report['capabilities']))
            before = out.read_bytes()
            with self.assertRaises(FileExistsError):
                main(['plan', '--choices', str(choices), '--out', str(out)])
            self.assertEqual(before, out.read_bytes())


if __name__ == '__main__':
    unittest.main()
