"""Guard the clean-workspace boundary without importing model implementations."""
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class IndependenceTests(unittest.TestCase):
    def test_no_previous_reproduction_imports_or_dynamic_paths(self):
        for path in (ROOT / 'equation_pmcr').glob('*.py'):
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    self.assertFalse(any(n.name == 'pmcr' or n.name.startswith('pmcr.') for n in node.names), str(path))
                if isinstance(node, ast.ImportFrom):
                    self.assertFalse(node.module == 'pmcr' or (node.module or '').startswith('pmcr.'), str(path))
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    self.assertNotIn('/base/pmcr', node.value, str(path))
                    self.assertNotIn('base/pmcr/reproduction', node.value, str(path))


if __name__ == '__main__':
    unittest.main()
