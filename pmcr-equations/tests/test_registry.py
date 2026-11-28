import itertools
import sys
import unittest

from equation_pmcr.registry import (
    AXES,
    interpretation_id,
    interpretation_matrix,
    registry_document,
    validate_choices,
)


class RegistryTests(unittest.TestCase):
    def test_matrix_is_exhaustive_unique_and_unexecuted(self):
        matrix = list(interpretation_matrix())
        expected = list(itertools.product(*(tuple(c.name for c in v) for v in AXES.values())))
        self.assertEqual(len(matrix), len(expected))
        self.assertEqual(len({v['id'] for v in matrix}), len(expected))
        self.assertTrue(all(v['status'] == 'unexecuted' for v in matrix))
        self.assertEqual(registry_document()['matrix_size'], len(matrix))

    def test_requires_every_decision_and_rejects_unknown(self):
        with self.assertRaises(ValueError):
            validate_choices({})
        choices = {k: v[0].name for k, v in AXES.items()}
        self.assertEqual(validate_choices(choices), choices)
        choices['normalizer'] = 'invented'
        with self.assertRaises(ValueError):
            validate_choices(choices)

    def test_id_is_order_independent(self):
        choices = {k: v[0].name for k, v in AXES.items()}
        self.assertEqual(interpretation_id(choices), interpretation_id(dict(reversed(list(choices.items())))))

    def test_equation_constants_not_adaptation_knobs(self):
        spec = registry_document()
        self.assertFalse(spec['fixed_equations']['operand_normalization'])
        self.assertEqual(spec['fixed_equations']['lambda_be'], .5)
        self.assertEqual(spec['fixed_equations']['transport_mass'], 1.)
        self.assertIn('CE-instead-of-CE/C', spec['excluded_adaptations'])


if __name__ == '__main__':
    unittest.main()
