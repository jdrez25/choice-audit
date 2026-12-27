import itertools
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import root
from scipy.special import softmax

from audit import SUGGESTED, TERMS, contributions, design, load, variants
from logit import fit, objective


class TestConditionalLogit(unittest.TestCase):
    def setUp(self):
        rows, self.counts = load()
        self.x = design(rows, set())

    def test_derivatives(self):
        beta = np.linspace(-1.2, 0.9, self.x.shape[2])

        def evaluate(b):
            return objective(b, self.x, self.counts, 0.7)

        _, grad, hess = evaluate(beta)
        step = 1e-5
        for i, direction in enumerate(np.eye(len(beta))):
            plus = evaluate(beta + step * direction)
            minus = evaluate(beta - step * direction)
            self.assertAlmostEqual(grad[i], (plus[0] - minus[0]) / (2 * step), places=7)
            assert_allclose(hess[:, i], (plus[1] - minus[1]) / (2 * step), atol=1e-8)

    def test_large_scores_with_zero_counts(self):
        x = np.array([[[1.0], [-1.0]], [[-1.0], [1.0]]])
        counts = np.array([[1, 0], [1, 0]])
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            loss, grad, hess = objective(np.array([1000.0]), x, counts, 1.0)
        self.assertEqual(loss, 502000)
        assert_allclose(grad, [1002])
        assert_allclose(hess, [[1]])

    def test_set_offsets_and_relabeling(self):
        beta = fit(self.x, self.counts)
        offsets = np.arange(4)[:, None, None] * 1234
        shifted = fit(self.x[:, ::-1] + offsets, self.counts[:, ::-1])
        assert_allclose(beta, shifted, atol=1e-8)

    def test_penalty_uses_total_loss(self):
        assert_allclose(fit(self.x, self.counts), fit(self.x, self.counts * 2, 2), atol=1e-8)

    def test_gradient_tolerance_on_random_sets(self):
        rng = np.random.default_rng(77)
        for _ in range(100):
            x = rng.normal(size=(10, 4, 6))
            counts = rng.multinomial(10, [0.5, 0.2, 0.2, 0.1], size=10)
            beta = fit(x, counts)
            _, grad, _ = objective(beta, x, counts, 1)
            # The public objective uses the original, uncentered features.
            self.assertLessEqual(np.max(np.abs(grad)), 1e-8 + 1e-12)

    def test_bad_inputs_and_iteration_limit(self):
        for bad in (-self.counts, self.counts / 2, self.counts[:-1], self.counts * 0):
            with self.assertRaises(ValueError):
                fit(self.x, bad)
        with self.assertRaises(ValueError):
            fit(self.x, self.counts, penalty=0)
        with self.assertRaises(ArithmeticError):
            fit(self.x, self.counts, max_iter=1)


class TestReconstruction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.counts = load()
        cls.estimates = variants(cls.rows, cls.counts)

    def test_malformed_profiles(self):
        header, *rows = Path(__file__).with_name("profiles.csv").read_text().splitlines()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "profiles.csv"
            for first, second in [(header + ",minutes", rows[0] + ",60"),
                                  (header, rows[0] + ",60"),
                                  (header, rows[0].rsplit(",", 1)[0])]:
                path.write_text("\n".join([first, second, *rows[1:]]), encoding="utf-8")
                with self.subTest(header=first, row=second), self.assertRaises(ValueError):
                    load(path)

    def test_choice_counts_cannot_wrap_to_twenty(self):
        lines = Path(__file__).with_name("profiles.csv").read_text().splitlines()
        # Four such counts sum to 2**64 + 20, which wraps to 20 in int64.
        for i in range(1, 5):
            fields = lines[i].split(",")
            fields[1] = str(2**62 + 5)
            lines[i] = ",".join(fields)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "profiles.csv"
            path.write_text("\n".join(lines), encoding="utf-8")
            with self.assertRaises(ValueError):
                load(path)

    def test_published_contributions(self):
        j = TERMS.index("in_person")
        changes = contributions(self.estimates)
        for profile, expected in {4: -0.1709, 12: -0.3804, 13: -0.1868, 14: -0.0913}.items():
            self.assertAlmostEqual(changes[profile][j], expected, places=4)
        drop = self.estimates[frozenset(SUGGESTED)][j] - self.estimates[frozenset()][j]
        self.assertAlmostEqual(drop, -0.8294, places=4)
        self.assertEqual(round(100 * changes[12][j] / drop), 46)

    def test_documented_versions(self):
        self.assertEqual(len(self.estimates), 16)
        self.assertEqual(self.counts.sum(), 80)
        for changed, coefficient in [(set(), 1.304), (SUGGESTED, 0.474), ({12}, 1.143)]:
            beta = self.estimates[frozenset(changed)]
            self.assertAlmostEqual(beta[TERMS.index("in_person")], coefficient, places=3)
        with self.assertRaises(ValueError):
            design(self.rows, {10})

    def test_penalty_sensitivity(self):
        estimates = variants(self.rows, self.counts, 0.1)
        key = frozenset(SUGGESTED)
        j = TERMS.index("in_person")
        self.assertAlmostEqual(estimates[key][j], -0.632, places=3)
        self.assertGreater(min(b[j] for b in self.estimates.values()), 0)
        fitted = np.array(list(self.estimates.values()))
        self.assertEqual(np.sum((fitted.min(0) < 0) & (fitted.max(0) > 0)), 5)

    def test_independent_score_equations(self):
        for changed, beta in self.estimates.items():
            x = design(self.rows, changed)
            contrasts = x - x.mean(axis=1, keepdims=True)
            self.assertEqual(np.linalg.matrix_rank(contrasts.reshape(16, -1)), len(beta))

            def score(b):
                total = -b.copy()  # penalty = 1
                for alternatives, observed in zip(x, self.counts):
                    predicted = observed.sum() * softmax(alternatives @ b)
                    total += (observed - predicted) @ alternatives
                return total

            ref = root(score, np.zeros_like(beta), tol=1e-10)
            self.assertTrue(ref.success, ref.message)
            assert_allclose(beta, ref.x, atol=1e-8, rtol=0)

    def test_subset_weights_match_all_24_orders(self):
        effects = contributions(self.estimates)
        direct = {i: [] for i in SUGGESTED}
        for order in itertools.permutations(SUGGESTED):
            before = frozenset()
            for i in order:
                after = before | {i}
                direct[i].append(self.estimates[after] - self.estimates[before])
                before = after
        for i in SUGGESTED:
            assert_allclose(effects[i], np.mean(direct[i], axis=0), atol=1e-12)
        delta = self.estimates[frozenset(SUGGESTED)] - self.estimates[frozenset()]
        assert_allclose(sum(effects.values()), delta, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
