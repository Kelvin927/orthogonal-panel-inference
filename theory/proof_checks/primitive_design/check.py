"""Deterministic controls for the common-projector compatibility derivation.

No outcome model, fitted Lasso, random panel or estimated coverage is used.
Finite matrix examples check identities, not a concentration theorem or the
probability that a real dataset satisfies its assumptions.
"""
from fractions import Fraction
import json
from pathlib import Path
import unittest

import sympy as sp

HERE = Path(__file__).resolve().parent


def norm_squared(vector):
    return (vector.T*vector)[0]


def l1(vector):
    return sum(abs(value) for value in vector)


def walsh_rows(n=32, width=20):
    """Use nonconstant binary-character columns: exact, orthogonal fixtures."""
    return sp.Matrix(n, width, lambda row, column:
        (-1)**((int(row) & (int(column)+1)).bit_count() % 2))


class PrimitiveDesignChecks(unittest.TestCase):
    def test_bounded_nodewise_transformation_and_covariance(self):
        theta = sp.Matrix([sp.Rational(1, 3), -sp.Rational(1, 4), 0, 0])
        a = sp.eye(5)
        for column in range(4):
            a[0, column+1] = theta[column]
        inverse = sp.eye(5)-(a-sp.eye(5))
        self.assertEqual(a*inverse, sp.eye(5))
        sigma = a*a.T
        # ||theta||_1<=1 gives the conservative lower covariance bound 1/4.
        self.assertLessEqual(l1(theta), 1)
        lower_difference = sigma-sp.eye(5)/4
        for size in range(1, 6):
            self.assertGreater(lower_difference[:size, :size].det(), 0)
        raw = sp.Matrix([1, -1, 1, -1, 1])
        transformed = a*raw
        self.assertEqual(transformed[0]-(theta.T*transformed[1:, :])[0], raw[0])

    def test_kronecker_cone_embedding(self):
        time = sp.Matrix([sp.Rational(3, 5), sp.Rational(4, 5), 0, 0])
        b = sp.Matrix([1, -sp.Rational(1, 2), sp.Rational(1, 4), 0, 0])
        self.assertLessEqual(l1(b[1:, :]), 3*abs(b[0]))
        w = sp.kronecker_product(time, b)
        self.assertEqual(norm_squared(w), norm_squared(b))
        self.assertEqual(l1(w), l1(time)*l1(b))
        self.assertLessEqual(l1(w)**2, 16*4*norm_squared(w))
        z = sp.Matrix(4, 5, lambda row, col: sp.Rational(row-col, 7))
        stacked = sp.Matrix([z[row, col] for row in range(4) for col in range(5)])
        self.assertEqual((w.T*stacked)[0], (time.T*z*b)[0])

    def test_sorted_block_tail_bound_and_constant(self):
        # Sorted magnitudes and algebraic square roots avoid sampled evidence.
        vectors = [sp.Matrix([4, 3, 1, 1, sp.Rational(1, 2), sp.Rational(1, 3)]),
                   sp.Matrix([1, 1, 1, 1, 1, 0]),
                   sp.Matrix([4, 2, 1, sp.Rational(1, 2), 0, 0])]
        for vector in vectors:
            for k in [1, 2, 3, 4]:
                blocks = [vector[start:start+k, :] for start in range(0, len(vector), k)]
                tail = sum(sp.sqrt(norm_squared(block)) for block in blocks[1:])
                self.assertTrue(bool(sp.simplify(tail <= l1(vector)/sp.sqrt(k))))
        # For any admissible w, the deterministic reduction is (1+4)^2=25.
        self.assertEqual((1+4)**2, 25)
        self.assertEqual(1-25*sp.Rational(1, 50), sp.Rational(1, 2))

    def test_uniform_common_projection_gram_identity(self):
        raw = walsh_rows()
        self.assertEqual(raw.T*raw/32, sp.eye(20))
        a = sp.eye(5)
        a[0, 1], a[0, 2] = sp.Rational(1, 3), -sp.Rational(1, 4)
        sigma = a*a.T
        transformed = raw*sp.diag(a.T, a.T, a.T, a.T)
        covariance = transformed.T*transformed/32
        self.assertEqual(covariance, sp.kronecker_product(sp.eye(4), sigma))
        direction = sp.Matrix([sp.Rational(9999, 10001), sp.Rational(200, 10001), 0, 0])
        projections = [sp.diag(0, 1, 1, 1), sp.diag(0, 0, 1, 1),
                       sp.eye(4)-direction*direction.T-sp.diag(0, 0, 1, 0)]
        for pi in projections:
            self.assertEqual(pi*pi, pi)
            self.assertEqual(pi.T, pi)
            gram = sp.zeros(5)
            for t in range(4):
                for other in range(4):
                    gram += pi[t, other]*covariance[5*t:5*t+5, 5*other:5*other+5]/4
            self.assertEqual(gram, sp.trace(pi)*sigma/4)

    def test_unit_specific_projection_claim_would_be_false(self):
        records = [sp.Matrix([first, second]) for first in [-1, 1] for second in [-1, 1]]
        covariance = sum((z*z.T for z in records), sp.zeros(2))/4
        self.assertEqual(covariance, sp.eye(2))
        projected_sum = 0
        for z in records:
            pi = sp.eye(2)-z*z.T/2
            self.assertEqual(sp.trace(pi), 1)
            projected_sum += norm_squared(pi*z)
        self.assertEqual(projected_sum, 0)

    def test_factor_perturbation_budget_is_pathwise(self):
        raw = walsh_rows()
        direction = sp.Matrix([sp.Rational(9999, 10001), sp.Rational(200, 10001), 0, 0])
        pi = sp.eye(4)-direction*direction.T-sp.diag(0, 0, 1, 0)
        f = sp.Matrix([2, 0, 0, 0])
        leakage_squared = norm_squared(pi*f)/4
        b = sp.Matrix([1, -sp.Rational(1, 2), sp.Rational(1, 4), 0, 0])
        observed_squared_norm = 0
        for i in range(32):
            loading = (1+raw[i, 0]/2)*sp.ones(5, 1)
            observed_squared_norm += norm_squared(pi*f*(loading.T*b)[0])/(32*4)
        envelope = sp.Rational(3, 2)
        self.assertLessEqual(observed_squared_norm, leakage_squared*envelope**2*l1(b)**2)
        self.assertLessEqual(l1(b)**2, 16*norm_squared(b))

    def test_added_primitive_regime_is_not_old_max_entry_regime(self):
        log_rate = Fraction(1, 10)
        main, node = Fraction(1, 5), Fraction(7, 10)
        penalty = (log_rate-1)/2
        self.assertLess(main+log_rate-Fraction(1, 2), 0)
        self.assertLess(node+log_rate-1, 0)
        self.assertLess(node+log_rate-1, 0)  # Primitive RE budget.
        self.assertGreater(node+(log_rate-1)/2, 0)  # Old max-entry budget.
        self.assertLess(node+penalty+main/2+penalty, 0)  # Extra HAC budget.


def main():
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(PrimitiveDesignChecks))
    report = dict(status='PASS_SELECTED_PRIMITIVE_DESIGN_CONTROLS' if result.wasSuccessful() else 'FAIL',
        tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        fixture_type='deterministic rational matrices and exact algebraic inequalities',
        concentration_theorem_numerically_certified=False,
        joint_subGaussian_premise_verified_for_empirical_data=False,
        unit_specific_projection_extension_allowed=False,
        new_model_fits=0, new_random_panels=0, estimated_coverage=False,
        global_novelty_established=False, independent_proof_certification=False,
        broad_model_validity_established=False)
    (HERE/'check_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
