"""Selected exact controls for uniform residual transfer and rate separation.

These are symbolic/deterministic checks, not a proof assistant, fitted model,
coverage experiment or independent review of the complete theorem.
"""
from fractions import Fraction
import itertools
import json
from pathlib import Path
import unittest

import sympy as sp

HERE = Path(__file__).resolve().parent


class UniformTransferChecks(unittest.TestCase):
    def test_old_budget_can_fail_while_new_budgets_vanish(self):
        log_rate, main, node = Fraction(1, 10), Fraction(3, 10), Fraction(3, 4)
        penalty = (log_rate-1)/2
        self.assertLess(main+log_rate-Fraction(1, 2), 0)
        self.assertLess(node+log_rate-1, 0)
        self.assertEqual(node+penalty+main/2+penalty, 0)  # Old U3 term.
        self.assertLess(main+penalty, 0)  # New uniform main residual rate.
        self.assertLess(node/2+penalty, 0)  # Global nodewise prediction rate.
        self.assertGreater(node+penalty, 0)  # Nodewise L1 need not be consistent.

    def test_uniform_score_error_bound_is_pathwise(self):
        r = sp.Matrix([[1, 2], [3, -1], [-2, 4], [1, -3]])
        a = sp.Matrix([[sp.Rational(1, 100), -sp.Rational(1, 200)],
                       [-sp.Rational(1, 300), sp.Rational(1, 500)],
                       [0, sp.Rational(1, 100)], [-sp.Rational(1, 100), 0]])
        maximum_a_squared = max(sum(a[i, j]**2 for j in range(2)) for i in range(4))
        product_energy = sum(sum(r[i,j]*a[i,j] for j in range(2))**2 for i in range(4))/4
        residual_energy = sum(value**2 for value in r)/4
        self.assertLessEqual(product_energy, maximum_a_squared*residual_energy)

    def test_bare_L2_prediction_does_not_ensure_score_transfer(self):
        # N=k^10, R_1=k^4, R_i=1 otherwise, a_1=k, a_i=0 otherwise.
        # Leverage vanishes and both average energies are controlled, yet
        # the product error energy is one. This is not a full-model counterexample.
        k = sp.symbols('k', positive=True)
        n = k**10
        r_energy = (k**8+n-1)/n
        a_energy = k**2/n
        leverage_squared = k**8/(k**8+n-1)
        product_energy = (k**4*k)**2/n
        self.assertEqual(sp.limit(r_energy, k, sp.oo), 1)
        self.assertEqual(sp.limit(a_energy, k, sp.oo), 0)
        self.assertEqual(sp.limit(leverage_squared, k, sp.oo), 0)
        self.assertEqual(sp.simplify(product_energy), 1)

    def test_leverage_follows_from_global_nodewise_error(self):
        u = sp.Matrix([[1, 0], [-1, 0], [1, 0], [-1, 0]])
        w = sp.Matrix([[sp.Rational(1, 5), 0], [0, sp.Rational(1, 7)],
                       [-sp.Rational(1, 9), sp.Rational(1, 11)], [0, 0]])
        r = u+w
        max_r = max(sp.sqrt(sum(r[i,j]**2 for j in range(2))) for i in range(4))
        bound = 1+sp.sqrt(sum(v**2 for v in w))
        self.assertTrue(bool(sp.simplify(max_r <= bound)))

    def test_clipped_conditional_bound_not_unbounded_expectation(self):
        n = sp.symbols('n', positive=True)
        # Rare probability 1/n with bound n^2; otherwise the bound is n^-2.
        unbounded_expectation = (1-1/n)/n**2+n
        clipped_expectation = (1-1/n)/n**2+1/n
        self.assertEqual(sp.limit(unbounded_expectation, n, sp.oo), sp.oo)
        self.assertEqual(sp.limit(clipped_expectation, n, sp.oo), 0)

    def test_declared_Hoeffding_constant_and_union_bound(self):
        self.assertEqual(sp.Rational(16**2, 128), 2)
        n, p = sp.symbols('n p', positive=True)
        union_bound = 2*p/(n**2*(p+1)**2)
        simpler = 2/(n**2*(p+1))
        self.assertEqual(sp.simplify(simpler-union_bound), 2/(n**2*(p+1)**2))

    def test_basic_inequality_L1_constant(self):
        s, penalty, phi = sp.symbols('s penalty phi', positive=True)
        root_prediction = 3*sp.sqrt(s)*penalty/(2*phi)
        l1_bound = 4*sp.sqrt(s)*root_prediction/phi
        self.assertEqual(sp.simplify(l1_bound), 6*s*penalty/phi**2)

    def test_feasible_variance_expansion_and_Cauchy_bound(self):
        z = sp.Matrix([1, -2, sp.Rational(1, 3), 4])
        d = sp.Matrix([sp.Rational(1, 10), sp.Rational(1, 20), 0, -sp.Rational(1, 30)])
        n = len(z)
        difference = ((z+d).dot(z+d)-z.dot(z))/n
        identity = (2*z.dot(d)+d.dot(d))/n
        self.assertEqual(sp.expand(difference-identity), 0)
        bound = 2*sp.sqrt(z.dot(z)*d.dot(d))/n+d.dot(d)/n
        self.assertTrue(bool(sp.simplify(abs(difference)<=bound)))

    def test_finite_slice_has_identity_covariance_and_dense_contrast(self):
        signs = sp.Matrix([1, 1, -1, -1])
        theta = signs/2
        law = [sp.Matrix(value) for value in itertools.product([-1, 1], repeat=4)
               if abs(sum(value)) == 2]
        self.assertEqual(len(law), 8)
        mean = sum(law, sp.zeros(4, 1))/len(law)
        covariance = sum((value*value.T for value in law), sp.zeros(4))/len(law)
        self.assertEqual(mean, sp.zeros(4, 1))
        self.assertEqual(covariance, sp.eye(4))
        self.assertEqual(sum(theta), 0)
        for value in law:
            transformed = sp.diag(*signs)*value
            self.assertEqual((theta.T*transformed)[0], sum(value)/2)
            self.assertEqual(abs((theta.T*transformed)[0]), 1)
        sigma = sp.eye(5)
        sigma[0, 0] = 2
        sigma[0, 1:] = theta.T
        sigma[1:, 0] = theta
        x = sp.symbols('x')
        self.assertEqual(sp.factor(sigma.charpoly(x).as_expr()), (x-1)**3*(x**2-3*x+1))

    def test_dense_witness_budgets_and_non_negligible_omission(self):
        main, node = Fraction(3, 10), Fraction(9, 10)
        self.assertLess(main-Fraction(1, 2), 0)
        self.assertLess(node-1, 0)
        self.assertGreater(node+main/2-1, 0)  # Old U3 diverges even before log N.
        self.assertGreater(Fraction(1, 2)-node/2, 0)  # Root-N omission bias grows.
        self.assertGreater(node-Fraction(1, 2), 0)  # Old node-L1 budget fails.


def main():
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(UniformTransferChecks))
    record = dict(status='PASS_SELECTED_UNIFORM_TRANSFER_CONTROLS' if result.wasSuccessful() else 'FAIL',
        tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        old_U3_implied_by_base_N5=False, old_U3_needed_by_current_transfer_proof=False,
        bare_L2_prediction_sufficient_for_arbitrary_score_product=False,
        finite_sample_envelope_calibrated=False,
        new_random_panels=0, new_model_fits=0,
        full_proof_machine_verified=False, independent_certification=False,
        global_novelty_established=False, practical_usefulness_established=False,
        broad_model_validity_established=False)
    (HERE/'check_report.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record, indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
