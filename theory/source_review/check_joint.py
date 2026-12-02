"""Exact controls for the joint covariance witness and analytic variance contrast.

These enumerate finite primitive sign vectors and evaluate an asymptotic
normal-cdf expression. They do not simulate panels, fit estimators, prove
concentration, or measure finite-sample coverage.
"""
from fractions import Fraction
import itertools
import json
import math
from pathlib import Path
from statistics import NormalDist
import unittest

import sympy as sp

HERE = Path(__file__).resolve().parent
Q = sp.Matrix([[1, sp.Rational(1, 2), 0], [0, 1, 0], [0, 0, 1]])
H = Q*Q.T
P_FACTOR = sp.Matrix([[sp.Rational(1, 2), 0, sp.Rational(1, 2)],
                      [0, 1, 0], [sp.Rational(1, 2), 0, sp.Rational(1, 2)]])


def is_strictly_positive_definite(matrix):
    """Use Sylvester's exact rational criterion, not rounded eigenvalues."""
    return matrix == matrix.T and all(matrix[:k, :k].det() > 0
                                      for k in range(1, matrix.rows+1))


class JointContractChecks(unittest.TestCase):
    def test_projected_omitted_control_bias_uses_the_new_covariance(self):
        # The historical isotropic witness had denominator 2 per period.
        # In the serially correlated law the correct projected denominator
        # is trace(P*(I+H)); copying the old 1/(2*sqrt(s)) is incorrect.
        denominator = sp.trace(P_FACTOR*(sp.eye(3)+H))
        numerator_coefficient = sp.trace(P_FACTOR)
        self.assertEqual(denominator, sp.Rational(33, 8))
        self.assertEqual(numerator_coefficient/denominator, sp.Rational(16, 33))
        self.assertNotEqual(numerator_coefficient/denominator, sp.Rational(1, 2))

    def test_primitive_covariance_and_envelopes(self):
        vectors = [Q*sp.Matrix(signs) for signs in itertools.product([-1, 1], repeat=3)]
        self.assertEqual(sum(vectors, sp.zeros(3, 1)), sp.zeros(3, 1))
        covariance = sum((v*v.T for v in vectors), sp.zeros(3))/8
        self.assertEqual(covariance, H)
        self.assertEqual(H, sp.Matrix([[sp.Rational(5, 4), sp.Rational(1, 2), 0],
                                      [sp.Rational(1, 2), 1, 0], [0, 0, 1]]))
        self.assertTrue(is_strictly_positive_definite(H-sp.eye(3)/2))
        self.assertTrue(is_strictly_positive_definite(sp.eye(3)*sp.Rational(7, 4)-H))
        self.assertEqual(max(abs(value) for v in vectors for value in v), sp.Rational(3, 2))
        self.assertEqual(max(abs(2*value) for v in vectors for value in v), 3)
        x = sp.symbols('x')
        self.assertEqual(sp.factor(H.charpoly(x).as_expr()), (x-1)*(4*x**2-9*x+4)/4)

    def test_full_stacked_covariance_is_not_time_isotropic(self):
        # One tested regressor plus four dependent-slice controls per period.
        # Their control covariance is I; the older slice check proves that law.
        p, time = 5, 3
        theta = sp.Matrix([sp.Rational(1, 2), sp.Rational(1, 2),
                           -sp.Rational(1, 2), -sp.Rational(1, 2)])
        transform = sp.eye(time*p)
        independent_covariance = sp.eye(time*p)
        for t in range(time):
            for other in range(time):
                independent_covariance[t*p, other*p] = H[t, other]
            for column in range(p-1):
                transform[t*p, t*p+column+1] = theta[column]
        inverse = 2*sp.eye(time*p)-transform
        self.assertEqual(transform*inverse, sp.eye(time*p))
        covariance = transform*independent_covariance*transform.T
        self.assertTrue(is_strictly_positive_definite(covariance-sp.eye(time*p)/8))
        self.assertTrue(is_strictly_positive_definite(7*sp.eye(time*p)-covariance))
        self.assertEqual(covariance[0, 0], sp.Rational(9, 4))
        self.assertEqual(covariance[p, p], 2)
        self.assertEqual(covariance[0, p], sp.Rational(1, 2))
        self.assertNotEqual(covariance, sp.kronecker_product(sp.eye(time), covariance[:p, :p]))

    def test_exact_oracle_unit_score_and_scalar_variance(self):
        self.assertEqual(P_FACTOR*P_FACTOR, P_FACTOR)
        self.assertEqual(P_FACTOR*sp.Matrix([1, 0, -1]), sp.zeros(3, 1))
        vectors = [Q*sp.Matrix(signs) for signs in itertools.product([-1, 1], repeat=3)]
        trace = sp.trace(P_FACTOR*H)
        score_variance = sp.trace(P_FACTOR*H*P_FACTOR*H)
        self.assertEqual(trace, sp.Rational(17, 8))
        self.assertEqual(score_variance, sp.Rational(161, 64))
        for scale in [1, 2]:
            scores, scalar_products = [], []
            for u, innovation in itertools.product(vectors, repeat=2):
                epsilon = scale*innovation
                scores.append((u.T*P_FACTOR*epsilon)[0]**2)
                scalar_products.append((u.T*P_FACTOR*u)[0]*(epsilon.T*P_FACTOR*epsilon)[0]/2)
            self.assertEqual(sum(scores)/64, scale**2*score_variance)
            self.assertEqual(sum(scalar_products)/64, scale**2*trace**2/2)
        self.assertEqual((trace**2/2)/score_variance, sp.Rational(289, 322))
        self.assertEqual(sp.Rational(5, 2)*(score_variance-trace**2/2), sp.Rational(165, 256))

    def test_rank_one_scalar_variance_identity(self):
        for direction in [sp.Matrix([1, 0, 0]), sp.Matrix([sp.Rational(3, 5), sp.Rational(4, 5), 0])]:
            projection = direction*direction.T
            self.assertEqual(sp.trace(projection), 1)
            self.assertEqual(sp.trace(projection*H)**2, sp.trace(projection*H*projection*H))

    def test_joint_growth_is_wide_and_outside_printed_nodewise_budget(self):
        main, node = Fraction(3, 10), Fraction(9, 10)
        self.assertLess(main-Fraction(1, 2), 0)
        self.assertLess(node-1, 0)
        self.assertGreater(node-Fraction(1, 2), 0)
        self.assertGreater(node+main/2-1, 0)
        self.assertGreater(4, 3)  # p_N=4N exceeds N*T, T=3.
        # Source kappa also has a nonnegative finite-moment growth factor.
        # Already the weakest sqrt(log(p)/N) lower order violates s_theta*kappa=o(1).

    def test_CPC_dimension_condition_excludes_the_same_joint_law(self):
        n = sp.symbols('N', positive=True)
        # CPC uses controls excluding the tested coordinate: 4N-1, not 4N.
        controls, time = 4*n-1, 3
        ratio = (time+controls)**2*sp.log(time+controls)**2/(n*time)
        self.assertEqual(sp.limit(ratio, n, sp.oo), sp.oo)

    def test_rank_rule_has_nonvanishing_overcount_probability(self):
        for n in [8, 16, 64]:
            positive_counts = sum(math.comb(2*n, k) for k in range(n, 2*n+1))
            probability = Fraction(positive_counts, 2**(2*n))
            atom = Fraction(math.comb(2*n, n), 2**(2*n))
            self.assertEqual(probability, Fraction(1, 2)+atom/2)
            self.assertGreater(probability, Fraction(1, 2))
            self.assertLess(probability, Fraction(2, 3))

    def test_analytic_limit_coverage_not_fitted_coverage(self):
        normal = NormalDist()
        z = normal.inv_cdf(.975)
        correctly_ranked_iid = 2*normal.cdf(z*math.sqrt(289/322))-1
        joint_iid = (.95+correctly_ranked_iid)/2
        self.assertLess(correctly_ranked_iid, joint_iid)
        self.assertLess(joint_iid, .95)
        self.assertGreater(joint_iid, .90)
        self.assertAlmostEqual(2*normal.cdf(z)-1, .95, places=14)


def main():
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(JointContractChecks))
    normal = NormalDist()
    z = normal.inv_cdf(.975)
    branch = 2*normal.cdf(z*math.sqrt(289/322))-1
    report = dict(status='PASS_SELECTED_JOINT_CONTRACT_CONTROLS' if result.wasSuccessful() else 'FAIL',
        tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        covariance_checks='exact rational matrices and enumeration of 8 x 8 primitive unit vectors',
        oracle_IID_variance_ratio='289/322', oracle_HAC_variance_per_unit='805/128',
        oracle_IID_variance_per_unit='1445/256',
        corrected_projected_omitted_bias_coefficient='16/33',
        analytic_IID_coverage_on_correct_rank_branch=branch,
        analytic_IID_coverage_joint_rank_mixture=(.95+branch)/2,
        coverage_interpretation='asymptotic normal-cdf calculation; not estimated or finite-sample coverage',
        existing_HAC_formula_claimed_new=False, source_IID_theorem_refuted=False,
        complete_finite_moment_conjecture_proved=False,
        older_time_isotropic_lemma_applies_literally=False,
        current_general_covariance_lemma_applies=True,
        generalized_RE_concentration_numerically_certified=False,
        new_random_panels=0, new_model_fits=0, new_resampling_draws=0,
        global_novelty_established=False, practical_usefulness_established=False,
        broad_model_validity_established=False, independent_certification=False)
    (HERE/'check_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
