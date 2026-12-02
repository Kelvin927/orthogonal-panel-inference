"""Check source-form rank geometry, debiasing and a finite variance boundary.

All tests are deterministic algebra or exact finite-binomial probabilities.
The boundary uses a fixed working count three, not the published theorem's
rank-consistent threshold. No source software, random panels or fitted coverage
experiment is run. Passing these tests is not a proof of the general extension.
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


def boundary_coverage(n):
    """Integrate the exact scalar Lasso/debiasing formula over 2N sign scores."""
    p, nu = 5, 64
    h = math.log(math.log(n+math.exp(math.e)))
    penalty = h*(n*n*p)**(1/nu)*math.sqrt(math.log(p)/n)
    assert 0 < penalty < 1
    z = NormalDist().inv_cdf(.975)
    numerators = dict(reported=0, trace=0)
    margins = []
    for count in range(2*n+1):
        total = 2*count-2*n
        average = total/(2*n)
        rss_scale = 1-average*average+penalty*penalty
        assert rss_scale > 0
        for name, multiplier in [('reported', n), ('trace', 2*n)]:
            margin = z*z*rss_scale-multiplier*average*average
            margins.append(abs(margin))
            if margin >= 0:
                numerators[name] += math.comb(2*n, count)
    probabilities = {key: Fraction(value, 2**(2*n)) for key, value in numerators.items()}
    assert min(margins) > 1e-10
    return dict(N=n, theoretical_shape_main_penalty=penalty,
        reported_count=3, actual_projected_factor_rank=2, retained_time_directions=2,
        reported_count_coverage=float(probabilities['reported']),
        trace_normalized_diagnostic_coverage=float(probabilities['trace']),
        exact_probabilities={key: dict(numerator=str(value.numerator), denominator=str(value.denominator))
            for key, value in probabilities.items()},
        critical_value=z, minimum_decision_margin=min(margins),
        exact_for_fixed_working_count=True, exact_for_random_full_mean_rank_selector=False,
        new_Monte_Carlo_panels=0, author_software_reproduced=False)


class NodewiseBoundaryChecks(unittest.TestCase):
    def test_rank_compatibility_not_implied_by_upper_count(self):
        f = sp.Matrix([2, 0, 0, 0])
        z = [-1, -sp.Rational(1, 3), sp.Rational(1, 5), sp.Rational(2, 3)]
        m = sp.Matrix.hstack(*[f+sp.Matrix([0, value, 0, 0]) for value in z])
        self.assertEqual(m.rank(), 2)
        null = m.nullspace()[0]
        self.assertEqual(m*null, sp.zeros(4, 1))
        # Every positive right-singular direction maps into col(m); a third
        # retained zero direction cannot enlarge its two-dimensional range.
        basis = m[:, :2]
        pi = sp.eye(4)-basis*(basis.T*basis).inv()*basis.T
        self.assertEqual(pi, sp.diag(0, 0, 1, 1))
        self.assertEqual(sp.trace(pi), 2)
        self.assertNotEqual(sp.trace(pi), 4-3)
        full = sp.Matrix.hstack(m, sp.Matrix([1, -1, 1, -1]))
        self.assertEqual(full.rank(), 3)

    def test_support_compatibility_not_full_eigenvalue(self):
        target, other = sp.symbols('target other', real=True)
        # Projected non-target columns are zero, but the main support is {j}.
        projected_squared_norm_over_NT = target**2/2
        self.assertEqual(projected_squared_norm_over_NT-target**2/2, 0)
        self.assertEqual(sp.diff(projected_squared_norm_over_NT, other), 0)
        # This does not establish a positive eigenvalue for inactive directions.
        self.assertEqual(projected_squared_norm_over_NT.subs(target, 0), 0)

    def test_source_scalar_lasso_and_debiasing(self):
        n = sp.symbols('N', positive=True)
        mean, penalty = sp.symbols('b lambda', real=True)
        gram = 2*n
        least_squares = 2+mean
        fitted = least_squares-penalty
        derivative_positive_branch = (2*gram/(4*n))*(fitted-least_squares)+penalty
        self.assertEqual(sp.simplify(derivative_positive_branch), 0)
        debiased = fitted+gram*(least_squares-fitted)/gram
        self.assertEqual(sp.simplify(debiased-least_squares), 0)
        # RSS=||epsilon-(b-lambda)u||^2 with ||epsilon||^2=||u||^2=2N,
        # u'epsilon=2Nb, hence the exact residual formula.
        rss = 2*n-2*(mean-penalty)*(2*n*mean)+(mean-penalty)**2*(2*n)
        self.assertEqual(sp.expand(rss-2*n*(1-mean**2+penalty**2)), 0)
        reported_variance = rss/n
        actual_rank_variance = rss/(2*n)
        self.assertEqual(sp.simplify(reported_variance/actual_rank_variance), 2)

    def test_exact_general_desparsification_identity(self):
        x = sp.Matrix([[1, 2, 0], [0, 1, 2], [3, 0, 1], [2, 1, 1]])
        pi = sp.diag(1, 0, 1, 0)
        beta = sp.Matrix([2, -1, sp.Rational(1, 2)])
        beta_hat = sp.Matrix([sp.Rational(1, 2), sp.Rational(1, 3), -sp.Rational(1, 4)])
        theta_hat = sp.Matrix([sp.Rational(1, 3), sp.Rational(1, 4)])
        factor = sp.Matrix([1, 1, 2, 2]); eps = sp.Matrix([1, -1, -1, 1])
        y = x*beta+factor+eps
        projected = pi*x
        residual = projected[:, 0]-projected[:, 1:]*theta_hat
        denominator = (residual.T*projected[:, 0])[0]
        self.assertNotEqual(denominator, 0)
        estimate = beta_hat[0]+(residual.T*(pi*y-projected*beta_hat))[0]/denominator
        delta_other = beta_hat[1:, :]-beta[1:, :]
        rhs = ((residual.T*eps)[0]+(residual.T*factor)[0]
            -(residual.T*projected[:, 1:]*delta_other)[0])/denominator
        self.assertEqual(sp.simplify(estimate-beta[0]-rhs), 0)

    def test_fixed_family_centering_does_not_center_selected_member(self):
        plus, minus, selected = [], [], []
        for u1, u2 in itertools.product([-1, 1], repeat=2):
            a = Fraction(u1+u2, 2); b = Fraction(u1-u2, 2)
            plus.append(a); minus.append(b); selected.append(max(a, b))
        self.assertEqual(sum(plus), 0)
        self.assertEqual(sum(minus), 0)
        self.assertEqual(sum(selected)/4, Fraction(1, 2))

    def test_nodewise_prediction_can_suffice_without_L1_consistency(self):
        # An exponent check for L_N=N^.1 and s_theta=N^.7: prediction
        # vanishes, L1 error bound grows, yet normalized leverage vanishes.
        ell = sp.Rational(1, 10); sparsity = sp.Rational(7, 10)
        penalty_exponent = (ell-1)/2
        self.assertLess(sparsity+2*penalty_exponent, 0)
        self.assertGreater(sparsity+penalty_exponent, 0)
        self.assertLess(sparsity+penalty_exponent-sp.Rational(1, 2), 0)
        main_sparsity = sp.Rational(1, 5)
        self.assertLess(sp.Rational(1, 2)+main_sparsity+2*penalty_exponent, 0)

    def test_existing_unit_score_variance_identity(self):
        # Let sum_i s_i=2N*b. Expanding the existing uncentered HAC meat
        # gives this identity, without any divisor using the reported rank.
        n = sp.symbols('N', positive=True)
        b, penalty, squares = sp.symbols('b lambda sum_s_squared', real=True)
        shift = -2*b+2*penalty
        expanded = squares+2*shift*(2*n*b)+n*shift**2
        self.assertEqual(sp.expand(expanded-(squares-4*n*b**2+4*n*penalty**2)), 0)

    def test_unit_score_transfer_needs_additional_budget(self):
        # These are sufficient-bound exponents, not fitted coverage claims.
        log_rate = sp.Rational(1, 10)
        penalty = (log_rate-1)/2
        main, node = sp.Rational(1, 5), sp.Rational(7, 10)
        self.assertLess(node+penalty+main/2+penalty, 0)
        main, node = sp.Rational(3, 10), sp.Rational(3, 4)
        self.assertLess(main+log_rate-sp.Rational(1, 2), 0)
        self.assertLess(node+log_rate-1, 0)
        self.assertEqual(node+penalty+main/2+penalty, 0)


def main():
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(NodewiseBoundaryChecks))
    rows = [boundary_coverage(n) for n in [16, 64, 256, 1024]]
    normal = NormalDist(); critical = normal.inv_cdf(.975)
    report = dict(status='PASS_SELECTED_NODEWISE_ALGEBRA_AND_RANK_BOUNDARY' if result.wasSuccessful() else 'FAIL',
        tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        exact_fixed_working_count_coverage=rows,
        limiting_reported_count_coverage=2*normal.cdf(math.sqrt(2)*critical)-1,
        limiting_trace_normalized_coverage=.95,
        published_rank_consistent_theorem_refuted=False,
        full_original_overrank_conjecture_proved=False,
        bounded_extension_independently_verified=False, global_novelty_established=False,
        source_HAC_formula_claimed_new=False,
        rank_count_boundary_refutes_source_HAC=False,
        unit_score_variance_condition_implied_by_base_rates=False,
        new_model_fits=0, new_random_panels=0, broad_model_validity_established=False)
    (HERE/'check_report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(status=report['status'], tests=result.testsRun,
        coverage=[{key: row[key] for key in ['N', 'reported_count_coverage', 'trace_normalized_diagnostic_coverage']}
            for row in rows], limiting_reported_count_coverage=report['limiting_reported_count_coverage']), indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
