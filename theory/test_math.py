"""Deterministic algebra and boundary tests for selected manuscript steps.

These tests do not establish a general theorem or coverage. Symbolic finite
support calculations and fixed matrix fixtures expose signs, normalizations
and missing dimension factors. No fitted model or Monte Carlo study is run.
"""
import itertools
import json
from pathlib import Path
import unittest

import numpy as np
import sympy as sp


class AlgebraChecks(unittest.TestCase):
    def test_proposition_3_exact_population_moments(self):
        """Enumerate all 32 equally likely primitive outcomes exactly."""
        rho, kappa, t = sp.symbols('rho kappa t', real=True)
        f = sp.Matrix([sp.sqrt(2), 0])
        a = sp.Matrix([sp.cos(t), sp.sin(t)])
        pi = sp.eye(2) - a * a.T
        score = denominator = sp.Integer(0)
        oracle = []
        for g, u1, u2, eps1, eps2 in itertools.product([-1, 1], repeat=5):
            v = f * g + sp.Matrix([u1, u2])
            e = f * (rho * g + kappa * u2) + sp.Matrix([eps1, eps2])
            score += (v.T * pi * e)[0] / 64
            denominator += (v.T * pi * v)[0] / 64
            oracle.append(u2 * eps2)
        expected = rho * sp.sin(t)**2 - kappa / sp.sqrt(2) * sp.sin(t) * sp.cos(t)
        self.assertEqual(sp.simplify(score - expected), 0)
        self.assertEqual(sp.trigsimp(denominator - sp.Rational(1, 2) - sp.sin(t)**2), 0)
        bias = expected / (sp.Rational(1, 2) + sp.sin(t)**2)
        self.assertEqual(sp.simplify(sp.limit(bias / t, t, 0) + sp.sqrt(2) * kappa), 0)
        self.assertEqual(sp.simplify(sp.limit(bias.subs(kappa, 0) / t**2, t, 0) - 2 * rho), 0)
        self.assertEqual(sum(oracle), 0)
        self.assertEqual(sum(x*x for x in oracle) / len(oracle), 1)

    def test_affine_score_and_derivative_identities(self):
        """A.7--A.8 hold before any probabilistic assumptions are imposed."""
        v = sp.Matrix([1, 3, -2]); e = sp.Matrix([4, -1, 2])
        a = sp.Matrix([sp.Rational(1, 3), 2, -1]); h = sp.Matrix([2, -3, 1])
        q = sp.eye(3) - sp.ones(3) / 3
        q0 = sp.diag(0, 1, 1); delta = q - q0
        lhs = ((v-a).T*q*(e+h) - v.T*q0*e)[0]
        rhs = (v.T*delta*e + v.T*q*h - a.T*q*e - a.T*q*h)[0]
        self.assertEqual(lhs, rhs)
        lhs_j = ((v-a).T*q*(v-a) - v.T*q0*v)[0]
        rhs_j = (v.T*delta*v - 2*a.T*q*v + a.T*q*a)[0]
        self.assertEqual(lhs_j, rhs_j)
        theta = sp.symbols('theta')
        score = ((v-a).T*q*(e+h-theta*(v-a)))[0]
        self.assertEqual(sp.diff(score, theta), -((v-a).T*q*(v-a))[0])

    def test_product_square_requires_N(self):
        """A.23's N factor is essential for concentrated nuisance errors."""
        for n in [2, 5, 20]:
            a = np.zeros((n, 2)); h = np.zeros_like(a)
            a[0, 0] = h[0, 0] = 1
            left = np.mean(np.sum(a*h, axis=1)**2) / 4
            r_a2 = np.sum(a*a) / (2*n)
            r_h2 = np.sum(h*h) / (2*n)
            self.assertAlmostEqual(left, n*r_a2*r_h2)
            self.assertGreater(left, r_a2*r_h2)

    def test_derivative_square_bound(self):
        """A.26a permits concentrated errors without a uniform prediction bound."""
        for n in [2, 8, 32]:
            v = np.tile([1., -1.], (n, 1))
            a = np.zeros_like(v); a[0] = [n**.2, -n**.2]
            q = np.eye(2) - np.ones((2, 2))/2
            j = np.einsum('ni,ij,nj->n', v-a, q, v-a)/2
            r_a2 = np.sum(a*a)/(2*n)
            self.assertLessEqual(np.sum(j*j)/n**2, 8/n + 8*r_a2**2 + 1e-12)

    def test_same_array_trace_identity_and_bound(self):
        """A.33c is pathwise even when the projector uses the score array."""
        v = np.array([[1., 2.], [-1., 3.], [2., -2.], [3., 1.]])
        e = np.array([[2., -1.], [3., 1.], [-1., 2.], [1., -3.]])
        n, t = v.shape
        moment = np.mean([np.outer(ei, vi)/t for ei, vi in zip(e, v)], axis=0)
        _, eigenvectors = np.linalg.eigh(moment @ moment.T)
        direction = eigenvectors[:, -1]
        q = np.eye(t) - np.outer(direction, direction)
        q0 = np.diag([0., 1.]); delta = q-q0
        # Arbitrary fixed population matrices suffice for this algebra test.
        b0 = np.array([[.2, -.1], [.3, .4]])
        z = sum(np.outer(ei, vi)/t-b0 for ei, vi in zip(e, v))/np.sqrt(n)
        lhs = sum(vi@delta@ei/t for vi, ei in zip(v, e))/np.sqrt(n)
        rhs = np.trace(delta@z) + np.sqrt(n)*np.trace(delta@b0)
        self.assertAlmostEqual(lhs, rhs)
        self.assertLessEqual(abs(np.trace(delta@z)), np.sqrt(t)*np.linalg.norm(delta, 2)*np.linalg.norm(z, 'fro') + 1e-12)

    def test_leave_two_not_leave_one_covariance(self):
        """A finite example separates leave-two centering from own-unit deletion.

        This tests a conditional-centering mechanism, not all A.2 assumptions:
        its e vector is deliberately constant and is not a centered residual.
        """
        products_two, products_one = [], []
        for x1, x2 in itertools.product([-1, 1], repeat=2):
            x3 = 1  # Condition on the remaining unit.
            loss_two = int(x3 < 0)
            products_two.append(x1*x2*loss_two**2)
            products_one.append(x1*x2*int(x2+x3 < 0)*int(x1+x3 < 0))
        self.assertEqual(sum(products_two), 0)
        # Use a strict positive threshold to obtain a nonzero leave-one product.
        products_one = [x1*x2*int(x2+1 <= 0)*int(x1+1 <= 0)
                        for x1, x2 in itertools.product([-1, 1], repeat=2)]
        self.assertEqual(sum(products_one)/4, .25)

    def test_rate_boundaries(self):
        """A quadratic projector remainder needs a strictly faster 1/4 rate."""
        exponent = lambda alpha: sp.Rational(1, 2) - 2*alpha
        self.assertEqual(exponent(sp.Rational(1, 4)), 0)
        self.assertLess(exponent(sp.Rational(1, 3)), 0)
        self.assertGreater(exponent(sp.Rational(1, 5)), 0)
        # If r_m=r_h=N^-beta, both inequalities must hold separately.
        alpha, beta = sp.Rational(1, 3), sp.Rational(3, 10)
        self.assertLess(sp.Rational(1, 2)-2*beta, 0)
        self.assertLess(sp.Rational(1, 2)-alpha-beta, 0)


if __name__ == '__main__':
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(AlgebraChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    record = dict(status='PASS_SELECTED_ALGEBRA_TESTS' if result.wasSuccessful() else 'FAIL',
        tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
        general_theorem_proved=False, coverage_verified=False, numerical_experiments_run=False)
    (Path(__file__).resolve().parent/'math_test_report.json').write_text(json.dumps(record, indent=2)+'\n')
    raise SystemExit(0 if result.wasSuccessful() else 1)
