"""Exact and numerical tests of the production randomization functions.

These test finite statistics and input failure behavior, not application
sampling assumptions, confidence-interval coverage or scientific novelty.
"""
from fractions import Fraction
from itertools import product
import unittest

import numpy as np

from randomization_tools import assignment_statistics, rank_p_value, total_ratio


class RandomizationTests(unittest.TestCase):
    def test_all_sixteen_assignments(self):
        zero = 0
        for a,b,c,d in product([0,1], repeat=4):
            contrast = (a-b)-(c-d)
            expected = Fraction(1, contrast) if contrast else Fraction(0)
            statistic, denominator = assignment_statistics([[a-b,c-d]], [[1,0]])
            self.assertEqual(float(statistic), float(expected))
            zero += denominator == 0
        self.assertEqual(zero, 6)

    def test_constant_T5_contrasts_exactly_zero(self):
        residual = np.arange(15).reshape(3,5)
        for constant in [-1,0,1]:
            statistic, denominator = assignment_statistics(np.full((3,5), constant), residual)
            self.assertEqual(float(statistic), 0.)
            self.assertEqual(float(denominator), 0.)

    def test_heterogeneous_constant_units_exactly_zero(self):
        statistic, denominator = assignment_statistics(np.repeat([[-1],[0],[1]],5,axis=1), np.eye(3,5))
        self.assertEqual(float(statistic), 0.)
        self.assertEqual(float(denominator), 0.)

    def test_batched_boundary_and_positive_assignments(self):
        x = np.array([[[1,1]], [[1,-1]], [[0,0]]])
        statistic, denominator = assignment_statistics(x, [[1,0]])
        np.testing.assert_array_equal(statistic, [0,.5,0])
        np.testing.assert_array_equal(denominator, [0,1,0])

    def test_agreement_with_matrix_projector(self):
        rng = np.random.default_rng(913)
        d = rng.integers(-1,2,size=(100,7,5))
        y = rng.normal(size=(7,5))
        pi = np.eye(5)-np.ones((5,5))/5
        projected = d@pi
        expected = np.mean(projected*(y@pi), axis=(1,2))/np.mean(projected**2, axis=(1,2))
        observed, _ = assignment_statistics(d,y)
        np.testing.assert_allclose(observed,expected,atol=1e-14,rtol=1e-13)

    def test_ties_are_conservative(self):
        self.assertEqual(rank_p_value(0,[0,0]),(1.,2))
        self.assertEqual(rank_p_value(1,[-1,0,1]),(.75,2))

    def test_exhaustive_rank_laws(self):
        values=[]
        for a,b,c,d in product([0,1],repeat=4):
            contrast=(a-b)-(c-d)
            values.append(abs(Fraction(1,contrast)) if contrast else Fraction(0))
        for B in [1,2]:
            counts=[0]*(B+2)
            for indices in product(range(16),repeat=B+1):
                p, _ = rank_p_value(float(values[indices[0]]),[float(values[i]) for i in indices[1:]])
                p_exact=Fraction(1+sum(values[i]>=values[indices[0]] for i in indices[1:]),B+1)
                self.assertEqual(p,float(p_exact))
                for j in range(B+2): counts[j]+=p_exact<=Fraction(j,B+1)
            for j,count in enumerate(counts): self.assertLessEqual(Fraction(count,16**(B+1)),Fraction(j,B+1))

    def test_bad_ratio_inputs_rejected(self):
        for numerator,denominator in [(1,0),(1,-1),([1,2],[1]),(np.nan,1),(1,np.inf),(1,1e-320)]:
            with self.subTest(numerator=numerator,denominator=denominator), self.assertRaises(ValueError):
                total_ratio(numerator,denominator)

    def test_bad_design_shapes_and_values_rejected(self):
        for d,y in [([],[]),([[1]],[[1]]),([[1,0]],[[1,0],[0,1]]),([[1,np.nan]],[[1,0]])]:
            with self.subTest(d=d), self.assertRaises(ValueError): assignment_statistics(d,y)

    def test_bad_rank_inputs_rejected(self):
        for observed,draws in [(1,[]),(np.inf,[1]),(1,[np.nan]),([1],[1]),(1,[[1]])]:
            with self.subTest(observed=observed), self.assertRaises(ValueError): rank_p_value(observed,draws)


if __name__ == '__main__':
    unittest.main()
