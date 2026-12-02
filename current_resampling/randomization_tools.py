"""Known-design statistics defined on every supported gender assignment.

The zero value on a 0/0 assignment is only a randomization-test convention.
It never identifies a regression coefficient or permits a coefficient CI.
"""
import numpy as np


def total_ratio(numerator, denominator):
    """Divide aligned finite arrays, assigning zero only to a genuine 0/0."""
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    if numerator.shape != denominator.shape:
        raise ValueError('Numerator and denominator shapes differ')
    if not np.isfinite(numerator).all() or not np.isfinite(denominator).all():
        raise ValueError('Nonfinite randomization contributions')
    if np.any(denominator < 0) or np.any((denominator == 0) & (numerator != 0)):
        raise ValueError('Invalid randomization denominator')
    with np.errstate(over='ignore', invalid='ignore'):
        result = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite randomization ratio')
    return result


def assignment_statistics(treatment, residual):
    """Return ratio and denominator for one or a batch of design assignments.

    Last axes are respondent and task. Explicit task centering is algebraically
    I-11'/T, and sends all three constant integer gender contrasts to exact
    zero. No tolerance-based deletion of weak assignments is performed.
    """
    treatment = np.asarray(treatment, dtype=float)
    residual = np.asarray(residual, dtype=float)
    if treatment.ndim not in (2, 3) or residual.ndim != 2:
        raise ValueError('Expected respondent/task arrays, optionally batched')
    if treatment.shape[-2:] != residual.shape or not residual.shape[0] or residual.shape[1] < 2:
        raise ValueError('Empty or incompatible respondent/task dimensions')
    if not np.isfinite(treatment).all() or not np.isfinite(residual).all():
        raise ValueError('Nonfinite design arrays')
    centered_d = treatment - treatment.mean(axis=-1, keepdims=True)
    centered_y = residual - residual.mean(axis=-1, keepdims=True)
    numerator = np.mean(centered_d * centered_y, axis=(-2, -1))
    denominator = np.mean(centered_d**2, axis=(-2, -1))
    return total_ratio(numerator, denominator), denominator


def rank_p_value(observed, draws):
    """Include the observed assignment once and count ties conservatively."""
    observed = np.asarray(observed, dtype=float)
    draws = np.asarray(draws, dtype=float)
    if observed.ndim != 0 or not np.isfinite(observed).all():
        raise ValueError('A finite scalar observed statistic is required')
    if draws.ndim != 1 or not len(draws) or not np.isfinite(draws).all():
        raise ValueError('A nonempty finite draw vector is required')
    exceedances = int(np.count_nonzero(np.abs(draws) >= abs(float(observed))))
    return (1 + exceedances) / (len(draws) + 1), exceedances
