#!/usr/bin/env python3
"""Fresh HHY resampling with a total known-design randomization statistic.

Supply the frozen application source and its lawful raw input explicitly.
Nothing is downloaded, overwritten, submitted or uploaded by this entrypoint.
The fixed-fit multiplier is not a full-pipeline bootstrap or coverage proof.
"""
import argparse
from collections import Counter
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import time
import warnings

import numpy as np

from randomization_tools import assignment_statistics, rank_p_value

APPLICATION_SHA256 = 'cb795bcb9e1bd13f38557da1b2976b866ec7a2d1e15b4205386b7a133c361b3c'
RAW_SHA256 = 'b5d423e9c7e6daa9b0a2708e0e715f025094a51b32eafc3ad2220fa3ef198774'
REPLICATIONS, BATCH = 9999, 137


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def load_application(source, raw):
    """Verify trusted bytes before importing code or parsing participant data."""
    if digest(source) != APPLICATION_SHA256 or digest(raw) != RAW_SHA256:
        raise ValueError('Application source or raw-data identity differs')
    spec = importlib.util.spec_from_file_location('frozen_hhy_application', source)
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    app.RAW_PATH, app.RAW_DIR = raw, raw.parent
    # The raw file was checked above. fetch_source therefore only rechecks it.
    app.fetch_source()
    return app


def compute(app):
    """Fit all original nuisance models, then run the original random stream."""
    fits, blocks = [], []
    original_lasso, original_select = app.Lasso, app.select_lasso_alpha

    class CountedLasso(original_lasso):
        """Observe fit diagnostics without changing any estimator argument."""
        def fit(self, *args, **kwargs):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                result = super().fit(*args, **kwargs)
            fits.append(dict(alpha=float(self.alpha), iterations=int(self.n_iter_),
                warning_categories=[warning.category.__name__ for warning in caught]))
            return result

    def selected(*args, **kwargs):
        before = len(fits)
        value = original_select(*args, **kwargs)
        blocks.append(dict(outer_fold=int(args[2]), task=int(args[3]),
            selected_alpha=float(value[0]), inner_fits=len(fits)-before))
        return value

    app.Lasso, app.select_lasso_alpha = CountedLasso, selected
    try:
        outcome, treatment, _, _, proxy, features, metadata = app.arrays()
        folds = app.make_folds(len(outcome))
        prediction, nuisance = app.fit_outcome_nuisance(outcome, features, folds)
    finally:
        app.Lasso, app.select_lasso_alpha = original_lasso, original_select
    honest, numerator_i, denominator_i, _ = app.route_estimate(
        outcome, treatment, prediction, proxy, folds, 'honest_fold')
    theta, denominator = float(honest['theta_hat']), float(honest['denominator'])
    if not np.isfinite(theta) or not np.isfinite(denominator) or denominator <= 0:
        raise ValueError('Observed ratio is unidentified; no coefficient CI is emitted')
    scores = numerator_i-theta*denominator_i
    rng = np.random.default_rng(app.SEED+1)
    multipliers = rng.choice((-1., 1.), size=(REPLICATIONS, len(outcome)))
    multiplier_draws = theta+(multipliers@scores)/(len(outcome)*denominator)
    multiplier_ci = np.quantile(multiplier_draws, (.025, .975))
    multiplier_se = float(np.std(multiplier_draws, ddof=1))
    residual = outcome-prediction
    randomization_draws = np.empty(REPLICATIONS)
    zero_draws, minimum_denominator = 0, float('inf')
    for cursor in range(0, REPLICATIONS, BATCH):
        count = min(BATCH, REPLICATIONS-cursor)
        gender_1 = rng.integers(0, 2, size=(count, len(outcome), app.T), dtype=np.int8)
        gender_2 = rng.integers(0, 2, size=(count, len(outcome), app.T), dtype=np.int8)
        draws, denominators = assignment_statistics(gender_1.astype(float)-gender_2.astype(float), residual)
        randomization_draws[cursor:cursor+count] = draws
        zero_draws += int(np.count_nonzero(denominators == 0))
        minimum_denominator = min(minimum_denominator, float(denominators.min()))
    observed, observed_denominator = assignment_statistics(treatment, residual)
    if observed_denominator <= 0:
        raise ValueError('Observed known-design coefficient is unidentified; no CI is emitted')
    p_value, exceedances = rank_p_value(observed, randomization_draws)
    known, _, _, _ = app.route_estimate(outcome, treatment, prediction, proxy, folds, 'known_design')
    if abs(float(observed)-float(known['theta_hat'])) > 1e-12:
        raise ValueError('Task centering and frozen known-projector coefficient disagree')
    report = dict(status='PASS', replications=REPLICATIONS, units=metadata['units'],
        score_multiplier=dict(route='honest_fold', theta_hat=theta,
            analytic_standard_error=honest['standard_error'], multiplier_standard_error=multiplier_se,
            standard_error_ratio=multiplier_se/float(honest['standard_error']),
            percentile_ci_95=[float(x) for x in multiplier_ci], analytic_ci_95=honest['ci_95']),
        sharp_null_randomization=dict(route='known_design_projector',
            assignment='independent Bernoulli(1/2) gender labels for both profiles and every task',
            observed_theta=float(observed), two_sided_monte_carlo_p_value=p_value,
            null_draw_mean=float(np.mean(randomization_draws)),
            null_draw_standard_deviation=float(np.std(randomization_draws, ddof=1)),
            null_quantiles={str(q):float(np.quantile(randomization_draws, q)) for q in [.025, .5, .975]}),
        scope_warning=('The score multiplier holds fitted nuisances and projectors fixed, and '
            'the randomization test is a sharp-null design check using the known '
            'projector. Neither is a full-pipeline bootstrap, a proof of no '
            'carryover, a learner-rate certificate or independent validation.'))
    warnings_by_category = Counter(category for row in fits for category in row['warning_categories'])
    if len(fits) != 3525 or len(blocks) != 25 or any(row['inner_fits'] != 140 for row in blocks):
        raise ValueError('The original 25-block nested fit schedule changed')
    if warnings_by_category:
        raise ValueError('Inspect fitting warnings before accepting this computational run')
    diagnostics = dict(fit_count=len(fits), complete_CV_blocks=len(blocks), blocks=blocks,
        selected_alphas=nuisance['selected_alphas_by_fold_task'], warning_categories=dict(warnings_by_category),
        maximum_iterations=max(row['iterations'] for row in fits),
        seed=app.SEED+1, batch=BATCH, multiplier_draws=REPLICATIONS, randomization_draws=REPLICATIONS,
        total_statistic_zero_convention='zero for numerator=denominator=0; not a coefficient CI',
        projector_implementation='explicit task centering; constant integer contrasts map to exact zero',
        actual_zero_denominator_draws=zero_draws, minimum_randomization_denominator=minimum_denominator,
        exceedances=exceedances, scientific_assumptions_verified=False, Wald_coverage_verified=False,
        all_studies_reproduced=False, scientific_validity_certified=False)
    return report, diagnostics, multiplier_draws, randomization_draws


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--application', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source, raw, output = args.application.resolve(), args.raw.resolve(), args.output.resolve()
    if output.exists():
        raise FileExistsError('Keep earlier results: choose a new output directory')
    app = load_application(source, raw)
    output.mkdir(parents=True)
    started = time.monotonic()
    provenance = dict(application_sha256=digest(source), raw_sha256=digest(raw),
        entrypoint_sha256=digest(Path(__file__)), tools_sha256=digest(Path(__file__).with_name('randomization_tools.py')),
        environment=dict(python=platform.python_version(), packages={name:importlib.metadata.version(name)
            for name in ['numpy','pandas','scipy','scikit-learn']}))
    try:
        report, diagnostics, multiplier, randomization = compute(app)
        write(output/'report.json', report)
        # Every row is one simulated scalar statistic, not a participant record.
        with (output/'draws.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['fixed_fit_multiplier_statistic','global_sharp_null_design_statistic'])
            writer.writerows(zip(multiplier.tolist(), randomization.tolist()))
        write(output/'execution.json', dict(status='PASS_CURRENT_TOTAL_STATISTIC_RESAMPLING',
            **provenance, **diagnostics, elapsed_seconds=time.monotonic()-started,
            report_sha256=digest(output/'report.json'), draws_sha256=digest(output/'draws.csv')))
    except Exception as error:
        write(output/'failure.json', dict(status='FAILED_RETAINED_CURRENT_RESAMPLING',
            error=type(error).__name__+': '+str(error), **provenance,
            elapsed_seconds=time.monotonic()-started, scientific_validity_certified=False))
        raise
    print(json.dumps({key:diagnostics[key] for key in ['fit_count','complete_CV_blocks',
        'actual_zero_denominator_draws','exceedances','scientific_validity_certified']}, indent=2))


if __name__ == '__main__':
    main()
