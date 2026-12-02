#!/usr/bin/env python3
"""CCEP and published BSW variance comparison for the professor-feedback revision.

Run with Python 3 and NumPy. This script uses synthetic data only. It does not
implement Chen et al. or reproduce the entire BSW article.

The source is Brown, Schmidt and Wooldridge (2026), Econometric Reviews,
equations (8), (33)--(34), (36)--(40). Their CCEP point estimator and variance
are implemented in a one-regressor submodel. The final article's negative
Jacobian sign agrees with direct differentiation. The opposite sign from
arXiv:2112.01486v1 is retained only as a historical diagnostic.
See CCE_COMPARISON_PROTOCOL.md for assumptions, provenance and limitations.
"""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output" / "feedback_cce"
TRUTH = 1.4
NORMAL_975 = 1.959963984540054


def residual_maker(h):
    """Return I - h(h'h)^(-1)h' for a nonzero column vector h."""
    h = np.asarray(h)
    if h @ h < 1e-12:
        raise ValueError("The estimated mean path is too weak to invert.")
    return np.eye(len(h)) - np.outer(h, h) / (h @ h)


def residual_derivative(h, direction):
    """Exact Frechet derivative of the rank-one residual-maker at h."""
    m = residual_maker(h)
    h_plus = h / (h @ h)
    return -np.outer(m @ direction, h_plus) - np.outer(h_plus, m @ direction)


def projected_ratio(d, y, matrix, *, require_positive_variance=True):
    """Estimate the slope and unit-cluster standard error, without IF correction.

    matrix is either a common T by T residual-maker or one per evaluation unit.
    This is an estimating equation, not a regression that treats NT cells as
    independent. Each length-T unit contributes one score to the variance.
    The BSW caller may retain a zero naive variance as a diagnostic because
    its corrected influence variance is a different quantity.
    """
    pd = d @ matrix if matrix.ndim == 2 else np.einsum("nij,nj->ni", matrix, d)
    t = d.shape[1]
    denominator = np.mean(np.sum(pd * d, axis=1)) / t
    if not np.isfinite(denominator) or denominator <= 1e-12:
        raise ValueError("The projected treatment denominator is not positive.")
    theta = np.mean(np.sum(pd * y, axis=1)) / t / denominator
    scores = np.sum(pd * (y - theta * d), axis=1) / t
    se = np.sqrt(np.mean(scores**2) / len(d)) / denominator
    if not np.isfinite(theta) or not np.isfinite(se) or (require_positive_variance and se <= 0):
        raise ValueError("No reportable Wald interval: coefficient or fitted-score variance is invalid.")
    return float(theta), float(se), float(denominator), scores


def ccep_influence(d, y):
    """CCEP(Xbar), with published and historical-preprint influence signs.

    There are no deterministic regressors D in the source's notation. Raw
    residuals y_i - d_i theta_hat retain the factor component, as required by
    final source equation (37). Residualizing that component away here would
    change G and incorrectly suppress its first-stage contribution.
    """
    n, t = d.shape
    h = d.mean(axis=0)
    m = residual_maker(h)
    theta, naive_se, denominator, scores = projected_ratio(
        d, y, m, require_positive_variance=False)
    residuals = y - theta * d
    centered_x = d - h
    # C[a,b] is mean (X_i-Xbar)[a] * raw_residual_i[b]. Its column
    # vectorization is the final source's G in (37) for one regressor.
    cross_moment = centered_x.T @ residuals / n
    gradient = np.array([
        np.sum(cross_moment * residual_derivative(h, np.eye(t)[j])) / t
        for j in range(t)
    ])
    first_stage = centered_x @ gradient
    checked_scores = scores + first_stage
    literal_scores = scores - first_stage
    checked_se = np.sqrt(np.mean(checked_scores**2) / n) / denominator
    if not np.isfinite(checked_se) or checked_se <= 0:
        raise ValueError("No reportable BSW interval: corrected influence variance is invalid.")
    literal_se = np.sqrt(np.mean(literal_scores**2) / n) / denominator
    return {
        "ccep_unit_sandwich": (theta, naive_se),
        "ccep_bsw2026_moment_correction": (theta, float(checked_se)),
        "ccep_bsw_v1_literal_sign_diagnostic": (theta, float(literal_se)),
    }


def derivative_checks():
    """Check signs and vectorization independently of Monte Carlo outcomes."""
    rng = np.random.default_rng(90210)
    maximum_error = 0.0
    maximum_kronecker_error = 0.0
    for _ in range(20):
        h = rng.normal(size=5)
        direction = rng.normal(size=5)
        step = 1e-5
        numerical = (residual_maker(h + step * direction)
                     - residual_maker(h - step * direction)) / (2 * step)
        analytic = residual_derivative(h, direction)
        maximum_error = max(maximum_error, float(np.max(np.abs(numerical-analytic))))
        # With column-major vec, K vec(A) = vec(A'). This explicitly
        # checks the Kronecker convention in source equation (7.15).
        m = residual_maker(h)
        first = np.kron((h / (h @ h))[:, None], m) @ direction
        vec_negative = -(first + first.reshape((5, 5), order="F").T.ravel(order="F"))
        maximum_kronecker_error = max(maximum_kronecker_error,
            float(np.max(np.abs(vec_negative-analytic.ravel(order="F")))))
    h = np.array([1.0, 0.0])
    simple = residual_derivative(h, np.array([0.0, 1.0]))
    assert np.allclose(simple, [[0., -1.], [-1., 0.]])
    # Check the population derivative independently of simulation draws.
    f = np.ones(8)
    b = np.arange(8, dtype=float)-3.5
    b /= np.linalg.norm(b)
    for rho in (0., .55):
        for kappa in (0., 2.):
            population_cross = rho*np.outer(f,f)+kappa*np.outer(b,f)
            gradient = np.array([np.sum(population_cross*residual_derivative(f,q))/8
                                 for q in np.eye(8)])
            assert np.allclose(gradient, -kappa*b/8, atol=1e-14)
    assert maximum_error < 1e-7
    assert maximum_kronecker_error < 1e-12
    return {"maximum_central_difference_error": maximum_error,
            "maximum_kronecker_error": maximum_kronecker_error,
            "population_gradient_equals_minus_kappa_b_over_T": True,
            "two_dimensional_derivative": simple.tolist()}


def generate(rng, n, kappa, rho):
    """Generate an iid fixed-T panel and its known nuisance means.

    kappa=0 is the common quadratic-leakage submodel. kappa>0 preserves
    projected exogeneity but violates the manuscript's matrix-moment sufficient
    conditions: the factor loading then correlates with an idiosyncratic
    treatment direction. This is a deliberately broader BSW design.
    """
    t = 8
    f = np.ones(t)
    b = np.arange(t, dtype=float) - (t - 1) / 2
    b /= np.linalg.norm(b)
    gamma = rng.normal(size=n)
    u = rng.normal(size=(n, t))
    eps = rng.normal(size=(n, t))
    loading = rho * gamma + kappa * (u @ b) + .5 * rng.normal(size=n)
    d = (1 + gamma[:, None]) * f + u
    y = TRUTH * d + loading[:, None] * f + eps
    return d, y, f


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(repetitions, seed, sizes):
    """Use common random numbers for all methods within each replication."""
    OUT.mkdir(parents=True, exist_ok=True)
    checks = derivative_checks()
    records = []
    for n in sizes:
        for kappa in (0.0, 2.0):
            for rho in (0.0, 0.55):
                # Cell-local seed makes adding another sample size harmless.
                rng = np.random.default_rng(np.random.SeedSequence(
                    [seed, n, int(kappa*100), int(rho*100)]))
                for replication in range(repetitions):
                    d, y, f = generate(rng, n, kappa, rho)
                    v, outcome = d-f, y-TRUTH*f
                    methods = ccep_influence(d, y)
                    oracle = residual_maker(f)
                    methods["oracle_projector_oracle_nuisance"] = projected_ratio(v, outcome, oracle)[:2]
                    learned = residual_maker(d.mean(axis=0))
                    methods["full_projector_oracle_nuisance"] = projected_ratio(v, outcome, learned)[:2]
                    fold = np.arange(n) % 2
                    honest = np.empty((n, len(f), len(f)))
                    for k in (0, 1):
                        honest[fold == k] = residual_maker(d[fold != k].mean(axis=0))
                    methods["honest_projector_oracle_nuisance"] = projected_ratio(v, outcome, honest)[:2]
                    for method, (estimate, se) in methods.items():
                        if not np.isfinite(estimate+se) or se <= 0:
                            raise ValueError("Nonfinite estimate or nonpositive standard error.")
                        records.append(dict(n=n, kappa=kappa, rho=rho, replication=replication,
                            method=method, estimate=float(estimate), se=float(se),
                            error=float(estimate-TRUTH),
                            covered=int(abs(estimate-TRUTH) <= NORMAL_975*se)))
    summaries = []
    keys = sorted({(r["n"], r["kappa"], r["rho"], r["method"]) for r in records})
    for n, kappa, rho, method in keys:
        selected = [r for r in records if (r["n"],r["kappa"],r["rho"],r["method"]) == (n,kappa,rho,method)]
        errors = np.array([r["error"] for r in selected])
        se = np.array([r["se"] for r in selected])
        covered = sum(r["covered"] for r in selected)
        coverage = covered/repetitions
        # Wilson bounds avoid reporting zero uncertainty for 0 or 100% coverage.
        z2 = NORMAL_975**2
        center = (coverage+z2/(2*repetitions))/(1+z2/repetitions)
        half = NORMAL_975*np.sqrt(coverage*(1-coverage)/repetitions+z2/(4*repetitions**2))/(1+z2/repetitions)
        summaries.append(dict(n=n,kappa=kappa,rho=rho,method=method,repetitions=repetitions,
            bias=float(errors.mean()), rmse=float(np.sqrt(np.mean(errors**2))),
            empirical_sd=float(errors.std(ddof=1)), mean_se=float(se.mean()),
            coverage=coverage, coverage_mcse=float(np.sqrt(coverage*(1-coverage)/repetitions)),
            coverage_wilson_lower=float(center-half), coverage_wilson_upper=float(center+half)))
    write_csv(OUT / "replications.csv", records)
    write_csv(OUT / "summary.csv", summaries)
    # Build the manuscript table from these exact summary rows, not transcribed
    # coverage numbers. Labels deliberately distinguish the checked preprint.
    labels = {
        "oracle_projector_oracle_nuisance": "Oracle projector",
        "ccep_unit_sandwich": "CCEP, unit-score variance",
        "ccep_bsw2026_moment_correction": "CCEP, BSW (2026) variance",
        "honest_projector_oracle_nuisance": "Honest projector, oracle nuisances",
        "full_projector_oracle_nuisance": "Full projector, oracle nuisances",
    }
    table_n = max(sizes)
    table = [r"\begin{table}[H]",r"\centering",
        r"\caption{Fixed-time CCEP comparison at $N="+str(table_n)+r"$, $\rho=0.55$; "+str(repetitions)+r" replications per design.}",
        r"\label{tab:feedback-cce}",r"\begin{tabularx}{\textwidth}{@{}Yrrr@{}}",r"\toprule",
        r"Method & RMSE & Mean SE & Coverage \\",r"\midrule"]
    for kappa in (0.,2.):
        table.append(r"\multicolumn{4}{@{}l}{\textit{$\kappa="+str(int(kappa))+r"$}} \\")
        for method,label in labels.items():
            r = next(r for r in summaries if r["n"]==table_n and r["rho"]==.55 and r["kappa"]==kappa and r["method"]==method)
            table.append(label+" & "+f'{r["rmse"]:.5f} & {r["mean_se"]:.5f} & {r["coverage"]:.3f}'+r" \\")
        if kappa==0.: table.append(r"\addlinespace")
    table.extend([r"\bottomrule",r"\end{tabularx}",r"\end{table}"])
    (OUT/"manuscript_table.tex").write_text("\n".join(table)+"\n")
    # Exact arithmetic identity, not a statistical acceptance threshold.
    for n in sizes:
        for kappa in (0., 2.):
            for rho in (0., .55):
                cce = [r for r in records if r["n"] == n and r["kappa"] == kappa and r["rho"] == rho and r["method"] == "ccep_unit_sandwich"]
                corrected = [r for r in records if r["n"] == n and r["kappa"] == kappa and r["rho"] == rho and r["method"] == "ccep_bsw2026_moment_correction"]
                assert all(a["estimate"] == b["estimate"] for a,b in zip(cce,corrected))
    manifest = dict(status="EXECUTED_PUBLISHED_BSW_FORMULA_COMPARISON",seed=seed,
        repetitions_per_cell=repetitions,sample_sizes=sizes,truth=TRUTH,
        source="https://doi.org/10.1080/07474938.2026.2615434",source_version="Econometric Reviews 45(5), 760--772",
        author_source_page="https://sites.google.com/view/nicholaslbrown/research",
        author_linked_pdf="https://drive.google.com/file/d/1GpcIuO0LQnMs4uw9cH_XpbDDS_pEjy88/view",
        checked_source_pdf_sha256="0ad27d43a81f96bb6fef671c077c61fe80540cd0bdc51989dc7d5e6eab6abec8",
        final_2026_formula_implementation_verified=True,final_online_proof_appendix_checked=False,
        final_2026_article_reproduced=False,chen_implementation_present=False,
        sign_discrepancy="Published equations (33) and (39) use the negative Jacobian implemented here; the opposite arXiv v1 sign is retained only as a historical diagnostic.",
        checks=checks,rows=len(records),summary_rows=len(summaries),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (OUT/"summary.csv",OUT/"replications.csv",OUT/"manuscript_table.tex")},
        limitations=["Synthetic Gaussian one-factor, one-regressor submodel only",
            "Oracle regression nuisances; not a high-dimensional learner benchmark",
            "kappa=2 violates the manuscript quadratic leakage but retains projected exogeneity",
            "Published formulas in one-regressor submodel, not full-article numerical reproduction or online-proof audit",
            "Finite Monte Carlo uncertainty; no method ranked by point coverage alone"])
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(dict(status=manifest["status"],rows=len(records),summary_rows=len(summaries),checks=checks),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions",type=int,default=300)
    parser.add_argument("--seed",type=int,default=20261128)
    parser.add_argument("--sizes",type=int,nargs="+",default=[200,800,3200])
    args = parser.parse_args()
    if args.repetitions < 2 or any(n < 10 or n % 2 for n in args.sizes):
        parser.error("Use at least two replications and even sample sizes of at least ten.")
    run(args.repetitions,args.seed,args.sizes)
