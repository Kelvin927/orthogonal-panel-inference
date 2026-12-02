"""Auditable partial implementation of the displayed CPC2026 algorithm.

Implemented source-facing stages:
1. full-sample cross-sectional covariate average;
2. the source-aligned relative-eigenvalue threshold and CCE annihilator;
3. transformation of Y, D, and X;
4. unit-block folds and cross-fitted nuisance predictions;
5. full-sample, fold-specific, and independent-auxiliary projections;
6. a partially-linear score and oracle/feasible four-way comparison.

The included linear nuisance learner and synthetic DGP are deterministic smoke-test
choices, not a claim to reproduce the paper's Monte Carlo tables or application.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


Array = NDArray[np.float64]


@dataclass(frozen=True)
class ProjectionResult:
    projection: Array
    factor_proxy: Array
    eigenvalues: Array
    rank: int
    threshold: float


def validate_panel(y: Array, d: Array, x: Array) -> tuple[int, int, int]:
    if y.ndim != 2 or d.shape != y.shape:
        raise ValueError("Y and D must both have shape (N, T)")
    if x.ndim != 3 or x.shape[:2] != y.shape:
        raise ValueError("X must have shape (N, T, p) aligned with Y and D")
    n, t = y.shape
    p = x.shape[2]
    if n < 2 or t < 2 or p < 1:
        raise ValueError("need N >= 2, T >= 2, and p >= 1")
    if not (np.isfinite(y).all() and np.isfinite(d).all() and np.isfinite(x).all()):
        raise ValueError("all arrays must be finite")
    return n, t, p


def estimate_cce_projection(
    x: Array,
    *,
    rank: int | None = None,
    threshold: float | None = None,
) -> ProjectionResult:
    """Construct the displayed full-sample high-dimensional CCE projection.

    The eigendecomposition is of Sigma_hat = T^{-1} sum_t Xbar_t Xbar_t',
    a p by p matrix. A fixed rank is allowed only for oracle/smoke-test use; a
    genuine reproduction must freeze the paper-aligned threshold rule.
    """
    if x.ndim != 3:
        raise ValueError("X must have shape (N, T, p)")
    _, t, p = x.shape
    x_bar = x.mean(axis=0)
    sigma_hat = (x_bar.T @ x_bar) / t
    eigenvalues, eigenvectors = np.linalg.eigh(sigma_hat)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    if rank is not None:
        if not 1 <= rank <= min(t - 1, p):
            raise ValueError("fixed rank must lie in 1,...,min(T-1,p)")
        selected_rank = rank
        used_threshold = float("nan")
    else:
        if threshold is None or threshold < 0:
            raise ValueError("supply either fixed rank or a nonnegative threshold")
        selected_rank = int(np.count_nonzero(eigenvalues >= threshold))
        if selected_rank < 1 or selected_rank >= t:
            raise ValueError("threshold must select between 1 and T-1 directions")
        used_threshold = float(threshold)

    phi_hat = eigenvectors[:, :selected_rank]
    w_hat = x_bar @ phi_hat
    gram_inverse = np.linalg.pinv(w_hat.T @ w_hat, hermitian=True)
    projection = np.eye(t) - w_hat @ gram_inverse @ w_hat.T
    projection = (projection + projection.T) / 2
    return ProjectionResult(
        projection=projection,
        factor_proxy=w_hat,
        eigenvalues=eigenvalues,
        rank=selected_rank,
        threshold=used_threshold,
    )


def estimate_cce_projection_alpha(x: Array, *, alpha: float) -> ProjectionResult:
    """Apply CPC2026's displayed relative threshold tau = alpha * phi_hat_1."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    if x.ndim != 3:
        raise ValueError("X must have shape (N, T, p)")
    x_bar = x.mean(axis=0)
    sigma_hat = (x_bar.T @ x_bar) / x.shape[1]
    eigenvalues = np.linalg.eigvalsh(sigma_hat)
    largest = float(eigenvalues[-1])
    if largest <= 0:
        raise ValueError("largest covariance eigenvalue must be positive")
    return estimate_cce_projection(x, threshold=alpha * largest)


def unit_folds(n: int, k: int, seed: int) -> list[Array]:
    if not 2 <= k <= n:
        raise ValueError("K must lie between 2 and N")
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(n)
    return [np.asarray(part, dtype=int) for part in np.array_split(permutation, k)]


def validate_folds(folds: list[Array], n: int) -> None:
    concatenated = np.concatenate(folds)
    if concatenated.size != n or np.unique(concatenated).size != n:
        raise AssertionError("folds must be disjoint and exhaustive")
    if set(concatenated.tolist()) != set(range(n)):
        raise AssertionError("folds must cover unit indices 0,...,N-1")


def transform_panel(projection: Array, panel: Array) -> Array:
    return panel @ projection.T


def transform_covariates(projection: Array, x: Array) -> Array:
    return np.einsum("ts,nsp->ntp", projection, x)


def _linear_fit(x: Array, target: Array) -> Array:
    design = np.column_stack([np.ones(x.shape[0]), x])
    coefficient, *_ = np.linalg.lstsq(design, target, rcond=None)
    return coefficient


def _linear_predict(x: Array, coefficient: Array) -> Array:
    design = np.column_stack([np.ones(x.shape[0]), x])
    return design @ coefficient


def cross_fitted_linear_score(
    y: Array,
    d: Array,
    x: Array,
    projection: Array | list[Array],
    *,
    k: int,
    seed: int,
    folds: list[Array] | None = None,
) -> dict[str, Any]:
    """Educational linear nuisance instance of the displayed unit-fold interface."""
    n, t, p = validate_panel(y, d, x)
    if folds is None:
        folds = unit_folds(n, k, seed)
    validate_folds(folds, n)
    if len(folds) != k:
        raise ValueError("the number of supplied folds must equal K")
    projections = _fold_projection_list(projection, k=k, t=t)

    y_residual = np.full((n, t), np.nan)
    d_residual = np.full((n, t), np.nan)
    fold_estimates: list[float] = []
    fold_records: list[dict[str, Any]] = []
    all_units = np.arange(n)

    for fold_id, evaluation in enumerate(folds):
        training = np.setdiff1d(all_units, evaluation, assume_unique=True)
        fold_projection = projections[fold_id]
        y_train = transform_panel(fold_projection, y[training])
        d_train = transform_panel(fold_projection, d[training])
        x_train_panel = transform_covariates(fold_projection, x[training])
        x_train = x_train_panel.reshape(-1, p)
        beta_y = _linear_fit(x_train, y_train.ravel())
        beta_d = _linear_fit(x_train, d_train.ravel())
        y_evaluation = transform_panel(fold_projection, y[evaluation])
        d_evaluation = transform_panel(fold_projection, d[evaluation])
        x_evaluation_panel = transform_covariates(fold_projection, x[evaluation])
        x_evaluation = x_evaluation_panel.reshape(-1, p)
        predicted_y = _linear_predict(x_evaluation, beta_y).reshape(-1, t)
        predicted_d = _linear_predict(x_evaluation, beta_d).reshape(-1, t)
        y_residual[evaluation] = y_evaluation - predicted_y
        d_residual[evaluation] = d_evaluation - predicted_d
        numerator = float(np.sum(d_residual[evaluation] * y_residual[evaluation]))
        denominator = float(np.sum(d_residual[evaluation] ** 2))
        if denominator <= 1e-14:
            raise ValueError("projected treatment residual has no fold variation")
        fold_estimates.append(numerator / denominator)
        fold_records.append(
            {
                "fold": fold_id,
                "evaluation_units": evaluation.tolist(),
                "training_units": training.tolist(),
                "numerator": numerator,
                "denominator": denominator,
            }
        )

    if not (np.isfinite(y_residual).all() and np.isfinite(d_residual).all()):
        raise AssertionError("every unit-time cell must receive one cross-fitted prediction")
    numerator = float(np.sum(d_residual * y_residual))
    denominator = float(np.sum(d_residual**2))
    return {
        "theta_dml2": numerator / denominator,
        "theta_dml1_equal_fold_average": float(np.mean(fold_estimates)),
        "fold_estimates": fold_estimates,
        "fold_records": fold_records,
        "numerator": numerator,
        "denominator": denominator,
        "y_residual": y_residual,
        "d_residual": d_residual,
    }


def _fold_projection_list(projection: Array | list[Array], *, k: int, t: int) -> list[Array]:
    projections = [projection] * k if isinstance(projection, np.ndarray) else projection
    if len(projections) != k:
        raise ValueError("supply either one projection or exactly K fold projections")
    checked: list[Array] = []
    for candidate in projections:
        candidate = np.asarray(candidate, dtype=float)
        if candidate.shape != (t, t) or not np.isfinite(candidate).all():
            raise ValueError("each projection must be a finite T by T matrix")
        checked.append(candidate)
    return checked


def oracle_linear_score(
    y: Array,
    d: Array,
    x: Array,
    projection: Array | list[Array],
    *,
    beta_m: Array,
    beta_l: Array,
    folds: list[Array],
) -> dict[str, float]:
    """Score with DGP-known linear nuisances, evaluated under chosen projections."""
    n, t, p = validate_panel(y, d, x)
    if beta_m.shape != (p,) or beta_l.shape != (p,):
        raise ValueError("oracle nuisance coefficients must each have length p")
    projections = _fold_projection_list(projection, k=len(folds), t=t)
    validate_folds(folds, n)
    y_residual = np.full((n, t), np.nan)
    d_residual = np.full((n, t), np.nan)
    for fold_id, evaluation in enumerate(folds):
        fold_projection = projections[fold_id]
        y_eval = transform_panel(fold_projection, y[evaluation])
        d_eval = transform_panel(fold_projection, d[evaluation])
        x_eval = transform_covariates(fold_projection, x[evaluation])
        y_residual[evaluation] = y_eval - np.einsum("ntp,p->nt", x_eval, beta_l)
        d_residual[evaluation] = d_eval - np.einsum("ntp,p->nt", x_eval, beta_m)
    numerator = float(np.sum(d_residual * y_residual))
    denominator = float(np.sum(d_residual**2))
    if denominator <= 1e-14:
        raise ValueError("oracle treatment residual has no projected variation")
    return {"theta": numerator / denominator, "numerator": numerator, "denominator": denominator}


def projection_diagnostics(result: ProjectionResult) -> dict[str, float | int]:
    a = result.projection
    return {
        "selected_rank": result.rank,
        "symmetry_error": float(np.linalg.norm(a - a.T, ord=2)),
        "idempotence_error": float(np.linalg.norm(a @ a - a, ord=2)),
        "annihilation_error": float(np.linalg.norm(a @ result.factor_proxy, ord=2)),
        "largest_eigenvalue": float(result.eigenvalues[0]),
        "selected_spectral_gap": float(
            result.eigenvalues[result.rank - 1] - result.eigenvalues[result.rank]
            if result.rank < result.eigenvalues.size
            else result.eigenvalues[result.rank - 1]
        ),
    }


def projector_loss(projection: Array, oracle_projection: Array) -> dict[str, float]:
    difference = projection - oracle_projection
    return {
        "operator": float(np.linalg.norm(difference, ord=2)),
        "frobenius": float(np.linalg.norm(difference, ord="fro")),
    }


def build_projection_constructions(
    x: Array,
    auxiliary_x: Array,
    *,
    folds: list[Array],
    alpha: float,
) -> dict[str, ProjectionResult | list[ProjectionResult]]:
    """Build the three estimators under one relative-threshold contract."""
    n = x.shape[0]
    validate_folds(folds, n)
    all_units = np.arange(n)
    fold_specific: list[ProjectionResult] = []
    for evaluation in folds:
        training = np.setdiff1d(all_units, evaluation, assume_unique=True)
        fold_specific.append(estimate_cce_projection_alpha(x[training], alpha=alpha))
    return {
        "full_sample": estimate_cce_projection_alpha(x, alpha=alpha),
        "fold_specific": fold_specific,
        "auxiliary_sample": estimate_cce_projection_alpha(auxiliary_x, alpha=alpha),
    }


def construction_projection_payload(
    result: ProjectionResult | list[ProjectionResult],
    oracle_projection: Array,
) -> dict[str, Any]:
    results = result if isinstance(result, list) else [result]
    diagnostics = [projection_diagnostics(item) for item in results]
    losses = [projector_loss(item.projection, oracle_projection) for item in results]
    return {
        "instances": len(results),
        "selected_ranks": [item.rank for item in results],
        "thresholds": [item.threshold for item in results],
        "selected_spectral_gaps": [item["selected_spectral_gap"] for item in diagnostics],
        "operator_projector_losses": [item["operator"] for item in losses],
        "frobenius_projector_losses": [item["frobenius"] for item in losses],
        "maximum_identity_error": max(
            max(
                float(item["symmetry_error"]),
                float(item["idempotence_error"]),
                float(item["annihilation_error"]),
            )
            for item in diagnostics
        ),
    }


def projection_score_decomposition(
    oracle_projection: Array,
    feasible_projection: Array,
    v: Array,
    epsilon: Array,
) -> dict[str, float]:
    e_op = feasible_projection - oracle_projection
    p_v = transform_panel(oracle_projection, v)
    p_e = transform_panel(oracle_projection, epsilon)
    e_v = transform_panel(e_op, v)
    e_e = transform_panel(e_op, epsilon)
    oracle = float(np.mean(p_v * p_e))
    feasible = float(
        np.mean(transform_panel(feasible_projection, v) * transform_panel(feasible_projection, epsilon))
    )
    linear_v = float(np.mean(e_v * p_e))
    linear_epsilon = float(np.mean(p_v * e_e))
    quadratic = float(np.mean(e_v * e_e))
    identity_error = abs((feasible - oracle) - (linear_v + linear_epsilon + quadratic))
    return {
        "oracle_score": oracle,
        "feasible_score": feasible,
        "linear_v": linear_v,
        "linear_epsilon": linear_epsilon,
        "quadratic": quadratic,
        "identity_error": identity_error,
    }


def synthetic_panel(seed: int = 20260807) -> dict[str, Array | float]:
    rng = np.random.default_rng(seed)
    n, n_auxiliary, t, p, r = 24, 72, 6, 4, 2
    time = np.linspace(-1.0, 1.0, t)
    f = np.column_stack([time, time**2 - np.mean(time**2)])
    gamma_bar = np.array([[1.2, 0.2], [0.4, 1.1], [0.8, -0.5], [-0.3, 0.9]])

    def draw_covariates(sample_size: int) -> Array:
        gamma_i = gamma_bar[None, :, :] + 0.15 * rng.normal(size=(sample_size, p, r))
        idiosyncratic_x = 0.25 * rng.normal(size=(sample_size, t, p))
        return np.einsum("tr,npr->ntp", f, gamma_i) + idiosyncratic_x

    x = draw_covariates(n)
    auxiliary_x = draw_covariates(n_auxiliary)

    beta_d = np.array([0.5, -0.2, 0.3, 0.15])
    beta_g = np.array([-0.25, 0.35, 0.1, -0.2])
    loading_d = rng.normal(size=(n, r))
    loading_y = rng.normal(size=(n, r))
    v = 0.3 * rng.normal(size=(n, t))
    epsilon = 0.35 * rng.normal(size=(n, t))
    theta = 1.5
    d = np.einsum("ntp,p->nt", x, beta_d) + loading_d @ f.T + v
    y = theta * d + np.einsum("ntp,p->nt", x, beta_g) + loading_y @ f.T + epsilon
    oracle_projection = np.eye(t) - f @ np.linalg.inv(f.T @ f) @ f.T
    return {
        "y": y,
        "d": d,
        "x": x,
        "auxiliary_x": auxiliary_x,
        "f": f,
        "v": v,
        "epsilon": epsilon,
        "theta": theta,
        "beta_m": beta_d,
        "beta_l": theta * beta_d + beta_g,
        "oracle_projection": oracle_projection,
    }


def run_smoke_test() -> dict[str, Any]:
    seed = 20260807
    alpha = 0.05
    k = 3
    data = synthetic_panel(seed)
    y = np.asarray(data["y"])
    d = np.asarray(data["d"])
    x = np.asarray(data["x"])
    n, t, p = validate_panel(y, d, x)
    folds = unit_folds(n, k, seed)
    oracle_projection = np.asarray(data["oracle_projection"])
    constructions = build_projection_constructions(
        x,
        np.asarray(data["auxiliary_x"]),
        folds=folds,
        alpha=alpha,
    )
    comparison: dict[str, Any] = {}
    for name, result in constructions.items():
        result_list = result if isinstance(result, list) else [result]
        for item in result_list:
            diagnostics = projection_diagnostics(item)
            for key in ("symmetry_error", "idempotence_error", "annihilation_error"):
                if float(diagnostics[key]) > 1e-10:
                    raise AssertionError(f"{name} projection diagnostic failed: {key}")
        projection_input: Array | list[Array]
        if isinstance(result, list):
            projection_input = [item.projection for item in result]
        else:
            projection_input = result.projection
        feasible_nuisance = cross_fitted_linear_score(
            y, d, x, projection_input, k=k, seed=seed, folds=folds
        )
        oracle_nuisance = oracle_linear_score(
            y,
            d,
            x,
            projection_input,
            beta_m=np.asarray(data["beta_m"]),
            beta_l=np.asarray(data["beta_l"]),
            folds=folds,
        )
        comparison[name] = {
            "projection": construction_projection_payload(result, oracle_projection),
            "theta_feasible_projection_feasible_nuisance": feasible_nuisance["theta_dml2"],
            "theta_feasible_projection_oracle_nuisance": oracle_nuisance["theta"],
            "fold_estimates_feasible_nuisance": feasible_nuisance["fold_estimates"],
        }

    oracle_feasible = cross_fitted_linear_score(
        y, d, x, oracle_projection, k=k, seed=seed, folds=folds
    )
    oracle_oracle = oracle_linear_score(
        y,
        d,
        x,
        oracle_projection,
        beta_m=np.asarray(data["beta_m"]),
        beta_l=np.asarray(data["beta_l"]),
        folds=folds,
    )
    rerun_constructions = build_projection_constructions(
        x,
        np.asarray(data["auxiliary_x"]),
        folds=unit_folds(n, k, seed),
        alpha=alpha,
    )
    rerun_equal = all(
        np.array_equal(left.projection, right.projection)
        for name in constructions
        for left, right in zip(
            constructions[name] if isinstance(constructions[name], list) else [constructions[name]],
            rerun_constructions[name]
            if isinstance(rerun_constructions[name], list)
            else [rerun_constructions[name]],
        )
    )
    if not rerun_equal:
        raise AssertionError("seed-fixed projection rerun changed")

    full_projection = constructions["full_sample"]
    if isinstance(full_projection, list):
        raise AssertionError("full-sample construction must return one projection")
    decomposition = projection_score_decomposition(
        oracle_projection,
        full_projection.projection,
        np.asarray(data["v"]),
        np.asarray(data["epsilon"]),
    )
    if decomposition["identity_error"] > 1e-12:
        raise AssertionError("projection score decomposition failed")

    return {
        "metadata": {
            "source": "Chen--Polselli--Clarke (2026), arXiv:2608.01137v1",
            "execution_status": "PARTIAL_IMPLEMENTATION_SMOKE_TESTED",
            "seed": seed,
            "nuisance_learner": "pooled linear least squares for interface testing",
            "rank_rule": "r_hat = count(eigenvalue_i >= alpha * largest_eigenvalue)",
            "alpha": alpha,
        },
        "dimensions": {
            "N": n,
            "N_auxiliary": int(np.asarray(data["auxiliary_x"]).shape[0]),
            "T": t,
            "p": p,
            "oracle_rank": 2,
            "K": k,
        },
        "oracle_score": {
            "true_theta_in_synthetic_dgp": float(data["theta"]),
            "theta_oracle_projection_oracle_nuisance": oracle_oracle["theta"],
            "theta_oracle_projection_feasible_nuisance": oracle_feasible["theta_dml2"],
        },
        "construction_comparison": comparison,
        "fold_sizes": [len(fold) for fold in folds],
        "projection_score_decomposition": decomposition,
        "seed_fixed_rerun_equal": rerun_equal,
        "acceptance_gate": {
            "dimension_test": True,
            "projection_identities": True,
            "unit_folds_disjoint_and_exhaustive": True,
            "oracle_decomposition_identity": True,
            "seed_fixed_rerun": True,
            "paper_relative_rank_threshold_rule": True,
            "three_projection_constructions_same_threshold_contract": True,
            "oracle_feasible_four_way_scores": True,
            "paper_monte_carlo_tables_reproduced": False,
            "paper_variance_estimator_reproduced": False,
            "paper_empirical_application_reproduced": False,
        },
        "scope_warning": (
            "This verifies a source-aligned rank-rule interface, three projection data "
            "sources, and four oracle/feasible score cells on one synthetic DGP. It is "
            "not a completed paper reproduction and supplies no novelty or inference claim."
        ),
    }


def main() -> None:
    result = run_smoke_test()
    output = Path(__file__).parent / "output" / "smoke_test.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
