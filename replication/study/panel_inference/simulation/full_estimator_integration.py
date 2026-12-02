#!/usr/bin/env python3
"""Integrated nuisance_product_control/projection_stability/conditional_centering full-estimator mechanism experiment."""

from __future__ import annotations

import csv
import json
import math
import platform
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
RAW_PATH = OUTPUT_DIR / "full_estimator_integration_raw.csv"
SUMMARY_PATH = OUTPUT_DIR / "full_estimator_integration.json"

SEED = 20260808
THETA = 1.4
T = 8
RANK = 2
FOLDS = 2
REPLICATIONS = 1000
N_GRID = (100, 400, 1000)
Z_975 = 1.959963984540054

SCENARIOS: dict[str, dict[str, str]] = {
    "oracle_random_scale": {
        "projector": "oracle",
        "nuisance": "oracle",
        "environment": "random_scale",
        "signature": "valid_oracle_mixed_normal",
    },
    "training_random_scale": {
        "projector": "training",
        "nuisance": "honest_sieve",
        "environment": "random_scale",
        "signature": "valid_p1_p18_path",
    },
    "full_random_scale": {
        "projector": "full",
        "nuisance": "honest_sieve",
        "environment": "random_scale",
        "signature": "valid_projection_and_centering",
    },
    "full_weak_gap": {
        "projector": "full_weak_gap",
        "nuisance": "oracle",
        "environment": "random_scale",
        "signature": "eigengap_failure",
    },
    "nuisance_boundary": {
        "projector": "oracle",
        "nuisance": "n_minus_quarter_boundary",
        "environment": "random_scale",
        "signature": "nuisance_product_failure",
    },
    "full_random_mean": {
        "projector": "full",
        "nuisance": "oracle",
        "environment": "random_mean",
        "signature": "conditional_centering_failure",
    },
}


def factor_basis() -> np.ndarray:
    time = np.linspace(-1.0, 1.0, T)
    raw = np.column_stack(
        (
            np.sin(1.4 + 2.1 * time),
            np.cos(0.4 + 2.7 * time),
            time**2 - np.mean(time**2),
        )
    )
    q, _ = np.linalg.qr(raw)
    return math.sqrt(T) * q[:, :3]


def projector_from_columns(columns: np.ndarray) -> np.ndarray:
    q, _ = np.linalg.qr(columns)
    basis = q[:, : columns.shape[1]]
    return np.eye(T) - basis @ basis.T


def leading_annihilator(mean_proxy: np.ndarray) -> np.ndarray:
    left, _, _ = np.linalg.svd(mean_proxy, full_matrices=False)
    basis = left[:, :RANK]
    return np.eye(T) - basis @ basis.T


def batched_leading_annihilators(mean_proxy: np.ndarray) -> np.ndarray:
    left, _, _ = np.linalg.svd(mean_proxy, full_matrices=False)
    basis = left[:, :, :RANK]
    projectors = np.einsum("nti,nsi->nts", basis, basis)
    return np.eye(T)[None, :, :] - projectors


def op_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.svd(matrix, compute_uv=False)[0])


def features(covariate: np.ndarray) -> np.ndarray:
    return np.column_stack((np.ones(covariate.size), covariate, covariate**2))


def conditional_means(covariate: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    time = np.linspace(-1.0, 1.0, T)
    m = (
        covariate[:, None] * (0.42 + 0.16 * time)[None, :]
        + (covariate**2)[:, None] * (0.11 - 0.07 * time)[None, :]
    )
    g = (
        covariate[:, None]
        * (0.20 * np.cos(np.linspace(0.2, 2.1, T)))[None, :]
        + (covariate**2)[:, None] * 0.09
    )
    return m, THETA * m + g


def standardized_uniform(
    rng: np.random.Generator,
    size: int | tuple[int, ...],
) -> np.ndarray:
    """Draw bounded, centered, variance-one innovations."""
    radius = math.sqrt(3.0)
    return rng.uniform(-radius, radius, size=size)


def make_folds(rng: np.random.Generator, n: int) -> list[np.ndarray]:
    return [np.asarray(x, dtype=int) for x in np.array_split(rng.permutation(n), FOLDS)]


def generate(
    rng: np.random.Generator,
    n: int,
    environment: str,
    weak_gap: bool,
) -> dict[str, Any]:
    basis = factor_basis()
    factor = basis[:, :RANK]
    pi0 = projector_from_columns(factor)
    covariate = rng.uniform(-1.0, 1.0, size=n)
    m0, l0 = conditional_means(covariate)
    gamma = 0.8 * standardized_uniform(rng, (n, RANK))
    loading = 0.55 * gamma + 0.5 * standardized_uniform(rng, (n, RANK))
    v = standardized_uniform(rng, (n, T))

    sigma = float(rng.choice(np.array([0.55, 1.45])))
    mu = 0.0
    epsilon = sigma * standardized_uniform(rng, (n, T))
    if environment == "random_mean":
        mu = float(rng.choice(np.array([-0.22, 0.22])))
        epsilon = epsilon + mu * v

    treatment = m0 + gamma @ factor.T + v
    outcome = (
        l0
        + THETA * (treatment - m0)
        + loading @ factor.T
        + epsilon
    )

    if weak_gap:
        proxy = np.zeros((n, T, RANK))
        proxy[:, :, 0] = 1.5 * basis[:, 0]
        proxy[:, :, 1] = basis[:, 1] / n
        proxy[0, :, 1] += basis[:, 2]
    else:
        signal = factor @ np.diag(np.array([1.5, 1.0]))
        proxy = signal[None, :, :] + rng.uniform(-0.55, 0.55, size=(n, T, RANK))

    return {
        "c": covariate,
        "m": m0,
        "l": l0,
        "d": treatment,
        "y": outcome,
        "proxy": proxy,
        "pi0": pi0,
        "sigma": sigma,
        "mu": mu,
    }


def fit_multi_output(phi: np.ndarray, response: np.ndarray) -> np.ndarray:
    return np.linalg.solve(phi.T @ phi, phi.T @ response)


def nuisance_inputs(
    data: dict[str, Any],
    folds: list[np.ndarray],
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    n = data["c"].size
    if mode == "oracle":
        return data["m"].copy(), data["l"].copy()
    if mode == "n_minus_quarter_boundary":
        raw = np.cos(np.linspace(0.1, 2.5, T))
        direction = data["pi0"] @ raw
        direction *= math.sqrt(T) / np.linalg.norm(direction)
        shift = 1.15 * n ** (-0.25) * direction
        return data["m"] + shift[None, :], data["l"].copy()

    phi = features(data["c"])
    mhat = np.zeros_like(data["m"])
    lhat = np.zeros_like(data["l"])
    all_indices = np.arange(n)
    for fold in folds:
        train = np.setdiff1d(all_indices, fold, assume_unique=True)
        mhat[fold] = phi[fold] @ fit_multi_output(phi[train], data["d"][train])
        lhat[fold] = phi[fold] @ fit_multi_output(phi[train], data["y"][train])
    return mhat, lhat


def projector_inputs(
    data: dict[str, Any],
    folds: list[np.ndarray],
    mode: str,
) -> tuple[np.ndarray, float, float | None]:
    n = data["c"].size
    pi0 = data["pi0"]
    if mode == "oracle":
        return np.broadcast_to(pi0, (n, T, T)), 0.0, None
    if mode == "training":
        result = np.zeros((n, T, T))
        losses: list[float] = []
        all_indices = np.arange(n)
        for fold in folds:
            train = np.setdiff1d(all_indices, fold, assume_unique=True)
            pi = leading_annihilator(data["proxy"][train].mean(axis=0))
            result[fold] = pi
            losses.append(op_norm(pi - pi0))
        return result, max(losses), None

    mean_proxy = data["proxy"].mean(axis=0)
    full = leading_annihilator(mean_proxy)
    minus_means = (
        n * mean_proxy[None, :, :] - data["proxy"]
    ) / (n - 1)
    minus = batched_leading_annihilators(minus_means)
    deletion = np.linalg.svd(minus - full[None, :, :], compute_uv=False)[:, 0]
    return (
        np.broadcast_to(full, (n, T, T)),
        op_norm(full - pi0),
        float(np.max(deletion)),
    )


def one_replication(
    rng: np.random.Generator,
    n: int,
    scenario: str,
) -> dict[str, Any]:
    spec = SCENARIOS[scenario]
    weak_gap = spec["projector"] == "full_weak_gap"
    data = generate(rng, n, spec["environment"], weak_gap)
    folds = make_folds(rng, n)
    mhat, lhat = nuisance_inputs(data, folds, spec["nuisance"])
    projectors, projector_loss, deletion_loss = projector_inputs(
        data, folds, spec["projector"]
    )

    dres = data["d"] - mhat
    yres = data["y"] - lhat
    projected_d = np.einsum("nij,nj->ni", projectors, dres)
    projected_y = np.einsum("nij,nj->ni", projectors, yres)
    denominator_i = np.sum(projected_d**2, axis=1) / T
    numerator_i = np.sum(projected_d * projected_y, axis=1) / T
    derivative = float(np.mean(denominator_i))
    if not math.isfinite(derivative) or derivative <= 0:
        raise ValueError("No reportable estimate: projected treatment variation is zero or nonfinite.")
    theta_hat = float(np.mean(numerator_i) / derivative)
    fitted_score = (
        np.sum(projected_d * (projected_y - theta_hat * projected_d), axis=1)
        / T
    )
    score_variance = float(np.var(fitted_score, ddof=1))
    if not math.isfinite(score_variance) or score_variance <= 0:
        raise ValueError("No reportable Wald interval: fitted-score variance is zero or nonfinite.")
    standard_error = math.sqrt(score_variance / (n * derivative**2))

    a = mhat - data["m"]
    h = THETA * a - (lhat - data["l"])
    m_error = float(np.sqrt(np.mean(np.sum(a**2, axis=1) / T)))
    h_error = float(np.sqrt(np.mean(np.sum(h**2, axis=1) / T)))
    studentized = (theta_hat - THETA) / standard_error
    return {
        "scenario": scenario,
        "signature": spec["signature"],
        "units": n,
        "sigma": data["sigma"],
        "mu": data["mu"],
        "theta_hat": theta_hat,
        "raw_root_n_error": math.sqrt(n) * (theta_hat - THETA),
        "standard_error": standard_error,
        "studentized": studentized,
        "covered": int(abs(studentized) <= Z_975),
        "projector_loss": projector_loss,
        "max_deletion_loss": deletion_loss,
        "sqrt_n_deletion_loss": (
            None if deletion_loss is None else math.sqrt(n) * deletion_loss
        ),
        "n_times_deletion_loss": None if deletion_loss is None else n * deletion_loss,
        "m_error": m_error,
        "h_error": h_error,
        "root_n_product": math.sqrt(n) * m_error * h_error,
        "derivative": derivative,
    }


def moment_kurtosis(values: np.ndarray) -> float:
    centered = values - np.mean(values)
    variance = float(np.mean(centered**2))
    return float(np.mean(centered**4) / variance**2)


def optional_mean(cell: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in cell if row[key] is not None]
    return None if not values else float(np.mean(values))


def aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        for n in N_GRID:
            cell = [r for r in rows if r["scenario"] == scenario and r["units"] == n]
            estimates = np.asarray([float(r["theta_hat"]) for r in cell])
            statistics = np.asarray([float(r["studentized"]) for r in cell])
            raw = np.asarray([float(r["raw_root_n_error"]) for r in cell])
            low = [r for r in cell if float(r["sigma"]) == 0.55]
            high = [r for r in cell if float(r["sigma"]) == 1.45]
            summaries.append(
                {
                    "scenario": scenario,
                    "signature": SCENARIOS[scenario]["signature"],
                    "units": n,
                    "replications": len(cell),
                    "bias": float(np.mean(estimates - THETA)),
                    "rmse": float(np.sqrt(np.mean((estimates - THETA) ** 2))),
                    "coverage_95": float(np.mean([int(r["covered"]) for r in cell])),
                    "coverage_sigma_low": float(np.mean([int(r["covered"]) for r in low])),
                    "coverage_sigma_high": float(np.mean([int(r["covered"]) for r in high])),
                    "studentized_mean": float(np.mean(statistics)),
                    "mean_absolute_studentized": float(np.mean(np.abs(statistics))),
                    "studentized_sd": float(np.std(statistics, ddof=1)),
                    "raw_root_n_variance": float(np.var(raw, ddof=1)),
                    "raw_root_n_kurtosis": moment_kurtosis(raw),
                    "mean_projector_loss": optional_mean(cell, "projector_loss"),
                    "mean_max_deletion_loss": optional_mean(cell, "max_deletion_loss"),
                    "mean_sqrt_n_deletion_loss": optional_mean(cell, "sqrt_n_deletion_loss"),
                    "mean_n_times_deletion_loss": optional_mean(cell, "n_times_deletion_loss"),
                    "mean_m_error": optional_mean(cell, "m_error"),
                    "mean_h_error": optional_mean(cell, "h_error"),
                    "mean_root_n_product": optional_mean(cell, "root_n_product"),
                    "mean_derivative": optional_mean(cell, "derivative"),
                }
            )
    return summaries


def write_raw(rows: list[dict[str, Any]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with RAW_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def assertion_gates(summary: list[dict[str, Any]]) -> dict[str, bool]:
    by_key = {(str(x["scenario"]), int(x["units"])): x for x in summary}
    n0, n1 = N_GRID[0], N_GRID[-1]
    gates = {
        "oracle_studentization": (
            by_key[("oracle_random_scale", n1)]["coverage_95"] > 0.90
            and abs(by_key[("oracle_random_scale", n1)]["studentized_sd"] - 1) < 0.16
        ),
        "oracle_environment_strata": (
            by_key[("oracle_random_scale", n1)]["coverage_sigma_low"] > 0.88
            and by_key[("oracle_random_scale", n1)]["coverage_sigma_high"] > 0.88
        ),
        "mixed_normal_raw_limit": (
            by_key[("oracle_random_scale", n1)]["raw_root_n_kurtosis"] > 3.5
        ),
        "training_path_recovers": (
            by_key[("training_random_scale", n1)]["coverage_95"] > 0.89
            and by_key[("training_random_scale", n1)]["mean_projector_loss"]
            < by_key[("training_random_scale", n0)]["mean_projector_loss"] / 2
        ),
        "full_path_recovers": (
            by_key[("full_random_scale", n1)]["coverage_95"] > 0.89
            and by_key[("full_random_scale", n1)]["mean_projector_loss"]
            < by_key[("full_random_scale", n0)]["mean_projector_loss"] / 2
            and by_key[("full_random_scale", n1)]["mean_sqrt_n_deletion_loss"]
            < by_key[("full_random_scale", n0)]["mean_sqrt_n_deletion_loss"]
        ),
        "weak_gap_exposed": (
            by_key[("full_weak_gap", n1)]["mean_projector_loss"] > 0.65
            and by_key[("full_weak_gap", n1)]["mean_max_deletion_loss"] > 0.65
            and by_key[("full_weak_gap", n1)]["coverage_95"] < 0.50
        ),
        "nuisance_boundary_exposed": (
            by_key[("nuisance_boundary", n1)]["mean_root_n_product"] > 1.0
            and by_key[("nuisance_boundary", n1)]["coverage_95"] < 0.85
        ),
        "random_mean_exposed": (
            by_key[("full_random_mean", n1)]["coverage_95"] < 0.10
            and by_key[("full_random_mean", n1)]["mean_absolute_studentized"]
            > 2 * by_key[("full_random_mean", n0)]["mean_absolute_studentized"]
        ),
    }
    assert all(gates.values()), {k: v for k, v in gates.items() if not v}
    return gates


def main() -> None:
    rng = np.random.default_rng(SEED)
    rows = [
        one_replication(rng, n, scenario)
        for scenario in SCENARIOS
        for n in N_GRID
        for _ in range(REPLICATIONS)
    ]
    summary = aggregate(rows)
    gates = assertion_gates(summary)
    write_raw(rows)
    payload = {
        "status": "passed",
        "claim": "conditional_inference",
        "seed": SEED,
        "theta_true": THETA,
        "periods": T,
        "factor_rank": RANK,
        "folds": FOLDS,
        "replications_per_cell": REPLICATIONS,
        "environment": {
            "random_scale": "sigma(C) in {0.55, 1.45}",
            "random_mean_failure": "mu(C) in {-0.22, 0.22}",
            "innovations": (
                "All primitive gamma, loading-noise, treatment and outcome "
                "innovations are centered variance-one Uniform[-sqrt(3),sqrt(3)] draws."
            ),
        },
        "scenario_contract": SCENARIOS,
        "assertion_gates": gates,
        "summary": summary,
        "software": {"python": platform.python_version(), "numpy": np.__version__},
        "raw_results": str(RAW_PATH.relative_to(ROOT)),
        "scope_warning": (
            "This is a finite prespecified mechanism experiment. It does not "
            "prove stable convergence, uniform coverage, application validity, or novelty."
        ),
    }
    SUMMARY_PATH.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
