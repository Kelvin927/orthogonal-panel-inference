#!/usr/bin/env python3
"""Run the frozen HHY randomized-conjoint honest-projector application."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import ssl
import urllib.request
from pathlib import Path

import certifi
import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.stats import chi2, norm
from sklearn.linear_model import Lasso
from sklearn.model_selection import KFold


HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "raw"
OUTPUT_DIR = HERE / "output"
RAW_PATH = RAW_DIR / "hhy2014_immigrant_original.dta"
RESULT_PATH = OUTPUT_DIR / "hhy2014_conjoint_application.json"
DIAGNOSTIC_PATH = OUTPUT_DIR / "hhy2014_conjoint_diagnostics.csv"
SENSITIVITY_PATH = OUTPUT_DIR / "hhy2014_conjoint_sensitivity.csv"

SOURCE_URL = (
    "https://dataverse.harvard.edu/api/access/datafile/2445995?format=original"
)
SOURCE_SHA256 = "b5d423e9c7e6daa9b0a2708e0e715f025094a51b32eafc3ad2220fa3ef198774"
SOURCE_BYTES = 578720
SEED = 5901
OUTER_FOLDS = 5
INNER_FOLDS = 5
T = 5
RANK = 1
Z_975 = 1.959963984540054
LASSO_ALPHAS = np.logspace(-4.5, -1.0, 28)
DICTIONARY_VARIANCE_TOLERANCE = 1e-12

ATTRIBUTE_LEVELS: dict[str, tuple[int, ...]] = {
    "FeatEd": tuple(range(1, 8)),
    "FeatCountry": tuple(range(1, 11)),
    "FeatReason": tuple(range(1, 4)),
    "FeatJob": tuple(range(1, 12)),
    "FeatExp": tuple(range(1, 5)),
    "FeatPlans": tuple(range(1, 5)),
    "FeatTrips": tuple(range(1, 6)),
    "FeatLang": tuple(range(1, 5)),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_source() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if (
        not RAW_PATH.exists()
        or RAW_PATH.stat().st_size != SOURCE_BYTES
        or sha256(RAW_PATH) != SOURCE_SHA256
    ):
        request = urllib.request.Request(
            SOURCE_URL, headers={"User-Agent": "panel-inference-reproduction"}
        )
        context = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(request, timeout=60, context=context) as response:
            payload = response.read()
        assert len(payload) == SOURCE_BYTES
        assert hashlib.sha256(payload).hexdigest() == SOURCE_SHA256
        RAW_PATH.write_bytes(payload)
    assert RAW_PATH.stat().st_size == SOURCE_BYTES
    assert sha256(RAW_PATH) == SOURCE_SHA256


def make_folds(n: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    shuffled = rng.permutation(n)
    folds = np.empty(n, dtype=int)
    folds[shuffled] = np.arange(n) % OUTER_FOLDS
    return folds


def operator_norm(matrix: np.ndarray) -> float:
    return float(np.linalg.svd(matrix, compute_uv=False)[0])


def annihilator(mean_proxy: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    gram = mean_proxy @ mean_proxy.T / T
    eigenvalues, eigenvectors = np.linalg.eigh((gram + gram.T) / 2)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]
    projector = eigenvectors[:, :RANK] @ eigenvectors[:, :RANK].T
    gap = float(eigenvalues[RANK - 1] - eigenvalues[RANK])
    return np.eye(T) - projector, eigenvalues, gap


def fixed_one_hot(
    values: np.ndarray, levels: tuple[int, ...], prefix: str
) -> tuple[np.ndarray, list[str]]:
    columns = [(values == level).astype(float) for level in levels]
    names = [f"{prefix}_{level}" for level in levels]
    return np.column_stack(columns), names


def build_task_features(
    paired: pd.DataFrame, task: int, case_ids: np.ndarray
) -> tuple[np.ndarray, list[str]]:
    task_frame = paired.loc[pd.IndexSlice[:, task], :].reindex(case_ids, level=0)
    matrices: list[np.ndarray] = []
    names: list[str] = []
    for attribute, levels in ATTRIBUTE_LEVELS.items():
        for profile in (1, 2):
            values = task_frame[(attribute, profile)].to_numpy(dtype=int)
            block, block_names = fixed_one_hot(
                values, levels, f"{attribute}_p{profile}"
            )
            matrices.append(block)
            names.extend(block_names)

    for profile in (1, 2):
        education = task_frame[("FeatEd", profile)].to_numpy(dtype=int)
        job = task_frame[("FeatJob", profile)].to_numpy(dtype=int)
        ed_job = education * 100 + job
        ed_job_levels = tuple(
            education_level * 100 + job_level
            for education_level in ATTRIBUTE_LEVELS["FeatEd"]
            for job_level in ATTRIBUTE_LEVELS["FeatJob"]
        )
        block, block_names = fixed_one_hot(
            ed_job, ed_job_levels, f"FeatEdXFeatJob_p{profile}"
        )
        matrices.append(block)
        names.extend(block_names)

        country = task_frame[("FeatCountry", profile)].to_numpy(dtype=int)
        reason = task_frame[("FeatReason", profile)].to_numpy(dtype=int)
        country_reason = country * 100 + reason
        country_reason_levels = tuple(
            country_level * 100 + reason_level
            for country_level in ATTRIBUTE_LEVELS["FeatCountry"]
            for reason_level in ATTRIBUTE_LEVELS["FeatReason"]
        )
        block, block_names = fixed_one_hot(
            country_reason,
            country_reason_levels,
            f"FeatCountryXFeatReason_p{profile}",
        )
        matrices.append(block)
        names.extend(block_names)

    ethnocentrism_1 = task_frame[("ethnocentrism", 1)].to_numpy(dtype=float)
    ethnocentrism_2 = task_frame[("ethnocentrism", 2)].to_numpy(dtype=float)
    assert np.array_equal(ethnocentrism_1, ethnocentrism_2, equal_nan=True)
    ethnocentrism_missing = np.isnan(ethnocentrism_1)
    matrices.append((np.nan_to_num(ethnocentrism_1, nan=0.0) / 100.0)[:, None])
    names.append("ethnocentrism_scaled")
    matrices.append(ethnocentrism_missing.astype(float)[:, None])
    names.append("ethnocentrism_missing")
    design = np.column_stack(matrices)
    assert design.shape[0] == len(case_ids)
    assert np.isfinite(design).all()
    return design, names


def arrays() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[np.ndarray],
    dict[str, object],
]:
    frame = pd.read_stata(RAW_PATH, convert_categoricals=False)
    required = {
        "CaseID",
        "contest_no",
        "FeatEd",
        "FeatGender",
        "FeatCountry",
        "FeatReason",
        "FeatJob",
        "FeatExp",
        "FeatPlans",
        "FeatTrips",
        "FeatLang",
        "Chosen_Immigrant",
        "ethnocentrism",
        "profile",
    }
    assert required <= set(frame.columns)
    nonmissing_required = required - {"ethnocentrism"}
    assert frame[list(nonmissing_required)].notna().all().all()
    frame = frame.sort_values(["CaseID", "contest_no", "profile"]).copy()
    case_ids = np.sort(frame["CaseID"].unique())
    assert len(case_ids) == 1396
    assert np.array_equal(np.sort(frame["contest_no"].unique()), np.arange(1, T + 1))
    assert set(frame["profile"].astype(int).unique()) == {1, 2}
    unit_counts = frame.groupby("CaseID").size()
    task_counts = frame.groupby(["CaseID", "contest_no"]).size()
    assert np.all(unit_counts.to_numpy() == 2 * T)
    assert np.all(task_counts.to_numpy() == 2)
    choice_sums = frame.groupby(["CaseID", "contest_no"])[
        "Chosen_Immigrant"
    ].sum()
    assert np.all(choice_sums.to_numpy() == 1.0)

    variables = [
        "FeatEd",
        "FeatGender",
        "FeatCountry",
        "FeatReason",
        "FeatJob",
        "FeatExp",
        "FeatPlans",
        "FeatTrips",
        "FeatLang",
        "Chosen_Immigrant",
        "ethnocentrism",
    ]
    paired = frame.pivot(
        index=["CaseID", "contest_no"], columns="profile", values=variables
    ).sort_index()
    paired.columns = pd.MultiIndex.from_tuples(
        [(str(variable), int(profile)) for variable, profile in paired.columns]
    )

    outcome = np.zeros((len(case_ids), T))
    gender_1 = np.zeros_like(outcome)
    gender_2 = np.zeros_like(outcome)
    proxy = np.zeros((len(case_ids), T, 1))
    feature_matrices: list[np.ndarray] = []
    feature_names: list[str] | None = None
    for task in range(1, T + 1):
        task_frame = paired.loc[pd.IndexSlice[:, task], :].reindex(case_ids, level=0)
        outcome[:, task - 1] = task_frame[
            ("Chosen_Immigrant", 1)
        ].to_numpy(dtype=float)
        gender_1[:, task - 1] = (
            task_frame[("FeatGender", 1)].to_numpy(dtype=int) == 2
        )
        gender_2[:, task - 1] = (
            task_frame[("FeatGender", 2)].to_numpy(dtype=int) == 2
        )
        proxy[:, task - 1, 0] = (
            task_frame[("FeatPlans", 1)].to_numpy(dtype=int) == 1
        )
        features, current_names = build_task_features(paired, task, case_ids)
        feature_matrices.append(features)
        if feature_names is None:
            feature_names = current_names
        else:
            assert current_names == feature_names

    treatment = gender_1 - gender_2
    metadata = {
        "source_rows": int(frame.shape[0]),
        "units": int(len(case_ids)),
        "periods": T,
        "profiles_per_period": 2,
        "balanced_unit_panels": int(np.count_nonzero(unit_counts.to_numpy() == 2 * T)),
        "forced_choice_pairs": int(choice_sums.size),
        "forced_choice_integrity_failures": int(np.count_nonzero(choice_sums.to_numpy() != 1)),
        "outcome_mean_profile_1": float(outcome.mean()),
        "male_probability_profile_1": [float(value) for value in gender_1.mean(axis=0)],
        "male_probability_profile_2": [float(value) for value in gender_2.mean(axis=0)],
        "treatment_mean_by_task": [float(value) for value in treatment.mean(axis=0)],
        "proxy_probability_by_task": [float(value) for value in proxy[:, :, 0].mean(axis=0)],
        "feature_columns_per_task": int(feature_matrices[0].shape[1]),
        "ethnocentrism_missing_respondents": int(
            frame.loc[frame["ethnocentrism"].isna(), "CaseID"].nunique()
        ),
        "ethnocentrism_missing_rule": "zero fill on [-1,1] scale plus missing indicator",
    }
    return (
        outcome,
        treatment,
        gender_1,
        gender_2,
        proxy,
        feature_matrices,
        metadata,
    )


def rank_pruned_design(
    raw_training: np.ndarray,
    raw_evaluation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Freeze a full-rank standardized dictionary using training covariates only."""
    training_mean = raw_training.mean(axis=0)
    training_scale = raw_training.std(axis=0, ddof=0)
    eligible_indices = np.flatnonzero(
        training_scale > DICTIONARY_VARIANCE_TOLERANCE
    )
    assert eligible_indices.size > 0
    standardized_eligible = (
        raw_training[:, eligible_indices] - training_mean[eligible_indices]
    ) / training_scale[eligible_indices]
    # Every standardized column has nearly the same initial Euclidean norm.
    # LAPACK implementations may therefore break pivot ties differently.  A
    # small, fixed, outcome-blind column priority makes the selected basis
    # reproducible without changing the design used by the learner.
    pivot_priority = 1.0 + 1e-7 * (
        eligible_indices.size - np.arange(eligible_indices.size)
    )
    _, triangular, pivot = qr(
        standardized_eligible * pivot_priority,
        mode="economic",
        pivoting=True,
        check_finite=False,
    )
    diagonal = np.abs(np.diag(triangular))
    rank_tolerance = (
        max(standardized_eligible.shape)
        * np.finfo(float).eps
        * float(diagonal[0])
    )
    retained_rank = int(np.count_nonzero(diagonal > rank_tolerance))
    assert retained_rank > 0
    retained_indices = eligible_indices[pivot[:retained_rank]]
    training_design = (
        raw_training[:, retained_indices] - training_mean[retained_indices]
    ) / training_scale[retained_indices]
    evaluation_design = (
        raw_evaluation[:, retained_indices] - training_mean[retained_indices]
    ) / training_scale[retained_indices]
    gram = training_design.T @ training_design / training_design.shape[0]
    gram_eigenvalues = np.linalg.eigvalsh((gram + gram.T) / 2)
    gram_minimum = float(gram_eigenvalues[0])
    gram_maximum = float(gram_eigenvalues[-1])
    assert retained_rank < training_design.shape[0]
    assert gram_minimum > 0.0
    audit = {
        "training_units": int(raw_training.shape[0]),
        "evaluation_units": int(raw_evaluation.shape[0]),
        "candidate_columns": int(raw_training.shape[1]),
        "nonconstant_training_columns": int(eligible_indices.size),
        "retained_training_rank": retained_rank,
        "discarded_constant_columns": int(
            raw_training.shape[1] - eligible_indices.size
        ),
        "discarded_collinear_columns_after_constant_pruning": int(
            eligible_indices.size - retained_rank
        ),
        "standardized_gram_min_eigenvalue": gram_minimum,
        "standardized_gram_max_eigenvalue": gram_maximum,
        "standardized_gram_condition_number": gram_maximum / gram_minimum,
        "rank_tolerance": rank_tolerance,
        "pivot_tie_breaker": "fixed decreasing priority by eligible column order",
        "maximum_pivot_priority": float(pivot_priority.max()),
        "uses_training_covariates_only": True,
        "uses_evaluation_covariates_for_pruning": False,
        "uses_outcomes_for_pruning": False,
    }
    return training_design, evaluation_design, audit


def select_lasso_alpha(
    raw_training: np.ndarray,
    training_outcome: np.ndarray,
    outer_fold: int,
    task: int,
) -> tuple[float, dict[str, object]]:
    """Tune alpha with preprocessing refit inside every inner-training split."""
    splitter = KFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=SEED + 100 * outer_fold + task,
    )
    squared_errors = np.empty((INNER_FOLDS, len(LASSO_ALPHAS)))
    inner_rows: list[dict[str, object]] = []
    for inner_fold, (inner_training, inner_validation) in enumerate(
        splitter.split(raw_training)
    ):
        training_design, validation_design, audit = rank_pruned_design(
            raw_training[inner_training], raw_training[inner_validation]
        )
        for alpha_index, alpha in enumerate(LASSO_ALPHAS):
            learner = Lasso(
                alpha=float(alpha),
                fit_intercept=True,
                max_iter=30_000,
                selection="cyclic",
            )
            learner.fit(training_design, training_outcome[inner_training])
            validation_prediction = np.clip(
                learner.predict(validation_design), 0.0, 1.0
            )
            squared_errors[inner_fold, alpha_index] = float(
                np.mean(
                    (training_outcome[inner_validation] - validation_prediction) ** 2
                )
            )
        inner_rows.append(
            {
                "inner_fold": inner_fold,
                **audit,
                "evaluation_role": "inner_validation",
            }
        )
    mean_squared_errors = squared_errors.mean(axis=0)
    selected_index = int(np.argmin(mean_squared_errors))
    selected_alpha = float(LASSO_ALPHAS[selected_index])
    return selected_alpha, {
        "selection_rule": "minimum mean clipped validation squared error",
        "selected_alpha": selected_alpha,
        "mean_squared_error_by_alpha": [
            {
                "alpha": float(alpha),
                "mean_squared_error": float(mean_squared_errors[index]),
            }
            for index, alpha in enumerate(LASSO_ALPHAS)
        ],
        "inner_fold_rows": inner_rows,
        "preprocessing_refit_within_every_inner_training_split": True,
        "inner_validation_outcomes_used_only_for_alpha_scoring": True,
    }


def fit_outcome_nuisance(
    outcome: np.ndarray, feature_matrices: list[np.ndarray], folds: np.ndarray
) -> tuple[np.ndarray, dict[str, object]]:
    prediction = np.zeros_like(outcome)
    selected_alphas: list[list[float]] = []
    nonzero_counts: list[list[int]] = []
    dictionary_rows: list[dict[str, object]] = []
    tuning_rows: list[dict[str, object]] = []
    for outer_fold in range(OUTER_FOLDS):
        held_out = folds == outer_fold
        training = ~held_out
        fold_alphas: list[float] = []
        fold_nonzero: list[int] = []
        for task in range(T):
            raw_training = feature_matrices[task][training]
            raw_held_out = feature_matrices[task][held_out]
            selected_alpha, tuning_audit = select_lasso_alpha(
                raw_training,
                outcome[training, task],
                outer_fold,
                task,
            )
            training_design, held_out_design, dictionary_audit = rank_pruned_design(
                raw_training, raw_held_out
            )
            learner = Lasso(
                alpha=selected_alpha,
                fit_intercept=True,
                max_iter=30_000,
                selection="cyclic",
            )
            learner.fit(training_design, outcome[training, task])
            raw_prediction = learner.predict(held_out_design)
            prediction[held_out, task] = np.clip(raw_prediction, 0.0, 1.0)
            fold_alphas.append(selected_alpha)
            fold_nonzero.append(int(np.count_nonzero(learner.coef_)))
            dictionary_rows.append(
                {
                    "outer_fold": outer_fold,
                    "task": task + 1,
                    **dictionary_audit,
                    "evaluation_role": "outer_held_out",
                }
            )
            tuning_rows.append(
                {
                    "outer_fold": outer_fold,
                    "task": task + 1,
                    **tuning_audit,
                }
            )
        selected_alphas.append(fold_alphas)
        nonzero_counts.append(fold_nonzero)

    residual = outcome - prediction
    intercept_only = outcome - outcome.mean(axis=0, keepdims=True)
    diagnostics = {
        "learner": (
            "task-specific cross-fitted standardized Lasso linear probability model "
            "with training-only rank-revealing dictionary pruning and [0,1] clipping"
        ),
        "outer_folds": OUTER_FOLDS,
        "inner_folds": INNER_FOLDS,
        "alpha_grid": [float(value) for value in LASSO_ALPHAS],
        "selected_alphas_by_fold_task": selected_alphas,
        "nonzero_coefficients_by_fold_task": nonzero_counts,
        "dictionary_pruning": {
            "rule": (
                "within every inner- and outer-training sample: drop constant columns, "
                "standardize by its training moments, retain a pivoted-QR basis of its "
                "training dictionary, and apply the frozen transform only to the "
                "corresponding validation or held-out units"
            ),
            "candidate_columns_per_task": int(feature_matrices[0].shape[1]),
            "minimum_nonconstant_training_columns": min(
                int(row["nonconstant_training_columns"]) for row in dictionary_rows
            ),
            "minimum_retained_training_rank": min(
                int(row["retained_training_rank"]) for row in dictionary_rows
            ),
            "maximum_retained_training_rank": max(
                int(row["retained_training_rank"]) for row in dictionary_rows
            ),
            "minimum_standardized_gram_eigenvalue": min(
                float(row["standardized_gram_min_eigenvalue"])
                for row in dictionary_rows
            ),
            "maximum_standardized_gram_condition_number": max(
                float(row["standardized_gram_condition_number"])
                for row in dictionary_rows
            ),
            "fold_task_rows": dictionary_rows,
            "nested_tuning_rows": tuning_rows,
            "all_inner_preprocessing_training_only": all(
                bool(row["preprocessing_refit_within_every_inner_training_split"])
                for row in tuning_rows
            ),
            "realized_full_rank_is_not_uniform_re_proof": True,
        },
        "repair_provenance": {
            "trigger": "exact candidate-dictionary rank deficiency",
            "trigger_uses_outcome_magnitude_or_sign": False,
            "coefficient_seen_before_geometry_repair": True,
            "changes_target_treatment_nuisance_or_projector": False,
            "changes_outcome_nuisance_and_numerical_estimate": True,
            "label": "source- and geometry-driven post-freeze repair",
        },
        "heldout_rmse": float(np.sqrt(np.mean(residual**2))),
        "intercept_only_rmse": float(np.sqrt(np.mean(intercept_only**2))),
        "heldout_mean_prediction": float(prediction.mean()),
        "heldout_prediction_min": float(prediction.min()),
        "heldout_prediction_max": float(prediction.max()),
        "treatment_nuisance": "known zero by design",
        "treatment_nuisance_error": 0.0,
        "sqrt_n_nuisance_product": 0.0,
    }
    return prediction, diagnostics


def influence_ratio(
    numerator_i: np.ndarray, denominator_i: np.ndarray
) -> dict[str, object]:
    """Form a unit-score interval, or fail explicitly without emitting a CI.

    Zero treatment variation does not identify a unique ratio. Zero empirical
    score variance does not justify a degenerate Wald interval. These checks
    are numerical requirements, not verification of population assumptions.
    """
    numerator_i = np.asarray(numerator_i, dtype=float)
    denominator_i = np.asarray(denominator_i, dtype=float)
    if (numerator_i.ndim != 1 or numerator_i.shape != denominator_i.shape
            or len(numerator_i) < 2 or not np.isfinite(numerator_i).all()
            or not np.isfinite(denominator_i).all() or np.any(denominator_i < 0)):
        raise ValueError("Finite aligned unit scores and nonnegative treatment contributions are required.")
    n = len(numerator_i)
    denominator = float(np.mean(denominator_i))
    if denominator <= 0:
        raise ValueError("No reportable estimate: projected treatment variation is zero.")
    theta = float(np.mean(numerator_i) / denominator)
    score = numerator_i - theta * denominator_i
    standard_error = float(np.std(score, ddof=1) / (math.sqrt(n) * denominator))
    if not math.isfinite(theta) or not math.isfinite(standard_error) or standard_error <= 0:
        raise ValueError("No reportable Wald interval: coefficient or fitted-score variance is invalid.")
    return {
        "theta_hat": theta,
        "standard_error": standard_error,
        "ci_95": [theta - Z_975 * standard_error, theta + Z_975 * standard_error],
        "denominator": denominator,
        "scores": score,
        "score_mean": float(score.mean()),
        "score_sd": float(score.std(ddof=1)),
        "score_empirical_fourth_moment": float(np.mean(score**4)),
        "score_standardized_fourth_moment": float(
            np.mean(score**4) / np.mean(score**2) ** 2
        ),
    }


def route_estimate(
    outcome: np.ndarray,
    treatment: np.ndarray,
    lhat: np.ndarray,
    proxy: np.ndarray,
    folds: np.ndarray,
    route: str,
) -> tuple[dict[str, object], np.ndarray, np.ndarray, list[np.ndarray]]:
    known_pi = np.eye(T) - np.ones((T, T)) / T
    full_pi, full_eigenvalues, full_gap = annihilator(proxy.mean(axis=0))
    projected_d = np.zeros_like(treatment)
    projected_y = np.zeros_like(outcome)
    fold_projectors: list[np.ndarray] = []
    fold_eigenvalues: list[np.ndarray] = []
    fold_gaps: list[float] = []
    for fold in range(OUTER_FOLDS):
        held_out = folds == fold
        training = ~held_out
        fold_pi, eigenvalues, gap = annihilator(proxy[training].mean(axis=0))
        fold_projectors.append(fold_pi)
        fold_eigenvalues.append(eigenvalues)
        fold_gaps.append(gap)
        if route == "honest_fold":
            active_pi = fold_pi
        elif route == "known_design":
            active_pi = known_pi
        elif route == "full_sample_diagnostic":
            active_pi = full_pi
        else:
            raise ValueError(route)
        projected_d[held_out] = treatment[held_out] @ active_pi
        projected_y[held_out] = (outcome[held_out] - lhat[held_out]) @ active_pi

    numerator_i = np.mean(projected_d * projected_y, axis=1)
    denominator_i = np.mean(projected_d**2, axis=1)
    result = influence_ratio(numerator_i, denominator_i)
    result.update(
        {
            "route": route,
            "selected_rank": RANK,
            "full_eigenvalues": [float(value) for value in full_eigenvalues],
            "full_eigengap": full_gap,
            "fold_eigenvalues": [
                [float(value) for value in eigenvalues]
                for eigenvalues in fold_eigenvalues
            ],
            "minimum_fold_eigengap": float(min(fold_gaps)),
            "known_full_projector_loss": operator_norm(full_pi - known_pi),
            "max_fold_known_projector_loss": float(
                max(operator_norm(pi - known_pi) for pi in fold_projectors)
            ),
            "max_fold_full_projector_loss": float(
                max(operator_norm(pi - full_pi) for pi in fold_projectors)
            ),
        }
    )
    return result, numerator_i, denominator_i, fold_projectors


def leave_one_projector_loss(proxy: np.ndarray) -> float:
    n = proxy.shape[0]
    full_mean = proxy.mean(axis=0)
    full_pi, _, _ = annihilator(full_mean)
    maximum = 0.0
    for unit in range(n):
        leave_one_mean = (n * full_mean - proxy[unit]) / (n - 1)
        leave_one_pi, _, _ = annihilator(leave_one_mean)
        maximum = max(maximum, operator_norm(leave_one_pi - full_pi))
    return float(maximum)


def max_design_correlation(
    treatment: np.ndarray, features: list[np.ndarray]
) -> float:
    maximum = 0.0
    for task in range(T):
        d = treatment[:, task]
        d_centered = d - d.mean()
        d_norm = math.sqrt(float(np.sum(d_centered**2)))
        x = features[task]
        x_centered = x - x.mean(axis=0, keepdims=True)
        x_norm = np.sqrt(np.sum(x_centered**2, axis=0))
        valid = x_norm > 1e-12
        correlations = np.zeros(x.shape[1])
        correlations[valid] = (
            d_centered @ x_centered[:, valid] / (d_norm * x_norm[valid])
        )
        maximum = max(maximum, float(np.max(np.abs(correlations))))
    return maximum


def task_diagnostics(
    outcome: np.ndarray, treatment: np.ndarray, lhat: np.ndarray
) -> dict[str, object]:
    n = outcome.shape[0]
    estimates = np.zeros(T)
    influences = np.zeros((n, T))
    denominators = np.zeros(T)
    for task in range(T):
        d = treatment[:, task]
        residual_y = outcome[:, task] - lhat[:, task]
        numerator_i = d * residual_y
        denominator_i = d**2
        denominators[task] = denominator_i.mean()
        estimates[task] = numerator_i.mean() / denominators[task]
        influences[:, task] = (
            numerator_i - estimates[task] * denominator_i
        ) / denominators[task]
    covariance = np.cov(influences, rowvar=False, ddof=1) / n
    contrast = np.column_stack((-np.ones(T - 1), np.eye(T - 1)))
    difference = contrast @ estimates
    contrast_covariance = contrast @ covariance @ contrast.T
    statistic = float(difference @ np.linalg.pinv(contrast_covariance) @ difference)
    df = int(np.linalg.matrix_rank(contrast_covariance))
    p_value = float(chi2.sf(statistic, df))
    return {
        "task_theta": [float(value) for value in estimates],
        "task_standard_error": [float(math.sqrt(value)) for value in np.diag(covariance)],
        "task_denominator": [float(value) for value in denominators],
        "max_task_range": float(estimates.max() - estimates.min()),
        "wald_equal_task_effects": statistic,
        "wald_df": df,
        "wald_p_value": p_value,
        "diagnostic_only": True,
    }


def profile_order_diagnostic(
    outcome: np.ndarray, gender_1: np.ndarray, gender_2: np.ndarray
) -> dict[str, object]:
    n = outcome.shape[0]
    estimates = []
    influences = []
    for gender, response in ((gender_1, outcome), (gender_2, 1.0 - outcome)):
        centered = gender - 0.5
        numerator_i = np.mean(centered * response, axis=1)
        denominator_i = np.mean(centered**2, axis=1)
        result = influence_ratio(numerator_i, denominator_i)
        estimates.append(float(result["theta_hat"]))
        influences.append(
            (numerator_i - estimates[-1] * denominator_i)
            / float(result["denominator"])
        )
    influence_difference = influences[0] - influences[1]
    difference = estimates[0] - estimates[1]
    standard_error = float(np.std(influence_difference, ddof=1) / math.sqrt(n))
    z_value = difference / standard_error
    return {
        "profile_1_amce": estimates[0],
        "profile_2_amce": estimates[1],
        "difference": difference,
        "difference_standard_error": standard_error,
        "z_value": float(z_value),
        "two_sided_p_value": float(2 * norm.sf(abs(z_value))),
        "diagnostic_only": True,
    }


def cross_task_diagnostic(
    outcome: np.ndarray, treatment: np.ndarray, lhat: np.ndarray
) -> dict[str, object]:
    n = outcome.shape[0]
    residual_y = outcome - lhat
    pairs = [(source, target) for source in range(T) for target in range(T) if source != target]
    moments = np.column_stack(
        [treatment[:, source] * residual_y[:, target] for source, target in pairs]
    )
    mean_moments = moments.mean(axis=0)
    covariance = np.cov(moments, rowvar=False, ddof=1) / n
    statistic = float(mean_moments @ np.linalg.pinv(covariance) @ mean_moments)
    df = int(np.linalg.matrix_rank(covariance))
    standard_errors = np.sqrt(np.diag(covariance))
    z_values = np.divide(
        mean_moments,
        standard_errors,
        out=np.zeros_like(mean_moments),
        where=standard_errors > 0,
    )
    pair_labels = [f"D_task_{source + 1}_to_Y_task_{target + 1}" for source, target in pairs]
    return {
        "pair_labels": pair_labels,
        "off_diagonal_moments": [float(value) for value in mean_moments],
        "off_diagonal_standard_errors": [float(value) for value in standard_errors],
        "max_absolute_moment": float(np.max(np.abs(mean_moments))),
        "max_absolute_z": float(np.max(np.abs(z_values))),
        "wald_zero_off_diagonal": statistic,
        "wald_df": df,
        "wald_p_value": float(chi2.sf(statistic, df)),
        "diagnostic_only": True,
    }


def gate_rows(
    metadata: dict[str, object],
    baseline: dict[str, object],
    nuisance: dict[str, object],
    max_balance_correlation: float,
    deletion_loss: float,
    tasks: dict[str, object],
    profile: dict[str, object],
    cross_task: dict[str, object],
) -> list[dict[str, object]]:
    male_probabilities = (
        list(metadata["male_probability_profile_1"])
        + list(metadata["male_probability_profile_2"])
    )
    proxy_probabilities = list(metadata["proxy_probability_by_task"])
    return [
        {"gate": "source_hash", "value": SOURCE_SHA256, "threshold": "exact", "pass": sha256(RAW_PATH) == SOURCE_SHA256},
        {"gate": "balanced_panel", "value": f"{metadata['units']}x{metadata['periods']}x2", "threshold": "1396x5x2", "pass": metadata["balanced_unit_panels"] == 1396},
        {"gate": "forced_choice_integrity", "value": metadata["forced_choice_integrity_failures"], "threshold": "0", "pass": metadata["forced_choice_integrity_failures"] == 0},
        {"gate": "gender_randomization_margin", "value": max(abs(float(value) - 0.5) for value in male_probabilities), "threshold": "<0.05", "pass": max(abs(float(value) - 0.5) for value in male_probabilities) < 0.05},
        {"gate": "proxy_randomization_margin", "value": max(abs(float(value) - 0.25) for value in proxy_probabilities), "threshold": "<0.05", "pass": max(abs(float(value) - 0.25) for value in proxy_probabilities) < 0.05},
        {"gate": "target_covariate_balance", "value": max_balance_correlation, "threshold": "<0.15", "pass": max_balance_correlation < 0.15},
        {"gate": "rank_one_fold_eigengap", "value": baseline["minimum_fold_eigengap"], "threshold": ">0.02", "pass": float(baseline["minimum_fold_eigengap"]) > 0.02},
        {"gate": "known_projector_alignment", "value": baseline["max_fold_known_projector_loss"], "threshold": "<0.15", "pass": float(baseline["max_fold_known_projector_loss"]) < 0.15},
        {"gate": "fold_projector_stability", "value": baseline["max_fold_full_projector_loss"], "threshold": "<0.10", "pass": float(baseline["max_fold_full_projector_loss"]) < 0.10},
        {"gate": "leave_one_deletion_stability", "value": deletion_loss, "threshold": "<0.01", "pass": deletion_loss < 0.01},
        {"gate": "denominator_strength", "value": baseline["denominator"], "threshold": ">0.20", "pass": float(baseline["denominator"]) > 0.20},
        {"gate": "exact_nuisance_product", "value": nuisance["sqrt_n_nuisance_product"], "threshold": "0", "pass": nuisance["sqrt_n_nuisance_product"] == 0.0},
        {"gate": "training_dictionary_min_eigenvalue", "value": nuisance["dictionary_pruning"]["minimum_standardized_gram_eigenvalue"], "threshold": ">0.01", "pass": float(nuisance["dictionary_pruning"]["minimum_standardized_gram_eigenvalue"]) > 0.01},
        {"gate": "task_effect_range", "value": tasks["max_task_range"], "threshold": "<0.15", "pass": float(tasks["max_task_range"]) < 0.15},
        {"gate": "profile_order_difference", "value": abs(float(profile["difference"])), "threshold": "<0.10", "pass": abs(float(profile["difference"])) < 0.10},
        {"gate": "cross_task_max_moment", "value": cross_task["max_absolute_moment"], "threshold": "<0.05", "pass": float(cross_task["max_absolute_moment"]) < 0.05},
        {"gate": "finite_score_fourth_moment", "value": baseline["score_empirical_fourth_moment"], "threshold": "finite", "pass": math.isfinite(float(baseline["score_empirical_fourth_moment"]))},
    ]


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def serializable_route(result: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in result.items() if key != "scores"}


def main() -> None:
    fetch_source()
    (
        outcome,
        treatment,
        gender_1,
        gender_2,
        proxy,
        feature_matrices,
        metadata,
    ) = arrays()
    n = outcome.shape[0]
    folds = make_folds(n)
    lhat, nuisance = fit_outcome_nuisance(outcome, feature_matrices, folds)

    honest, numerator_i, denominator_i, _ = route_estimate(
        outcome, treatment, lhat, proxy, folds, "honest_fold"
    )
    known, _, _, _ = route_estimate(
        outcome, treatment, lhat, proxy, folds, "known_design"
    )
    full, _, _, _ = route_estimate(
        outcome, treatment, lhat, proxy, folds, "full_sample_diagnostic"
    )
    deletion_loss = leave_one_projector_loss(proxy)
    balance = max_design_correlation(treatment, feature_matrices)
    tasks = task_diagnostics(outcome, treatment, lhat)
    profile = profile_order_diagnostic(outcome, gender_1, gender_2)
    cross_task = cross_task_diagnostic(outcome, treatment, lhat)
    gates = gate_rows(
        metadata,
        honest,
        nuisance,
        balance,
        deletion_loss,
        tasks,
        profile,
        cross_task,
    )

    sensitivity_rows: list[dict[str, object]] = []
    denominator = float(honest["denominator"])
    null_breakdown = denominator * abs(float(honest["theta_hat"]))
    empirical_off_diagonal = float(
        abs(sum(cross_task["off_diagonal_moments"])) / T
    )
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
        gamma = fraction * null_breakdown
        radius = gamma / denominator
        sensitivity_rows.append(
            {
                "gamma_fraction_of_null_breakdown": fraction,
                "gamma_bar": gamma,
                "bias_radius": radius,
                "outer_ci_low": float(honest["ci_95"][0]) - radius,
                "outer_ci_high": float(honest["ci_95"][1]) + radius,
                "contains_zero": float(honest["ci_95"][0]) - radius
                <= 0
                <= float(honest["ci_95"][1]) + radius,
            }
        )

    all_observable_gates_pass = all(bool(row["pass"]) for row in gates)
    report = {
        "status": (
            "PASS_DESIGN_CONDITIONAL_AMCE_PIPELINE_INTERNAL"
            if all_observable_gates_pass
            else "STOP_OBSERVABLE_GATE_FAILURE"
        ),
        "source": {
            "dataset_doi": "10.7910/DVN/THJYQR",
            "datafile_id": 2445995,
            "url": SOURCE_URL,
            "sha256": SOURCE_SHA256,
            "bytes": SOURCE_BYTES,
            "license": "CC0-1.0",
        },
        "analysis_design": {
            "seed": SEED,
            "outer_folds": OUTER_FOLDS,
            "inner_folds": INNER_FOLDS,
            "unit": "respondent CaseID",
            "period": "paired conjoint task",
            "outcome": "profile-1 preferred-for-admission indicator",
            "treatment": "male-label profile-1 minus profile-2 contrast",
            "proxy": "profile-1 employer-contract indicator",
            "population_rank": RANK,
            "population_projector": "I_5 - ones(5,5)/5",
            "target": "equally weighted mean of five task-specific profile-label AMCEs",
            "identification_result": "design_identification",
            "known_treatment_nuisance_result": "known_treatment_nuisance",
            "national_population_claim": False,
        },
        "metadata": metadata,
        "nuisance": nuisance,
        "baseline": serializable_route(honest),
        "known_projector_benchmark": serializable_route(known),
        "full_projector_diagnostic": serializable_route(full),
        "route_differences": {
            "honest_minus_known": float(honest["theta_hat"] - known["theta_hat"]),
            "honest_minus_full": float(honest["theta_hat"] - full["theta_hat"]),
        },
        "max_target_covariate_correlation": balance,
        "max_leave_one_projector_loss": deletion_loss,
        "task_diagnostic": tasks,
        "profile_order_diagnostic": profile,
        "cross_task_diagnostic": cross_task,
        "observable_gates": gates,
        "sensitivity": {
            "identity": "absolute bias <= Gamma_bar / projected denominator",
            "null_breakdown_numerator": null_breakdown,
            "empirical_off_diagonal_absolute_aggregate": empirical_off_diagonal,
            "grid": sensitivity_rows,
            "sampling_and_sensitivity_uncertainty_kept_separate": True,
        },
        "non_testable_or_externally_open": [
            "iid respondent-panel sampling for the narrow released-sample law",
            "no cross-task carryover and no profile-order effect beyond diagnostics",
            "root-N approximation and learner-rate adequacy at the realized sample size",
            "independent data/code review",
            "domain review of the profile-label AMCE interpretation",
        ],
        "scope_warning": (
            "The interval is internally reproduced and design-conditional for the "
            "released-sample profile-label AMCE under design_identification, known_treatment_nuisance and the main "
            "theorem's sampling/rate conditions. Diagnostics do not prove iid sampling, no "
            "carryover, CI coverage, national representativeness, domain validity, "
            "independent verification or novelty."
        ),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_csv(DIAGNOSTIC_PATH, gates)
    write_csv(SENSITIVITY_PATH, sensitivity_rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
