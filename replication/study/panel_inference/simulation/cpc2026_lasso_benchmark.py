#!/usr/bin/env python3
"""Source-aligned Chen--Polselli--Clarke v1 algorithm with fitted Lasso nuisances.

This is a new fixed-T comparison, not a reproduction of their published tables.
Source: arXiv:2608.01137v1, (2.13)--(2.14), (3.17), Algorithm 1, Table B.1.
Projection uses all X before unit splitting in the source-aligned full route.
Honest and oracle routes change only this projection information set.

Conditional on the declared projector, learner fitting, feature scaling and
penalty selection use outer training responses only. The full route deliberately
retains all-X dependence through that projector. Inner cross-validation keeps
a whole unit in one fold.
Lasso paths select the penalty with minimum validation mean squared error.
No oracle nuisance values enter a fitted learner.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import platform
import sys
import warnings

import numpy as np
from sklearn.linear_model import lasso_path
from sklearn.exceptions import ConvergenceWarning
import sklearn
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reproduction"))
from cpc2026_skeleton import estimate_cce_projection_alpha, unit_folds, validate_folds

OUT = HERE / "output" / "feedback_cpc_lasso"
TRUTH = 1.4
T, P, RANK = 8, 16, 2
OUTER_FOLDS, INNER_FOLDS = 2, 3
RANK_ALPHA = .05
PENALTY_FRACTIONS = np.geomspace(1., .005, 20)
NORMAL_975 = 1.959963984540054


def fit_lasso(x_train, y_train, x_test, units, seed):
    """Fit an unpenalized-origin sparse linear map, tuned on training units.

    There is no intercept in the prespecified linear DGP. Scaling divides by
    training RMS without centering, so projection commutes with predictions.
    Each candidate alpha is a fraction of that inner training set's own
    alpha_max. This fraction-grid convention is explicit and is not claimed
    to match an unspecified software default in the source article.
    """
    ids = np.unique(units)
    if len(ids) < INNER_FOLDS:
        raise ValueError("Not enough training units for grouped penalty selection.")
    inner = unit_folds(len(ids), INNER_FOLDS, seed)
    errors = np.zeros(len(PENALTY_FRACTIONS))
    total = 0

    def path(design, response):
        scale = np.sqrt(np.mean(design**2, axis=0))
        scale = np.maximum(scale, 1e-10)
        standardized = design/scale
        maximum = max(float(np.max(np.abs(standardized.T@response)))/len(response), 1e-8)
        alphas = maximum*PENALTY_FRACTIONS
        # Convergence warnings are failures, not silently accepted predictions.
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            _, coefficients, gaps = lasso_path(standardized, response,
                alphas=alphas, max_iter=10000, tol=1e-7)
        return coefficients/scale[:,None], alphas, gaps

    for validation_index in inner:
        validation_ids = ids[validation_index]
        is_validation = np.isin(units, validation_ids)
        assert not set(units[~is_validation]) & set(units[is_validation])
        coefficients, _, _ = path(x_train[~is_validation],y_train[~is_validation])
        difference = y_train[is_validation,None]-x_train[is_validation]@coefficients
        errors += np.sum(difference**2,axis=0)
        total += int(is_validation.sum())
    selected = int(np.argmin(errors/total))
    coefficients,alphas,gaps = path(x_train,y_train)
    beta = coefficients[:,selected]
    return x_test@beta,beta,dict(penalty=float(alphas[selected]),
        penalty_fraction=float(PENALTY_FRACTIONS[selected]),
        cv_mse=float(errors[selected]/total),dual_gap=float(gaps[selected]),
        selected_variables=int(np.count_nonzero(beta)))


def estimate_from_scores(v, outcome, projectors, folds):
    """Literal projected partialling-out equation (3.17), DML2 aggregation."""
    pv=np.empty_like(v); py=np.empty_like(outcome)
    for k,evaluation in enumerate(folds):
        matrix=projectors[k]
        pv[evaluation]=v[evaluation]@matrix
        py[evaluation]=outcome[evaluation]@matrix
    numerator=float(np.mean(np.sum(pv*py,axis=1))/T)
    denominator=float(np.mean(np.sum(pv**2,axis=1))/T)
    if not np.isfinite(denominator) or denominator <= 1e-12:
        raise ValueError("Nonpositive projected treatment denominator.")
    theta=numerator/denominator
    score=np.sum(pv*(py-theta*pv),axis=1)/T
    se=float(np.sqrt(np.mean(score**2)/len(v))/denominator)
    if not np.isfinite(theta) or not np.isfinite(se) or se <= 0:
        raise ValueError("No reportable Wald interval: coefficient or fitted-score variance is invalid.")
    # Independent idempotence contraction verifies the equation implemented.
    direct_numerator=0.;direct_denominator=0.
    for k,evaluation in enumerate(folds):
        direct_numerator+=np.sum((v[evaluation]@projectors[k])*outcome[evaluation])
        direct_denominator+=np.sum((v[evaluation]@projectors[k])*v[evaluation])
    contraction_error=abs(theta-direct_numerator/direct_denominator)
    assert contraction_error < 1e-9
    fold_estimates=[float(np.sum(pv[i]*py[i])/np.sum(pv[i]**2)) for i in folds]
    return dict(estimate=float(theta),se=se,denominator=denominator,
        score_mean=float(np.mean(score)),contraction_error=contraction_error,
        dml1_equal_fold_estimate=float(np.mean(fold_estimates)))


def fitted_route(data,folds,route,seed):
    """Use actual training estimates; the route changes no other tuning rule."""
    x,y,d=data["x"],data["y"],data["d"]
    n=len(y);all_units=np.arange(n)
    if route=="full":
        common=estimate_cce_projection_alpha(x,alpha=RANK_ALPHA)
    elif route not in ("honest","oracle"):
        raise ValueError("Unknown projection information set.")
    v=np.empty_like(d);outcome=np.empty_like(y)
    matrices=[];diagnostics=[]
    nuisance_a=np.empty_like(d);nuisance_h=np.empty_like(y)
    for k,evaluation in enumerate(folds):
        training=np.setdiff1d(all_units,evaluation,assume_unique=True)
        assert not set(training)&set(evaluation)
        if route=="oracle":
            matrix=data["pi0"];rank=RANK;threshold_margin=float("nan")
        else:
            result=common if route=="full" else estimate_cce_projection_alpha(x[training],alpha=RANK_ALPHA)
            matrix=result.projection;rank=result.rank
            threshold_margin=float(result.eigenvalues[RANK-1]-result.threshold)
        assert np.linalg.norm(matrix@matrix-matrix,2)<1e-10
        matrices.append(matrix)
        projected_x=np.einsum("ts,nsp->ntp",matrix,x)
        train_x=projected_x[training].reshape(-1,P)
        test_x=projected_x[evaluation].reshape(-1,P)
        train_ids=np.repeat(training,T)
        predicted_m,beta_m,m_record=fit_lasso(train_x,(d[training]@matrix).ravel(),
            test_x,train_ids,seed+100*k)
        predicted_l,beta_l,l_record=fit_lasso(train_x,(y[training]@matrix).ravel(),
            test_x,train_ids,seed+100*k)
        # Reconstruct raw nuisance functions. Because they are linear without
        # an intercept, projecting X beta equals prediction from projected X.
        raw_m=np.einsum("ntp,p->nt",x[evaluation],beta_m)
        raw_l=np.einsum("ntp,p->nt",x[evaluation],beta_l)
        assert np.allclose(raw_m@matrix,predicted_m.reshape(-1,T))
        assert np.allclose(raw_l@matrix,predicted_l.reshape(-1,T))
        v[evaluation]=d[evaluation]-raw_m
        outcome[evaluation]=y[evaluation]-raw_l
        nuisance_a[evaluation]=raw_m-data["m0"][evaluation]
        nuisance_h[evaluation]=TRUTH*nuisance_a[evaluation]-(raw_l-data["l0"][evaluation])
        diagnostics.append(dict(fold=k,training_units=len(training),evaluation_units=len(evaluation),
            training_index_sha256=hashlib.sha256(training.astype("<i8").tobytes()).hexdigest(),
            evaluation_index_sha256=hashlib.sha256(evaluation.astype("<i8").tobytes()).hexdigest(),
            rank=rank,threshold_margin=threshold_margin,
            projector_loss=float(np.linalg.norm(matrix-data["pi0"],2)),
            m_penalty=m_record["penalty"],l_penalty=l_record["penalty"],
            m_penalty_fraction=m_record["penalty_fraction"],l_penalty_fraction=l_record["penalty_fraction"],
            m_cv_mse=m_record["cv_mse"],l_cv_mse=l_record["cv_mse"],
            m_dual_gap=m_record["dual_gap"],l_dual_gap=l_record["dual_gap"],
            m_coefficient_sha256=hashlib.sha256(beta_m.astype("<f8").tobytes()).hexdigest(),
            l_coefficient_sha256=hashlib.sha256(beta_l.astype("<f8").tobytes()).hexdigest()))
    result=estimate_from_scores(v,outcome,matrices,folds)
    result.update(nuisance_rm=float(np.sqrt(np.mean(nuisance_a**2))),
        nuisance_rh=float(np.sqrt(np.mean(nuisance_h**2))),
        root_n_product=float(np.sqrt(n)*np.sqrt(np.mean(nuisance_a**2)*np.mean(nuisance_h**2))),
        max_projector_loss=max(r["projector_loss"] for r in diagnostics),
        all_ranks_correct=int(all(r["rank"]==RANK for r in diagnostics)))
    return result,diagnostics


def generate(seed,n,scenario,rho):
    """Two-factor sparse linear DGP, with explicit out-of-assumption stresses."""
    rng=np.random.default_rng(seed)
    times=np.linspace(-1.,1.,T)
    f,_=np.linalg.qr(np.column_stack([np.ones(T),times]))
    f=f*np.sqrt(T)
    loading_directions,_=np.linalg.qr(np.column_stack([np.ones(P),np.linspace(-1.,1.,P)]))
    strength=.1 if scenario=="rank_underselection" else .8
    loading_mean=loading_directions*np.sqrt(P)*np.array([1.,strength])
    loading=loading_mean[None,:,:]+.1*rng.normal(size=(n,P,RANK))
    noise_scale=.5*n**.3 if scenario=="slow_proxy" else .5
    x=np.einsum("tr,npr->ntp",f,loading)+noise_scale*rng.normal(size=(n,T,P))
    beta_m=np.zeros(P);beta_m[:2]=[.5,-.35]
    beta_g=np.zeros(P);beta_g[:2]=[-.2,.3]
    m0=np.einsum("ntp,p->nt",x,beta_m)
    l0=np.einsum("ntp,p->nt",x,TRUTH*beta_m+beta_g)
    gamma=.8*rng.normal(size=(n,RANK))
    lam=rho*gamma+.5*rng.normal(size=(n,RANK))
    d=m0+gamma@f.T+rng.normal(size=(n,T))
    y=l0+TRUTH*(d-m0)+lam@f.T+rng.normal(size=(n,T))
    return dict(x=x,d=d,y=y,m0=m0,l0=l0,pi0=np.eye(T)-f@f.T/T)


def write_csv(path,rows):
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader();writer.writerows(rows)


def main(repetitions,seed,sizes,scenarios):
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[];fold_rows=[]
    routes={"full":"chen_v1_algorithm_lasso_dml2", "honest":"honest_projection_lasso_dml2",
            "oracle":"oracle_projection_lasso_dml2"}
    with threadpool_limits(limits=1):
        for n in sizes:
            for scenario_id,scenario in enumerate(scenarios):
                for rho in (0.,.55):
                    for rep in range(repetitions):
                        data_seed=np.random.SeedSequence([seed,n,scenario_id,int(100*rho),rep])
                        data=generate(data_seed,n,scenario,rho)
                        fold_seed=seed+rep+31*n
                        folds=unit_folds(n,OUTER_FOLDS,fold_seed)
                        validate_folds(folds,n)
                        for route,method in routes.items():
                            result,diag=fitted_route(data,folds,route,fold_seed)
                            rows.append(dict(n=n,scenario=scenario,rho=rho,replication=rep,method=method,
                                **result,error=float(result["estimate"]-TRUTH),
                                covered=int(abs(result["estimate"]-TRUTH)<=NORMAL_975*result["se"])))
                            for record in diag:
                                fold_rows.append(dict(n=n,scenario=scenario,rho=rho,replication=rep,method=method,**record))
                        # Oracle nuisances isolate projection error from training.
                        for method,matrix in (("oracle_projection_oracle_nuisance",data["pi0"]),
                            ("full_projection_oracle_nuisance",estimate_cce_projection_alpha(data["x"],alpha=RANK_ALPHA).projection)):
                            result=estimate_from_scores(data["d"]-data["m0"],data["y"]-data["l0"],[matrix]*OUTER_FOLDS,folds)
                            rows.append(dict(n=n,scenario=scenario,rho=rho,replication=rep,method=method,
                                **result,nuisance_rm=0.,nuisance_rh=0.,root_n_product=0.,
                                max_projector_loss=float(np.linalg.norm(matrix-data["pi0"],2)),
                                all_ranks_correct=int(np.linalg.matrix_rank(np.eye(T)-matrix,tol=1e-8)==RANK),
                                error=float(result["estimate"]-TRUTH),
                                covered=int(abs(result["estimate"]-TRUTH)<=NORMAL_975*result["se"])))
    summary=[]
    keys=sorted({(r["n"],r["scenario"],r["rho"],r["method"]) for r in rows})
    for n,scenario,rho,method in keys:
        selected=[r for r in rows if (r["n"],r["scenario"],r["rho"],r["method"])==(n,scenario,rho,method)]
        errors=np.array([r["error"] for r in selected]);se=np.array([r["se"] for r in selected])
        coverage=float(np.mean([r["covered"] for r in selected]))
        count=len(selected);z2=NORMAL_975**2
        center=(coverage+z2/(2*count))/(1+z2/count)
        half=NORMAL_975*np.sqrt(coverage*(1-coverage)/count+z2/(4*count**2))/(1+z2/count)
        summary.append(dict(n=n,scenario=scenario,rho=rho,method=method,repetitions=len(selected),
            bias=float(errors.mean()),rmse=float(np.sqrt(np.mean(errors**2))),
            empirical_sd=float(errors.std(ddof=1)),mean_se=float(se.mean()),coverage=coverage,
            coverage_mcse=float(np.sqrt(coverage*(1-coverage)/len(selected))),
            coverage_wilson_lower=float(center-half),coverage_wilson_upper=float(center+half),
            mean_nuisance_rm=float(np.mean([r["nuisance_rm"] for r in selected])),
            mean_nuisance_rh=float(np.mean([r["nuisance_rh"] for r in selected])),
            mean_root_n_product=float(np.mean([r["root_n_product"] for r in selected])),
            rank_recovery=float(np.mean([r["all_ranks_correct"] for r in selected])),
            mean_max_projector_loss=float(np.mean([r["max_projector_loss"] for r in selected]))))
    write_csv(OUT/"replications.csv",rows);write_csv(OUT/"fold_diagnostics.csv",fold_rows)
    write_csv(OUT/"summary.csv",summary)
    labels={"chen_v1_algorithm_lasso_dml2":"Chen v1 algorithm, Lasso",
        "honest_projection_lasso_dml2":"Honest projection, Lasso",
        "oracle_projection_lasso_dml2":"Oracle projection, Lasso",
        "oracle_projection_oracle_nuisance":"Oracle projection and nuisances"}
    table=[r"\begin{table}[H]",r"\centering",
        r"\caption{Source-aligned Lasso comparison at $N="+str(max(sizes))+r"$, $\rho=0.55$; "+str(repetitions)+r" replications per design.}",
        r"\label{tab:feedback-cpc-lasso}",r"\begin{tabularx}{\textwidth}{@{}Yrrrr@{}}",r"\toprule",
        r"Method & RMSE & Mean SE & Coverage & Rank rate \\",r"\midrule"]
    for index,scenario in enumerate(scenarios):
        table.append(r"\multicolumn{5}{@{}l}{\textit{"+scenario.replace("_"," ")+r"}} \\")
        for method,label in labels.items():
            record=next(r for r in summary if r["n"]==max(sizes) and r["rho"]==.55 and r["scenario"]==scenario and r["method"]==method)
            table.append(label+" & "+f'{record["rmse"]:.4f} & {record["mean_se"]:.4f} & {record["coverage"]:.3f} & {record["rank_recovery"]:.3f}'+r" \\")
        if index<len(scenarios)-1:table.append(r"\addlinespace")
    table.extend([r"\bottomrule",r"\end{tabularx}",r"\end{table}"])
    (OUT/"manuscript_table.tex").write_text("\n".join(table)+"\n")
    manifest=dict(status="EXECUTED_SOURCE_ALIGNED_LASSO_ALGORITHM_COMPARISON",source="https://arxiv.org/html/2608.01137v1",
        original_paper_tables_reproduced=False,source_authors_code_used=False,
        all_literal_source_assumptions_verified=False,
        source_locator=["(2.13)--(2.14)","(3.17)","Algorithm 1: DML2", "Table B.1: minimum-CV-error Lasso"],
        seed=seed,repetitions=repetitions,sizes=sizes,scenarios=scenarios,truth=TRUTH,
        t=T,p=P,true_rank=RANK,outer_folds=OUTER_FOLDS,inner_folds=INNER_FOLDS,rank_alpha=RANK_ALPHA,
        penalty_fractions=PENALTY_FRACTIONS.tolist(),raw_rows=len(rows),fold_rows=len(fold_rows),summary_rows=len(summary),
        software=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        projection_module_sha256=hashlib.sha256((HERE.parent/"reproduction/cpc2026_skeleton.py").read_bytes()).hexdigest(),
        output_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (OUT/"replications.csv",OUT/"fold_diagnostics.csv",OUT/"summary.csv",OUT/"manuscript_table.tex")},
        implementation_choices=["Two unit outer folds; three grouped inner folds", "20 descending penalty fractions; training-only RMS scales; no intercept", "Conventional unit-cluster sandwich without degrees-of-freedom correction"],
        limitations=["Not the source's published Monte Carlo DGP, tables, software or application", "Fixed T is not its joint N,T asymptotic sequence", "Gaussian data are outside the main bounded-envelope deletion interface", "Slow-proxy cells increase covariate noise with N", "Rank-underselection cells violate the relative-threshold signal margin", "Source literal conditional expectation of X's own residual is not repaired by this algorithmic comparison"])
    (OUT/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(dict(status=manifest["status"],raw_rows=len(rows),summary_rows=len(summary)),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repetitions",type=int,default=60)
    parser.add_argument("--seed",type=int,default=20261129)
    parser.add_argument("--sizes",type=int,nargs="+",default=[100,400])
    parser.add_argument("--scenarios",nargs="+",choices=["strong_proxy","slow_proxy","rank_underselection"],
                        default=["strong_proxy","slow_proxy","rank_underselection"])
    args=parser.parse_args()
    if args.repetitions<2 or any(n<20 for n in args.sizes):
        parser.error("Use at least two repetitions and sample sizes at least twenty.")
    main(args.repetitions,args.seed,args.sizes,args.scenarios)
