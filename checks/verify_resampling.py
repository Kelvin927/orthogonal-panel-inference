"""Check public aggregate resampling evidence without fitting any model.

This checks all historical report fields, draw-summary arithmetic and source
bindings. It does not regenerate RNG vectors, establish design assumptions,
verify coverage or certify the manuscript's scientific contribution.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def compare(old, new, path='root', counters=None):
    """Require every old key and numerical leaf, allowing explicit new metadata."""
    counters = counters if counters is not None else dict(leaves=0, floats=0, nonexact_floats=0)
    if isinstance(old, dict):
        require(isinstance(new,dict) and old.keys() <= new.keys(), 'Missing report keys: '+path)
        for key,value in old.items(): compare(value,new[key],path+'.'+key,counters)
    elif isinstance(old,list):
        require(isinstance(new,list) and len(old)==len(new), 'Changed report list: '+path)
        for j,(a,b) in enumerate(zip(old,new)): compare(a,b,path+'.'+str(j),counters)
    elif isinstance(old,float):
        require(isinstance(new,(int,float)) and np.isfinite(new) and
            abs(old-new)<=1e-10+1e-7*abs(old), 'Numerical report mismatch: '+path)
        counters['leaves']+=1; counters['floats']+=1; counters['nonexact_floats']+=old!=new
    else:
        require(old==new, 'Report value mismatch: '+path)
        counters['leaves']+=1
    return counters


def verify_run(folder, historical_report, historical_application, source, tools):
    """Validate a completed successor's aggregate evidence against its inputs."""
    run=read(folder/'execution.json'); report=read(folder/'report.json')
    require(run['status']=='PASS_CURRENT_TOTAL_STATISTIC_RESAMPLING','Incomplete successor run')
    require(digest(folder/'report.json')==run['report_sha256'] and
        digest(folder/'draws.csv')==run['draws_sha256'],'Changed current resampling results')
    bindings=run.get('distribution_source_sha256',run)
    require(digest(source)==bindings['entrypoint_sha256'] and digest(tools)==bindings['tools_sha256'],
        'Current execution source differs')
    require(run['application_sha256'] in {'7fe49b888884bf4a45aa1443dd309ad02f41c4799485cf16a0d6da004c9277d6','cb795bcb9e1bd13f38557da1b2976b866ec7a2d1e15b4205386b7a133c361b3c'} and
        run['raw_sha256']=='b5d423e9c7e6daa9b0a2708e0e715f025094a51b32eafc3ad2220fa3ef198774',
        'Unexpected original application or raw-data identity')
    require(run['fit_count']==3525 and run['complete_CV_blocks']==len(run['blocks'])==25 and
        all(row['inner_fits']==140 for row in run['blocks']) and not run['warning_categories'],
        'Incomplete original nested fitting schedule')
    pairs={(row['outer_fold'],row['task']) for row in run['blocks']}
    require(pairs=={(fold,task) for fold in range(5) for task in range(5)},'Incorrect fold/task inventory')
    expected=read(historical_application)['nuisance']['selected_alphas_by_fold_task']
    require(run['selected_alphas']==expected and
        all(row['selected_alpha']==expected[row['outer_fold']][row['task']] for row in run['blocks']),
        'Changed selected nuisance penalties')
    require(run['seed']==5902 and run['batch']==137 and
        run['multiplier_draws']==run['randomization_draws']==report['replications']==9999,
        'Changed randomization schedule')
    require(run['actual_zero_denominator_draws']==0 and run['minimum_randomization_denominator']>0,
        'Inspect changed realized design support')
    for key in ['scientific_assumptions_verified','Wald_coverage_verified',
                'all_studies_reproduced','scientific_validity_certified']:
        require(run[key] is False,'Unsupported scientific approval: '+key)
    counts=compare(read(historical_report),report)
    with (folder/'draws.csv').open(newline='') as handle:
        reader=csv.reader(handle)
        require(next(reader)==['fixed_fit_multiplier_statistic','global_sharp_null_design_statistic'],
            'Wrong scalar-draw schema')
        draws=np.asarray([[float(a),float(b)] for a,b in reader])
    require(draws.shape==(9999,2) and np.isfinite(draws).all(),'Invalid scalar draws')
    multiplier,randomization=draws.T
    observed=report['sharp_null_randomization']['observed_theta']
    exceedances=int(np.count_nonzero(np.abs(randomization)>=abs(observed)))
    require(exceedances==run['exceedances']==20,'Changed sharp-null exceedance count')
    close=lambda a,b: abs(a-b)<=1e-12
    require(close(report['sharp_null_randomization']['two_sided_monte_carlo_p_value'],(1+exceedances)/10000),
        'Incorrect plus-one p value')
    require(close(report['score_multiplier']['multiplier_standard_error'],float(np.std(multiplier,ddof=1))),
        'Multiplier standard deviation differs from draws')
    for value,expected_value in zip(report['score_multiplier']['percentile_ci_95'],np.quantile(multiplier,[.025,.975])):
        require(close(value,float(expected_value)),'Multiplier percentile differs from draws')
    null=report['sharp_null_randomization']
    require(close(null['null_draw_mean'],float(np.mean(randomization))) and
        close(null['null_draw_standard_deviation'],float(np.std(randomization,ddof=1))),
        'Design mean/standard deviation differs from draws')
    for q,value in null['null_quantiles'].items():
        require(close(value,float(np.quantile(randomization,float(q)))),'Design quantile differs from draws')
    return dict(status='PASS_CURRENT_RESAMPLING_AGGREGATES',**counts,
        fit_count=3525,multiplier_draws=9999,randomization_draws=9999,exceedances=20,
        all_historical_report_fields_reconciled=True, fresh_models_fitted_by_this_check=False,
        RNG_vectors_regenerated_by_this_check=False, Wald_coverage_verified=False,scientific_validity_certified=False)



if __name__=='__main__':
    raise SystemExit('Use python quick_check.py --extended from the repository root.')
