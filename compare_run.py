"""Compare a completed isolated run with every applicable saved result field.

This command reads results only. Identical reference fixtures can test the
comparator but are not a fresh numerical reproduction. Coefficient hashes,
discrete design fields and generated table bytes are checked separately from
floating-point tolerances. Failures are retained in the printed report.
"""
import argparse
import importlib.util
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT/'replication/study/panel_inference'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def nested(actual, expected, path='root'):
    """Compare full JSON schemas and all leaves; never drop unknown fields."""
    failures = []
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            return [path+': changed keys/type']
        for key in expected:
            failures += nested(actual[key], expected[key], path+'.'+key)
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return [path+': changed list length/type']
        for j,(a,b) in enumerate(zip(actual,expected)):
            failures += nested(a,b,path+'.'+str(j))
    elif isinstance(expected,float):
        if not isinstance(actual,(float,int)) or not math.isclose(
                actual,expected,abs_tol=1e-10,rel_tol=1e-8):
            failures.append(path+': numerical difference')
    elif actual != expected:
        failures.append(path+': changed value')
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', required=True,
        choices=['mechanism','cce','cpc','application','resampling'])
    parser.add_argument('--output', required=True, type=Path,
        help='The isolated directory passed to reproduce.py, not its result subdirectory.')
    args = parser.parse_args()
    work = args.output.resolve()
    compare = load('field_complete_compare',ROOT/'checks/compare.py')
    results = {}
    actual = work/'study/panel_inference'
    if args.study == 'mechanism':
        a,b = [compare.read_csv(p/'simulation/output/full_estimator_integration_raw.csv')
               for p in [actual, REFERENCE]]
        if len(a) != len(b) or len(a) != 18000:
            raise ValueError('Incomplete mechanism records')
        for sample in [a,b]:
            for j,row in enumerate(sample):row['row_position'] = str(j)
        results['raw'] = compare.compare_rows(a,b,['row_position'])
        a,b = [json.loads((p/'simulation/output/full_estimator_integration.json').read_text())['summary']
               for p in [actual, REFERENCE]]
        results['summary'] = compare.compare_rows(a,b,['scenario','units'])
    elif args.study in ['cce','cpc']:
        folder = 'feedback_cce' if args.study == 'cce' else 'feedback_cpc_lasso'
        aroot,broot = [p/'simulation/output'/folder for p in [actual,REFERENCE]]
        keys = ['n','kappa','rho','replication','method'] if args.study == 'cce' else [
            'n','scenario','rho','replication','method']
        for name,key in [('replications.csv',keys),
                ('summary.csv',[k for k in keys if k != 'replication'])]:
            results[name] = compare.compare_rows(compare.read_csv(aroot/name),compare.read_csv(broot/name),key)
        if args.study == 'cpc':
            results['folds'] = compare.compare_rows(compare.read_csv(aroot/'fold_diagnostics.csv'),
                compare.read_csv(broot/'fold_diagnostics.csv'),keys+['fold'])
        results['table'] = dict(passed=(aroot/'manuscript_table.tex').read_bytes()==(
            broot/'manuscript_table.tex').read_bytes())
    elif args.study == 'application':
        aroot,broot = [p/'application/output' for p in [actual,REFERENCE]]
        name = 'hhy2014_conjoint_application.json'
        failures = nested(json.loads((aroot/name).read_text()),json.loads((broot/name).read_text()))
        results['application_JSON'] = dict(passed=not failures,failures=failures)
        for name in ['hhy2014_conjoint_diagnostics.csv','hhy2014_conjoint_sensitivity.csv']:
            a,b = [compare.read_csv(p/name) for p in [aroot,broot]]
            for sample in [a,b]:
                for j,row in enumerate(sample):row['row_position'] = str(j)
            results[name] = compare.compare_rows(a,b,['row_position'])
    else:
        module = load('resampling_aggregate_check',ROOT/'checks/verify_resampling.py')
        app = REFERENCE/'application/output'
        report = module.verify_run(work/'resampling_results',app/'hhy2014_conjoint_resampling.json',
            app/'hhy2014_conjoint_application.json',ROOT/'current_resampling/run_resampling.py',
            ROOT/'current_resampling/randomization_tools.py')
        results['resampling'] = dict(passed=report['status'].startswith('PASS_'),record=report)
    okay = all(row['passed'] and not row.get('coefficient_hash_mismatches') for row in results.values())
    print(json.dumps(dict(status='PASS_RESULT_COMPARISON' if okay else 'FAIL_RESULT_COMPARISON',
        study=args.study,results=results,new_model_fits=0,new_random_draws=0,
        comparison_alone_proves_fresh_execution=False),indent=2))
    raise SystemExit(0 if okay else 1)


if __name__ == '__main__':
    main()
