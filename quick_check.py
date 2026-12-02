"""Verify saved evidence without fitting models, downloading data or drawing RNGs."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
STUDY = ROOT/'replication/study/panel_inference'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a, b):
    require(math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12),
            'Saved arithmetic differs: '+str((a, b)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--extended', action='store_true')
    args = parser.parse_args()
    manifest = json.loads((ROOT/'MANIFEST.json').read_text())
    # Git metadata and explicitly ignored local work are not release payloads.
    ignored = {'.git','.venv','runs','__pycache__'}
    actual = {str(path.relative_to(ROOT)) for path in ROOT.rglob('*')
        if path.is_file() and not any(part in ignored for part in path.relative_to(ROOT).parts)
        and path.name != '.DS_Store' and path.suffix != '.pyc'}
    require(actual == {row['path'] for row in manifest['files']}|{'MANIFEST.json'},
            'Unexpected or missing release files; inspect before adding or uploading.')
    for row in manifest['files']:
        path = ROOT/row['path']
        require(not path.is_symlink() and path.resolve().is_relative_to(ROOT), 'Unsafe path')
        require(path.stat().st_size == row['bytes'] and digest(path) == row['sha256'],
                'Changed distributed file: '+row['path'])
    output = STUDY/'simulation/output'
    mechanism = json.loads((output/'full_estimator_integration.json').read_text())
    rows = read_csv(output/'full_estimator_integration_raw.csv')
    require(len(rows) == 18000, 'Incomplete mechanism records')
    grouped = {}
    for row in rows:
        grouped.setdefault((row['scenario'], int(row['units'])), []).append(row)
    require(len(grouped) == len(mechanism['summary']) == 18, 'Changed mechanism cells')
    cells = json.loads((ROOT/'figure_reproduction/coverage_cells.json').read_text())
    require(cells['source_sha256'] == digest(output/'full_estimator_integration.json'),
            'Plot cells refer to a different mechanism summary')
    require(len(cells['cells']) == 18, 'Incomplete plotted cells')
    seen = set()
    z = 1.959963984540054
    for summary in mechanism['summary']:
        key = (summary['scenario'], summary['units'])
        sample = grouped[key]
        n = len(sample)
        require(n == summary['replications'] == 1000, 'Changed cell size')
        errors = [float(row['theta_hat'])-mechanism['theta_true'] for row in sample]
        close(summary['bias'], math.fsum(errors)/n)
        close(summary['rmse'], math.sqrt(math.fsum(x*x for x in errors)/n))
        coverage = math.fsum(float(row['covered']) for row in sample)/n
        close(summary['coverage_95'], coverage)
        matches = [c for c in cells['cells'] if (c['scenario'], c['units']) == key]
        require(len(matches) == 1 and key not in seen, 'Duplicate/missing plot cell')
        seen.add(key)
        cell = matches[0]
        require(cell['replications'] == n, 'Changed plotted count')
        close(cell['coverage'], coverage)
        center = (coverage+z*z/(2*n))/(1+z*z/n)
        half = z*math.sqrt(coverage*(1-coverage)/n+z*z/(4*n*n))/(1+z*z/n)
        close(cell['wilson_low'], center-half)
        close(cell['wilson_high'], center+half)
    for folder, count, keys in [
        ('feedback_cce',21600,['n','kappa','rho','replication','method']),
        ('feedback_cpc_lasso',3600,['n','scenario','rho','replication','method'])]:
        sample = read_csv(output/folder/'replications.csv')
        require(len(sample) == count, 'Incomplete comparator records: '+folder)
        require(len({tuple(row[k] for k in keys) for row in sample}) == count,
                'Duplicate comparator records: '+folder)
        record = json.loads((output/folder/'manifest.json').read_text())
        for name, expected in record['output_sha256'].items():
            require(digest(output/folder/name) == expected, 'Changed comparator output: '+name)
        program = 'cce_feedback_comparison.py' if folder == 'feedback_cce' else 'cpc2026_lasso_benchmark.py'
        require(digest(output.parent/program) == record['distribution_source_sha256'],
                'Changed distributed comparator source: '+program)
        spec = importlib.util.spec_from_file_location('generation_source_check',
            output.parent/'generation_provenance.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.verify_generation_source(output.parent/program,record['script_sha256'])
    require(len(read_csv(output/'feedback_cpc_lasso/fold_diagnostics.csv')) == 4320,
            'Incomplete CPC folds')
    require(len(read_csv(ROOT/'current_resampling/draws.csv')) == 9999,
            'Incomplete scalar resampling pairs')
    extra = []
    if args.extended:
        # Work in a temporary copy because the original finite controls write
        # deterministic receipts beside their source. References stay read-only.
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        env.pop('PYTHONPATH', None)
        with tempfile.TemporaryDirectory(prefix='panel-inference-finite-controls-') as folder:
            work = Path(folder)
            shutil.copytree(ROOT/'theory', work/'theory')
            shutil.copytree(ROOT/'current_resampling', work/'current_resampling')
            paths = ['theory/test_math.py', 'theory/proof_checks/nodewise/check.py',
                'theory/proof_checks/primitive_design/check.py',
                'theory/proof_checks/uniform_transfer/check.py',
                'theory/source_review/check_joint.py', 'current_resampling/test_randomization.py']
            for name in paths:
                result = subprocess.run([sys.executable, str(work/name)], cwd=work,
                    env=env, capture_output=True, text=True, timeout=120)
                require(result.returncode == 0, name+'\n'+result.stdout+result.stderr)
                extra.append(name)
        spec = importlib.util.spec_from_file_location('saved_resampling_check',
            ROOT/'checks/verify_resampling.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        application = STUDY/'application/output'
        record = module.verify_run(ROOT/'current_resampling',
            application/'hhy2014_conjoint_resampling.json',
            application/'hhy2014_conjoint_application.json',
            ROOT/'current_resampling/run_resampling.py',
            ROOT/'current_resampling/randomization_tools.py')
        require(record['exceedances'] == 20, 'Changed randomization result')
        extra.append('saved_resampling_aggregates')
    print(json.dumps(dict(status='PASS_DISTRIBUTED_EVIDENCE',
        hashed_files=len(manifest['files']), mechanism_cells=18,
        mechanism_bias_RMSE_coverage_reconciled=True, plotted_Wilson_limits=18,
        extended_checks=extra, new_model_fits=0, new_random_draws=0,
        scientific_assumptions_verified=False, publication_authorized=False), indent=2))


if __name__ == '__main__':
    main()
