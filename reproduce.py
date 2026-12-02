"""Plan or execute a predefined study in an isolated output directory.

No remote operations or downloads are performed. The full original mechanism
stream and comparator design sizes are retained. Process completion and
agreement with the reference results are distinct checks; field-complete
comparison is provided by compare_run.py.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
RAW_SHA = 'b5d423e9c7e6daa9b0a2708e0e715f025094a51b32eafc3ad2220fa3ef198774'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', required=True,
        choices=['mechanism','cce','cpc','application','resampling'])
    parser.add_argument('--python', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--raw', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    output = args.output.resolve()
    protected = ['replication','current_resampling','theory','figure_reproduction','figures','checks']
    if output == ROOT or output in ROOT.parents or any(
        output.is_relative_to(ROOT/name) for name in protected):
        parser.error('Output cannot replace the repository or a reference directory.')
    if output.exists():
        parser.error('Output already exists; choose a new directory.')
    runtime = args.python.resolve()
    if not runtime.is_file():
        parser.error('Supply an existing Python executable.')
    if args.study in ['application','resampling']:
        if args.raw is None or not args.raw.is_file():
            parser.error('Supply the exact provider file using --raw; no automatic download.')
        raw = args.raw.resolve()
        if raw.stat().st_size != 578720 or hashlib.sha256(raw.read_bytes()).hexdigest() != RAW_SHA:
            parser.error('Raw-data size/SHA-256 differs; do not silently substitute versions.')
    base = output/'study/panel_inference'
    programs = dict(mechanism='simulation/full_estimator_integration.py',
        cce='simulation/cce_feedback_comparison.py',
        cpc='simulation/cpc2026_lasso_benchmark.py',
        application='application/run_hhy2014_conjoint_application.py')
    if args.study == 'resampling':
        command = [str(runtime), str(output/'current_resampling/run_resampling.py'),
            '--application',str(base/programs['application']), '--raw',str(args.raw.resolve()),
            '--output',str(output/'resampling_results')]
    else:
        command = [str(runtime), str(base/programs[args.study])]
        if args.study == 'cce':
            command += ['--repetitions','300','--seed','20261128']
        if args.study == 'cpc':
            command += ['--repetitions','60','--seed','20261129',
                '--sizes','100','400','--scenarios','strong_proxy','slow_proxy','rank_underselection']
    print(json.dumps(dict(mode='EXECUTE' if args.execute else 'PLAN_ONLY',
        study=args.study, command=command, output=str(output), downloads=False,
        additional_simulation_executed=False), indent=2), flush=True)
    if not args.execute:
        return
    # Validate all distributed input bytes before invoking archived code.
    subprocess.run([sys.executable, str(ROOT/'quick_check.py')], check=True)
    output.mkdir(parents=True, exist_ok=False)
    for name in list(programs.values())+['reproduction/cpc2026_skeleton.py']:
        target = base/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/'replication/study/panel_inference'/name, target)
    if args.study in ['application','resampling']:
        raw_target = base/'application/raw/hhy2014_immigrant_original.dta'
        raw_target.parent.mkdir(parents=True)
        shutil.copyfile(args.raw, raw_target)
    if args.study == 'resampling':
        shutil.copytree(ROOT/'current_resampling', output/'current_resampling')
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1',
        OMP_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    env.pop('PYTHONPATH', None)
    # Keep complete logs in the new workspace; do not truncate scientific errors.
    with (output/'execution.log').open('w') as log:
        result = subprocess.run(command, cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT)
    record = dict(status='COMPLETED_NOT_YET_COMPARED' if result.returncode == 0 else 'FAILED',
        study=args.study, command=command, returncode=result.returncode,
        full_reference_comparison_completed=False, new_computation_executed=True)
    (output/'run_record.json').write_text(json.dumps(record, indent=2)+'\n')
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
