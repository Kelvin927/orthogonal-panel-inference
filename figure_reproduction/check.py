"""Redraw the article figure and compare the actual PDF, without model fits.

PDF bytes may differ because a graphics backend chooses document identifiers.
The comparison therefore checks the full text and every rendered pixel, as
well as the saved numerical cells. It is a same-host figure check only.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import pymupdf

HERE = Path(__file__).resolve().parent


def main():
    source = HERE/'coverage_cells.json'
    reference = HERE.parent/'figures/gate_coverage_journal.pdf'
    with tempfile.TemporaryDirectory(prefix='panel-inference-figure-') as folder:
        output = Path(folder)/'coverage.pdf'
        run = subprocess.run([sys.executable, str(HERE/'draw_coverage.py'),
            '--output', str(output)], capture_output=True, text=True, timeout=120)
        if run.returncode:
            raise RuntimeError(run.stdout+run.stderr)
        record = json.loads(output.with_suffix('.json').read_text())
        assert record['cells'] == json.loads(source.read_text())['cells']
        assert record['source_sha256'] == hashlib.sha256(source.read_bytes()).hexdigest()
        with pymupdf.open(reference) as old, pymupdf.open(output) as new:
            assert len(old) == len(new) == 1
            assert old[0].rect == new[0].rect
            assert old[0].get_text() == new[0].get_text()
            scale = pymupdf.Matrix(240/72, 240/72)
            assert old[0].get_pixmap(matrix=scale).samples == new[0].get_pixmap(matrix=scale).samples
        assert record['new_fits'] == record['new_simulation_draws'] == 0
    print(json.dumps(dict(status='PASS_CURRENT_FIGURE_SAME_HOST', cells=18,
        text_equal=True, all_pixels_equal_at_dpi=240, new_model_fits=0,
        new_simulation_draws=0, other_hosts_tested=False), indent=2))


if __name__ == '__main__':
    main()
