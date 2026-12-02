COVERAGE FIGURE REPRODUCTION

The figure displays 18 reference coverage estimates with their Wilson
intervals, arranged by sample size and simulation mechanism on a common
probability scale. Rendering does not fit models or generate observations.

  python3 figure_reproduction/draw_coverage.py --output runs/coverage.pdf
  python3 figure_reproduction/check.py

The renderer requires Matplotlib, PyMuPDF, XeLaTeX, kpsewhich, unicode-math
and the TeX Gyre Termes text and mathematics fonts. Existing output paths
are refused. Outputs comprise a vector PDF, a preview PNG and a JSON record.

coverage_cells.json binds the distributed mechanism-summary JSON by SHA-256.
quick_check.py recalculates the displayed coverage and Wilson limits from
the reference records. The figure comparison evaluates extracted PDF text
and every rendered pixel at 240 dpi on the reference host; equivalence
across other fonts, backends or operating systems is not established.
