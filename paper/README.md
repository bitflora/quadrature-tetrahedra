# Paper

`main.tex` is the manuscript. Build with any TeX distribution that has pgfplots:

```
latexmk -pdf main.tex
```

`tectonic main.tex` also works (last checked build: no errors, no undefined references).

All `tab_*.tex` files and the free-space curves of the cost figure (`fig_cost_free.tex`) are generated from the result files by `python make_tables.py`; do not edit them. The numbers in the text come from `../FINDINGS.md` (F1–F38) and the files it cites.

Names in the paper: ML5n102-D and ML5n106-D are ML5n102-D0 and ML5n106-D0 in the repository. Orbit names E2, E, F3, F, C are Em, Ep, F1, F3, I1 in `../src/freespace_*.py`.
