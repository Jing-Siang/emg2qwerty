# CNN+RNN hybrid: report files

LaTeX for the CNN+RNN hybrid part of the group report (NeurIPS 2024 template).

## Files

| File | What it is |
|---|---|
| `methods_hybrid.tex` | Methods subsection: motivation, architecture figure (TikZ), ablations, training/evaluation protocol |
| `results_hybrid.tex` | Results subsection: main table, error-type table, ablation table, training-curve figure |
| `discussion_hybrid.tex` | Discussion subsection: insights and limitations |
| `hybrid_results.tex` | **Auto-generated** numbers (`\HybTestCER`, …) and the three tables. Don't edit by hand |
| `figures/val_cer_curves.pdf`, `figures/ablation80_curves.pdf` | **Auto-generated** figures |
| `hybrid_refs.bib` | References used in these sections |
| `test_main.tex` | Small standalone document used only to check that everything compiles; not needed in Overleaf |

## Adding them to the group's Overleaf project

1. Upload `methods_hybrid.tex`, `results_hybrid.tex`, `discussion_hybrid.tex`,
   `hybrid_results.tex`, `hybrid_refs.bib` and the `figures/` folder (keep the
   folder name).
2. In the main `.tex` preamble, after `\usepackage[final]{neurips_2024}`:
   ```latex
   \usepackage{booktabs}
   \usepackage{graphicx}
   \usepackage{tikz}
   \usetikzlibrary{positioning,arrows.meta}
   \input{hybrid_results}
   ```
3. In the body, inside the matching sections:
   ```latex
   \section{Methods}    ... \input{methods_hybrid}
   \section{Results}    ... \input{results_hybrid}
   \section{Discussion} ... \input{discussion_hybrid}
   ```
4. Bibliography: add `hybrid_refs` to the group's `\bibliography{...}` (e.g.
   `\bibliography{refs,hybrid_refs}`), or copy the entries into the group's `.bib`.
   Remove duplicates if a teammate already cites the same paper.
5. Replace the placeholder `[ref to teammates' sections]` in
   `discussion_hybrid.tex` with the right `\ref{...}`.

## Updating the numbers

Every number in the text and tables comes from `hybrid_results.tex`. After new
runs:

```bash
python scripts/summarize_hybrid_runs.py
cp results/hybrid_results.tex report/
cp results/val_cer_curves.pdf results/ablation80_curves.pdf report/figures/
```

Then re-upload those files. Note that a few derived percentages in the prose
(e.g. "72% of the improvement", "24% more parameters") are written out by hand.
Recheck them if the numbers change.

## Page budget

The hybrid part is about 2.5 pages: 3 tables and 2 figures. If the group report
goes over 7 pages, the error-type table can be merged into the main table, and
the 40-epoch half of the ablation table can be dropped.
