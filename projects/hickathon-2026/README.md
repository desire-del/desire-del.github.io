# Hi!ckathon 2026 project page

`index.qmd` reports the team's Hi!ckathon 2026 entry and explains method v7 in detail.
The code and reports it describes are in https://github.com/desire-del/hparis.

## What is in this folder

- `index.qmd`: the page.
- `references.bib`: the papers cited.
- `figures/fig-v7-architecture.svg`, `figures/fig-v7-bridge.svg`: original diagrams exported from Excalidraw 0.18
  (the architecture one in a flat, paper style: roughness 0, Liberation Sans).
  Their editable sources are in `figures/src/*.excalidraw`: open one at excalidraw.com, edit, then export as SVG
  without background and with the font embedded. Dark mode applies through the `.excalidraw` figure class in `styles.css`.
- `figures/fig-weight-selection.png`: drawn by `experiments/make_figures.py` from the recorded reports.
- `experiments/results/*.json`: `v7_polit_training.json`, `v7_polit_training_ga_ext.json` and
  `v7_polit_validation.json`, copied unchanged from `reports/` in the hparis repository. They hold aggregate
  metrics only: no speech text, no identifier, no name.

## What was and was not run for this page

Nothing was retrained for this page. Every number comes from the team's experiment notes (not published), from the hparis code, or from
the reports above. The competition data is not included and is not needed:
the organizers' rules (articles 7 bis and 13) forbid redistributing it. The example speeches on the page are made up.
The worked blend example uses the constants stored in `src/hparis/v7_blend.py`.

## Rebuild the figure

```bash
python experiments/make_figures.py   # needs matplotlib
```
