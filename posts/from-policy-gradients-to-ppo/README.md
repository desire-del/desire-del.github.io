# From Policy Gradients to PPO — reproduction guide

The article source is `index.qmd`. All browser demos are local ES modules without dependencies or backend requests. Serve the rendered site over HTTP (ES modules are not intended for `file://` previews).

## Render

From the blog root, using Quarto 1.10.19:

```powershell
quarto render posts/from-policy-gradients-to-ppo/index.qmd -M draft-mode:visible
```

Keep `_freeze/` intact. For a full preview use `quarto render --render all -M draft-mode:visible`. Do not publish that preview as a normal production build. This article disables Python execution during Quarto rendering; experiments are explicitly run offline.

## Run

The running example uses the dependency-free Node implementation in `implementations/branching.mjs`. Its finite episodes use gamma=1, independent sigmoid logits, safe reward 1, and exits 6 or -2 after entering the second state. The browser and the experiment runner share this exact implementation:

```text
node tests/test_demos.mjs
node experiments/run_branching.mjs
```

The runner writes `experiments/results/branching/reference.json` and `figures/experimental/branching-study.svg`. It records analytical moments, the exact occupancy counterexample, the delayed-path GAE calculation, five fresh-batch training branches, and clipped/unclipped optimization of a frozen batch. The latter deliberately uses seed 3 and an imperfect critic to expose a failure mechanism. It is not a representative algorithm benchmark. Fresh learning curves use seed 7; plotted returns are exact values of the recorded policies.

Node tests cover the mathematical helpers, reference MDP, every demonstration control, and DOM initialization using a fixture. A real-browser visual check remains a separate validation step.

From this article directory using Python 3.14 and a virtual environment:

```text
python -m pip install -r requirements.txt
python -m pytest tests -q
node tests/test_demos.mjs
python experiments/run_exact.py
python experiments/run_comparison.py --steps 6000 --seeds 0 1 2
python experiments/generate_figures.py
python diagrams/generate.py
```

The checked-in direct dependency pins and `experiments/results/environment.txt` record the environment actually used. Node tests use only built-in modules. No Gymnasium rendering extra is required.

`implementations/train.py --help` documents the flags. Select `--algorithm reinforce`, `baseline`, `td`, `gae`, or `ppo`. The first two use Monte Carlo reward-to-go and complete episodes. `td` uses one-step residuals; `gae` uses one full-batch policy gradient step; `ppo` uses mini-batches and multiple clipped epochs. Every branch shares the same actor architecture. The plain REINFORCE branch allocates but does not train or use the critic in its actor signal.

Examples:

```text
python implementations/train.py --algorithm ppo --steps 100000 --seed 0
python implementations/train.py --algorithm ppo --steps 100000 --seed 0 --no-normalize-adv --value-clip 0.2
```

The second command changes implementation heuristics; it is not an executed result in this draft. Use `--output experiments/results/long-run` to preserve the checked-in pilot results when rerunning. Default runs with the same algorithm and seed overwrite those result files.

## Files and contracts

- `implementations/gae.py`: NumPy return estimators with explicit termination/truncation masks.
- `implementations/train.py`: complete CPU CartPole trainer, evaluator, update, and logging.
- `experiments/run_exact.py`: A/C/D/E; all seeds and settings saved in `exact_config.json`.
- `experiments/run_comparison.py`: B/F; every run contains its full config and actual interaction count.
- `experiments/generate_figures.py`: reads recorded data only; generates SVG and the included pilot table.
- `diagrams/generated/`: five ImageGen PNG originals; compressed WebP versions are displayed from `figures/conceptual/`.
- `diagrams/imagegen-prompts.json`: complete prompts and provenance for the generated illustrations.
- `diagrams/generate.py`: retained legacy SVG generator; its figures are no longer displayed in the article.
- `implementations/branching.mjs`: shared exact MDP, trajectories, return/advantage estimators, value learning, frozen-batch objectives and fresh-batch training.
- `demos/math.mjs`: small mathematical helpers; `explorers.mjs`: eleven focused demonstrations of the running MDP and the clipping rule.
- `tests/`: analytic, numerical, autograd, browser-math, and training smoke checks.

Raw exact sample arrays are in `exact_raw.npz`; CartPole JSON includes all evaluation episode returns, training episode returns, update diagnostics and wall time. Locally generated `.pt` checkpoints are ignored. No checkpoint is necessary to render or reproduce the figures.

## Experimental boundaries

The executed comparison has three seeds and only 6,000 nominal training interactions per method. It is a plumbing and early-learning pilot, not a tuned benchmark. MC finishes its last episode and may exceed the nominal budget. Evaluation uses five stochastic episodes at checkpoint-specific training counts, with the same held-out reset seed set for a run; RNG state is restored afterward. Plot bands are seed ranges, not confidence intervals.

Update frequency, total optimizer work, normalization, and time-limit objectives differ as documented in the article. Theoretical discounted policy-gradient derivations retain external gamma-to-the-time weighting; the practical trainer uses uniform transition weighting. These choices limit causal attribution across methods.

No long-budget tuning study, continuous-action implementation, vectorized collector, GPU speed study, or RLHF training is claimed. See `IMPLEMENTATION_NOTES.md` for validation evidence and next-iteration work.
