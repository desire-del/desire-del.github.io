# Implementation report — first draft

## Scope and architecture

All authored changes are under `posts/from-policy-gradients-to-ppo/`. Existing `_quarto.yml`, global styles, templates, other posts, and `_freeze/` are preserved. Pre-existing untracked files were `PPO.md`, `live-verification.json`, and `posts/instruction-fine-tuning/`; they are not this task's changes. A repository-local ignored `.venv/` was created to execute experiments. No commit or deployment was made.

The source reference `PPO.md` (2,914 lines) was read in full before implementation. Its progression and major derivations are retained and expanded in English across sixteen parts. The article uses native Quarto citations, equation/figure cross-references, MathJax, scoped CSS, conceptual illustrations, and local ES modules. No frontend framework, external plot library, or backend is used for demos. The visual revision below replaces the initial conceptual SVGs with generated illustrations at the user's request.

Created groups: `index.qmd`; `references.bib`; `styles/article.css`; `demos/{load.html,math.mjs,explorers.mjs}`; `diagrams/generate.py`; five conceptual SVGs; five scientific SVGs; `implementations/{train.py,gae.py}`; experiment runners, plot generator, raw NPZ/JSON and pilot table; Python/Node tests; dependency pins and reproduction documentation; figure manifest and this report. Generated site outputs are ignored by the existing repository conventions.

## Mathematical audit and changes to the notes

The notes already correctly distinguished external gamma-to-time weighting, normalized occupancy, action-independent baselines, finite GAE residual weights, advantage bias versus gradient bias, and clipping versus constraints. Those are preserved, not presented as newly discovered source errors.

Substantive repairs and additions:

1. The supplied PyTorch snippets are collapsed/truncated and omit rollout collection. Replaced by complete executable code with both boundary masks, pre-reset bootstrap observations, independent evaluation RNG, and full logging.
2. Escaped Markdown math delimiters, escaped subscripts, copied UI text, favicon links, and placeholder figure text are replaced with native Quarto math, actual controls, and original figures.
3. Source illustrative PPO metrics (return 480, KL .012, etc.) are not experimental evidence and are not reused. Every experimental plot here comes from saved executed outputs.
4. Added an explicit second-order expected-improvement calculation with covariance, curvature, remainder assumptions, and an exact quadratic example.
5. Clarified that score-optimal baselines minimize a conditional contribution criterion, not automatically total trajectory covariance. Added an asymmetric policy and same-batch baseline bias derivation.
6. Added an exact multi-step MDP with explicit return, occupancy, surrogate, local-gradient agreement, and second-order mismatch. The source's schematic divergence curves are not reused as data.
7. Added explicit finite-horizon versus absorbing infinite-horizon conventions and included absorbing-state mass in normalized occupancy.
8. Added a derivation of the TV improvement bound and distinguished max-state bounds from practical average-KL constraints.
9. Specified that exact KL-estimator expectation needs common support; the sampled diagnostic is not a statewise constraint. Early stopping checks the updated policy and does not roll back an overshooting epoch.
10. Clarified that terminal horizons defined by the task differ from external truncations, and documented the MC/bootstrapped objective mismatch in the pilot.

## Executed experiments

- A: exact enumeration plus 20,000 batches of 32 trajectories, two-step shared-logit Bernoulli MDP. Empirical bias, variance, MSE, and SNR recorded alongside exact moments.
- C: 300 independent tabular learners, 120 episodes, deterministic/noisy five-state chains; MSE, squared ensemble bias, and across-learner variance retained.
- D: 20,000 futures, 21 lambda settings, exact and deliberately imperfect critics; conditional advantage bias/variance/MSE.
- E: 30 exact gradient-ascent updates on a frozen balanced bandit batch, with and without clipping; true return, surrogate, ratios, KL, clip fraction saved.
- B/F: all five algorithms, seeds 0/1/2, 6,000 nominal CartPole interactions per run. Actual counts and all evaluation returns saved. No collapse claim is inferred from a short noisy pilot.

Not executed: 100,000-step runs, additional seeds, hyperparameter searches, matched-update or matched-objective ablations, continuous control, vectorized collection, LLM post-training. Runnable longer-training flags are provided; no larger-run figures are claimed.

## Validation status

- Python: 33 mathematical/autograd/integration tests passed initially.
- Node: pure browser math checks passed (baseline moments, GAE, clipping finite differences, exact MDP, KL, overshoot, seeded RNG).
- All five algorithm branches executed in smoke tests and in three-seed pilot runs.
- Rendering, browser checks, and final asset/citation validation are recorded below after completion.

## Known limitations and next iteration

The article is an unpublished first draft. Pilot runs are small and untuned; three-seed ranges are not confidence intervals. MC and bootstrapped variants differ in batch organization and time-limit objective; PPO performs substantially more optimizer steps. Advantage normalization and uniform transition weighting mean this practical comparison is not a pure comparison of exact theoretical estimators.

Browser demos use compact synthetic models whose assumptions are stated next to the controls. Histograms are sampled relative-frequency polygons, not fitted densities. Animations are user-triggered discrete stepping; there is no autoplay. Initial SVGs are retained as legacy editable sources, not `.excalidraw` files. Scientific SVGs retain light plot backgrounds in dark mode for label contrast.

Next iteration: longer, separately tuned and matched-objective experiments; larger evaluation sets and more seeds; confidence intervals appropriate to the sampling hierarchy; an explicit multi-state noisy-advantage PPO update comparison; optional vectorized collection and continuous actions; a separate LLM post-training article.

## Visual revision — 26 November 2026

The user rejected the initial figures and explicitly requested full use of image generation. All five conceptual diagrams were reconstructed with built-in ImageGen, then visually inspected for labels, arrow destinations and numerical consistency. Full prompts are retained in `diagrams/imagegen-prompts.json`, PNG originals in `diagrams/generated/`, and displayed WebP versions in `figures/conceptual/`. Five images total about 700 KiB at original 1536×1024 resolution. The article references these assets and enables Quarto lightbox. Legacy SVG files are preserved but no longer used by the page.

Scientific figures were regenerated from the same saved measurements with larger text, vertically arranged comparison panels, consistent line styles, muted colors and light horizontal grid lines. SVG fonts are outlined for reliable rendering. No new training experiment was run and no measurements were changed.

Validation completed for this revision:

- Quarto rendered the article and refreshed the three listing pages successfully (exit code 0).
- All five generated illustrations and raster previews of all five revised scientific SVGs were visually inspected.
- Parsed the rendered HTML: all five conceptual images have alt text and lightbox links; published WebP files match source SHA-256 hashes; all five scientific assets exist; the lightbox library is included.
- No algorithm or demo logic changed; the earlier mathematical test results above were not rerun for this visual revision.

Verification boundary: native-browser interaction remains unverified because of the previously reported browser-access limitation. HTML checks and image inspection do not establish browser-console, keyboard, mobile, dark-mode, or playback behavior. These remain explicit follow-up checks.

## Interactive demo loading repair, 26 November 2026

The shared `demos/explorers.mjs` entry point contained the invalid JavaScript expression `-(x-3)**2`. A module parsing error prevented all fourteen panels from initializing, leaving their static descriptions visible. The corrected expression, `-((x-3)**2)`, preserves the intended negative quadratic objective. The HTTP preview served both modules successfully with `application/javascript`; missing files or MIME types were not the cause.

The existing Node checks imported only `math.mjs`, so they did not detect this entry-point error. `tests/test_demos.mjs` now also runs `test_demo_initialization.mjs`, which imports the actual entry point against a minimal DOM fixture built from the article's fourteen demo blocks. The new check failed on the original syntax error and passed after the repair. It verifies initial plots for every panel, the RTG probability slider and seeded reset, TD stepping, and playback cleanup when the document is hidden. This is initialization and event-handler coverage in Node, not a native-browser visual test. Visual inspection is handled by the user.
