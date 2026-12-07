# Qwen instruction fine-tuning article

This directory is a self-contained Quarto post, part 1 of the Post-training series. It uses the blog's existing theme and post metadata; no site-wide configuration changes are required.

- `index.qmd`: the article (English).
- `references.bib`: eleven scientific references, rendered by Quarto's citation processor.
- `figures/*.svg`: four original hand-drawn diagrams exported from Excalidraw (the five steps, the chat template, assistant-only labels, LoRA). Their editable sources are in `figures/src/*.excalidraw`: open one at excalidraw.com, edit, then export as SVG without background and with the font embedded. Dark mode applies Excalidraw's own dark filter through the `.excalidraw` figure class in `styles.css`.
- `figures/fig-pilot-loss.png`, `figures/fig-pilot-memory.png`: data figures of the pilot run, drawn by `experiments/make_figures.py` from `experiments/results/`. Regenerate them instead of editing them.
- `tests/plumbing_check.py`: runs the article's code on a tiny randomly initialized Qwen2 model with the real tokenizer (setup in its docstring).
- `experiments/`: the pilot run of the article's training pipeline on a 6 GB laptop GPU: code, logs, every generation, and a README on how to reproduce it.
- `social-card.png`: link-preview card for LinkedIn and X, made from the title and categories by `node tools/social-cards.mjs instruction-fine-tuning` (run from the blog root). Regenerate it instead of editing it.

All figures are original; the post uses no external images. (Until 2026-12-07 it reproduced a CC BY-NC-SA LoRA diagram from Hugging Face's PEFT documentation; it was replaced by `figures/fig-lora.svg`.)

## What was run and what was not

The article is published (`draft: false`) and says plainly that the full training run is proposed and **has not been run**. A small pilot was run on 2026-12-07 (Qwen2.5-1.5B, 3,200 conversations, 100 optimizer steps, one seed, RTX 4050 Laptop 6 GB); its measurements, including the finding that the tuned model never stops, are in Section 5 of the article and in `experiments/README.md`. No benchmark scores are claimed: IFEval was not run. Example responses outside the pilot are illustrative.

Checked on 2026-12-07, with Transformers 4.56.2, PEFT 0.22.0, PyTorch 2.15 (CPU) and, for the dataset filter only, datasets 4.0.0 (newer `datasets` releases pull a `huggingface-hub` 1.x or later, which Transformers 4.56.2 refuses to import):

- Tokenizer facts, with the pinned revision `8faed761d45a263340a0528343f099c05c9a4323`: the "two" example is 30 tokens with a 27-token prefix and a trailing newline; token IDs 17, 151643, 151644, 151645; the default system message the template inserts; prefix stability of the template over five messages.
- Parameter counts on the real model configuration (meta device, no weights downloaded): 1,543,714,304 base parameters and 18,464,768 LoRA parameters for rank 16 on the seven projections, in FP32.
- `tests/plumbing_check.py`: multi-turn labels, padding, token-normalized accumulation versus a full batch (difference 0.001 in BF16, versus 0.047 for averaging microbatch means), a 20-step training loop, generation stopping on `<|im_end|>`, the scorer, and merging.
- Every code block of the article, run by an independent check in a clean folder, with a meta-device or tiny random model in place of the 3 GB weights; printed outputs and the stated counts matched.
- Dataset facts from the Hugging Face API: revision `b14afda60f1bbebe55d5d2fa1e4df5042f97f8be`, 939,343 conversations, columns `id`, `messages`, `source`.

The memory table is an estimate of model states (16 bytes per trained parameter, after ZeRO, Section 3.1), not a measurement.

## Preview

From the blog root:

```powershell
quarto preview posts/instruction-fine-tuning/index.qmd
```

Stop any preview server before a full `quarto render`, then publish with `quarto publish gh-pages --no-render --no-browser`.
