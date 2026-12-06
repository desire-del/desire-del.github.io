# Qwen instruction fine-tuning article

This directory is a self-contained Quarto post. It uses the blog's existing theme and post metadata; no site-wide configuration changes are required.

- `index.qmd`: English article, approximately 4,800 words including code and metadata.
- `references.bib`: seven scientific references, rendered by Quarto's citation processor.
- `assets/assistant-loss.svg`: original schematic of assistant-only supervision.
- `assets/lora-merging.png`: external LoRA illustration; see `ASSET_CREDITS.md` for attribution and its separate license.
- `social-card.png`: link-preview card for LinkedIn and X, made from the title and categories by `node tools/social-cards.mjs instruction-fine-tuning` (run from the blog root). Regenerate it instead of editing it.

The article remains `draft: true` because the training and evaluation experiments have not been executed. The examples are explicitly illustrative. No scores, training times, or trained checkpoints are claimed.

From the blog root, inspect it locally with:

```powershell
quarto preview posts/instruction-fine-tuning/index.qmd
```

Quarto previews show draft content. A normal production render respects the site's `draft-mode: gone`; this post will remain hidden. Do not publish a preview build. Remove the draft flag only after editorial review and completion or deliberate reframing of the experimental section.

The two Python blocks explain label construction and cross-entropy. They are static article code, not a supplied end-to-end training implementation. The tokenizer example was checked using Transformers 4.56.2 and the pinned model revision. The loss block was syntax-checked; no PyTorch model training or GPU evaluation was performed.

Validation used Quarto 1.10.19 and checked bibliography resolution, equation/figure cross-references, bundled image paths, SVG parsing, and Python syntax. No browser-based visual inspection was performed.
