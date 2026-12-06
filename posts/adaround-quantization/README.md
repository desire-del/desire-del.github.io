# Beyond Round-to-Nearest: Understanding AdaRound Quantization from Scratch

- `index.qmd` is the article. Code is displayed, not executed (`execute: enabled: false`).
- `figures/*.png` are matplotlib figures exported from the companion notebook
  (`~/projects/adaround/adaround.ipynb` in WSL), which also produced every number in the text.
  Each carries the `.plot` class in `index.qmd`, so dark mode inverts it (see `styles.css`).
- `figures/*.svg` are hand-drawn diagrams exported from Excalidraw; their editable sources are in
  `figures/src/*.excalidraw` (open them at excalidraw.com, edit, then export as SVG without background).
  Dark mode applies Excalidraw's own dark filter through the `.excalidraw` figure class in `styles.css`.
- `social-card.png` is the link-preview card for LinkedIn and X, made from the title and categories by
  `node tools/social-cards.mjs adaround` (run from the blog root). Regenerate it instead of editing it.
- Not yet in the article: the companion notebook link (to add once it is on GitHub/Colab) and the
  ResNet-18 ImageNet experiment (Section 10 only shows how to use AIMET).
- Record every change in the changelog at the end of `index.qmd`.
