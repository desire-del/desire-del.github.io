# Style guide — soussou.

This guide is for anyone, human or AI agent, who writes, reviews or illustrates content for this blog. It was derived on 2026-12-01 from the published pages: *From Policy Gradients to PPO*, *Instruction Fine-Tuning, Step by Step with Qwen*, *Beyond Round-to-Nearest: Understanding AdaRound Quantization from Scratch* and the *Building a Language Model from Scratch* project page. When this guide and an existing article disagree, follow this guide; when it is silent, follow the most recent article.

## 1. The blog and its reader

- **Blog:** "soussou." — *Notes on ideas, research, and engineering.* Author: SOUSSOU Koffi Désiré, Data Science engineering student (Télécom Paris). Built with Quarto 1.10.19, published to GitHub Pages.
- **Language:** English, with American spelling (optimize, normalize, behavior, color).
- **Reader:** a technically literate learner — a student or practitioner comfortable with calculus, probability and PyTorch, who wants to understand *why* a method works, not only how to call it. When prerequisites matter, state them in the opening ("for readers familiar with causal Transformers and gradient descent").
- **Two kinds of pages:**
  - **Articles** (`posts/<slug>/`): an explanatory deep dive into one method or idea. Voice: **"we"**, the author and the reader working through it together. No "I".
  - **Project write-ups** (`projects/<slug>/`): first person, **"I"**: what I built, the choices I made, what the measurements say. They can grow over time, with a status list near the top.

## 2. What makes an article from this blog

1. **One running example, followed from start to finish.** Pick a problem small enough to compute exactly and rich enough to expose every difficulty: a two-weight neuron, a three-cell corridor, a single "Mina and Elias" request. Each section returns to it.
2. **Each idea is motivated by the failure of the previous one.** Show what each method fixes, what it breaks, and why the next one exists.
3. **Concrete numbers over adjectives.** "49,152 trainable parameters instead of 2,359,296, a 48-fold reduction" beats "far fewer parameters". Worked tables with exact values beat descriptions.
4. **Derive, implement, then test.** Math with every symbol defined, then short code, then evidence: an experiment, an ablation, or the original paper's results.
5. **Explicit honesty about evidence.** Say what was run and what was not: "the training setup below is proposed and has **not been run**", "all example responses are illustrative", "a plumbing and early-learning pilot, not a tuned benchmark", "plot bands are seed ranges, not confidence intervals". Never present a planned or illustrative result as measured. Scope every claim to what the evidence supports.
6. **Separate the concepts readers confuse.** State the distinction in one bold sentence: "**The loss mask is not the attention mask.**" Name pairs precisely: "*instruction fine-tuning* names the goal; *supervised fine-tuning* names the procedure".

## 3. Structure of an article

**Opening** (no heading):

- A one- or two-sentence hook that states a tension: "A policy gradient is easy to write down. Knowing when to trust it is much harder." / "A language model never sees text."
- The problem and why it matters, then the running example.
- A roadmap: a reading guide (`::: {.roadmap role="navigation" aria-label="Article reading guide"}`: a bold label such as "**The path to PPO**", then a numbered list of links to the parts), a table "Part of the article | What the running example shows", or an arrow sequence "**choose demonstrations → serialize messages → supervise answer tokens → …**".
- For a series, an italic marker first: "*Post-training, part 1.*", followed by the scope and status of the article (what is illustrative, what was run).

**Body:**

- Numbered H2 sections (`## 1. …`) for step-by-step articles; or H2 sections with ids (`{#sec-…}`) and a navigation roadmap for long multi-part articles.
- H2 headings are imperative verbs or questions: "Derive the policy gradient", "Turn messages into Qwen tokens", "Is rounding to the nearest value always optimal?". The table of contents shows two lines per entry, about 60 characters; add `{toc-label="…"}` to a longer heading.
- H3 for subsections; H4 only in long articles.
- A long part can end with a takeaway box: `::: {.takeaway role="note" aria-label="Takeaway"}` holding `[Takeaway]{.takeaway-label}`, then one bold sentence, then a short paragraph. The reading guide and the takeaway are styled by `styles.css` for every article; an article stylesheet only styles what exists in that article alone (demos, charts, HTML figures), never fonts, headings or tags.
- Symbol-heavy articles get a notation table in a collapsible `<details>` block near the top: "Every symbol is defined where it first appears. The table is a reference to come back to."

**Ending:**

- A conclusion that retraces the path in one paragraph — not a repetition of the introduction.
- For a method: **Strengths** and **Limitations** paragraphs, then optionally a cheat-sheet table of the key formulas or a summary table.
- For a series, a pointer to the next part. An author card, then links to the newer and older articles, the archive and the RSS feed are added to the end of every article automatically (`assets/read-next.html`; project pages get the author card only). A thin accent line at the top of the window shows how far the reader is through an article or project page (`assets/reading-aids.html`).
- Then `## References {.unnumbered}` with `::: {#refs}`, `## Image credits {.unnumbered}` when external images are used, and the changelog (§11).

**Length:** 2,000 to 10,000 words of prose, not counting code and equations. Long is fine when every section earns its place.

## 4. Writing style

- Short to medium declarative sentences, mostly in the present tense. One idea per paragraph, usually 2 to 5 sentences.
- Define every term at first use and **bold** it there. Use *italics* for emphasis and for a named concept mentioned in passing.
- Open a paragraph with a bold sentence when it states a rule or a warning: "**Stopping needs explicit configuration.**"
- Use tables for comparisons, configurations and checklists ("Check | Why it matters").
- Name sources in the sentence: "Sutton and Barto's short corridor [@sutton2018, Example 13.1]".
- No hype, filler or throat-clearing ("In this article we will dive deep into…"), no exclamation marks, no emojis. Prefer an exact statement to a hedge, and a hedge to an overclaim.
- Callouts are rare: use `::: {.callout-note title="…"}` only for a side remark that would break the flow.

## 5. Math

- Inline `$…$`, display `$$…$$`. Label the equations referred to later, `$$ … $$ {#eq-name}`, and cite them with `@eq-name`.
- Define every symbol right after the equation that introduces it, and keep the notation identical throughout the article.
- Prefer `\operatorname{…}`, `\mathbb E`, `\lVert\cdot\rVert`, `\mid` for conditionals.
- Show a small numerical instance next to an abstract formula whenever possible.
- **Coloured symbols**, for the two or three symbols a key passage turns on: give each one a colour class, `sym-1` to `sym-5`, and use it everywhere the symbol appears in that passage, in TeX with `\class{sym-1}{ho_t}` and on the word that defines it with `[ratio]{.sym-1}`. Hovering one lights up all of them (`assets/signature.html`). Keep one class per symbol within an article. The PPO article's clipped objective is the reference.
- **Footnotes** are margin notes: `[^1]` appears beside the line that calls it (`reference-location: margin` in `_quarto.yml`). Keep them short; a remark longer than three lines belongs in the text or a callout.

## 6. Code

- Short, focused blocks (5 to 30 lines) that illustrate one idea, in Python (PyTorch, NumPy) unless the topic needs another language. Always add a language tag; use `text` for terminal output and serialized formats.
- Code is displayed, not executed at render time (`execute: enabled: false`). Say plainly what a block is: "a reference loss calculation", "static article code, not a complete training pipeline".
- Pin what reproducibility depends on: library versions, model revisions (commit hashes), dataset versions.
- Every snippet must run as shown, with the stated imports and versions. Check this before publishing.
- Larger implementations live in the post folder (`implementations/`, `experiments/`, `tests/`) or in a linked GitHub repository, with a README explaining how to reproduce them.

## 7. Figures, tables and interactive demos

- **Diagrams:** hand-drawn Excalidraw SVG in `figures/`, editable sources in `figures/src/*.excalidraw`, wrapped in `::: {#fig-name .excalidraw}` so dark mode applies; or inline SVG made for the article.
- **Data figures:** matplotlib PNG or SVG generated by a script or notebook from recorded results, never drawn by hand. Draw them on a white background and add the `.plot` class (`![Caption](figures/x.png){#fig-x .plot fig-alt="…"}`) so dark mode inverts them like the Excalidraw diagrams.
- **External images:** only under a compatible license, credited in the caption and in "Image credits", and recorded in the post's attribution file.
- **Interactive demos:** dependency-free ES modules in `demos/`, covered by Node tests.
- Every figure has an id (`#fig-…`), a caption that states the takeaway in full sentences, and a detailed `fig-alt` describing what is shown (axes, values, labels). Refer to it in the text with `@fig-…`.
- **Figure frame:** every figure (`![Caption](…){#fig-…}`, or a `::: {#fig-…}` block) is shown on a white card with a thin border, the caption under it, opening with a small accent label such as "FIGURE 2" in place of "Figure 2:". `styles.css` and `assets/reading-aids.html` do this for every article and project page; the article adds nothing. Figures an article builds in HTML (the PPO charts) keep the article's own style.
- **Palette:** reduced. Warm paper background `#f7f5f0`, deep ink `#24221f`, one blue accent `#2a56a0`. Every figure must read well in both light and dark mode.
- **Link-preview cards:** every published article and project page has a 1200×630 title card, `social-card.png` in its folder, made from its title, categories and fingerprint by `node tools/social-cards.mjs <slug>`. Run it again when the title or categories change. The front matter points to it (§9); other pages use the site card `assets/social-card.png`.
- **Key figure:** the featured article is laid out on the home page like the first page of a paper (running head with its series, title, author, abstract from `description`, keywords from `categories`) and shows one of its own figures under the abstract (`key-figure:` in the front matter, §9): the figure that states the article's idea best, drawn on white like every figure. Pick one that still reads at 700 pixels wide.
- **Fingerprint:** every article and project has a small causal attention matrix drawn from its folder name and its series (`article-preview.ejs`, copied in `tools/social-cards.mjs`). It appears in the listings, in the byline row, on the "Keep reading" cards, on the Topics map and on the link-preview card. Nothing to do per article; renaming the folder changes it.
- **Reading trace and transitions:** the fingerprint fills cell by cell as a page is read (byline row and beside the table of contents), and the listings mark a page "42% read" or "Read". The progress is kept in the reader's browser only (`localStorage`), never sent anywhere (`assets/reading-aids.html`, `assets/signature.html`). Opening an article from a listing moves its fingerprint and title to their place on the article (`assets/page-transitions.html`, cross-document view transitions); browsers without them and readers who ask for reduced motion get ordinary page loads. Nothing to do per article.
- **Cover images:** not used. Apart from the featured article's key figure and the fingerprints, listings show no image. An AI-generated image, if any, is a conceptual illustration only — never a data figure or an exact diagram. It is credited as AI-generated, and its prompt and model are recorded in the post folder.

## 8. Citations and sources

- One `references.bib` per post; cite with `[@key]`; set `link-citations: true`.
- Cite the original paper for every method, and point to the exact place: "Table 4", "Section 5.1", "Example 13.1".
- Link official documentation, model cards and datasets at an exact revision.
- When reporting a paper's results, say they are the paper's and give the table number.
- For course material, say what belongs to the course staff and what is your own work.

## 9. Front matter

```yaml
---
title: "…"            # Title Case, a promise: "From X to Y", "X, Step by Step with Y", "Beyond X: Understanding Y from Scratch"
subtitle: "…"         # optional: one sentence giving the article's arc; when set, the article header hides the description
description: "…"      # 130-200 characters: what the reader will learn ("Derive …, …, and …"); used in listings, search and link previews
author: "Désiré Soussou"   # the same name as the home page, the footer and the author card
date: YYYY-MM-DD
draft: true           # set to false only after review (see §12)
categories: [ …, … ]  # 2-3, sentence case, reuse existing ones
image: social-card.png   # link-preview card, made by tools/social-cards.mjs (§7)
image-alt: "soussou. title card: …"
includes: [code, experiments]   # badges in the listings, only what the article really has: demos, code (blocks a reader can run), experiments (results that were run)
key-figure: figures/x.png       # optional: the figure shown when the article is featured (§7)
series: Post-training           # optional: a reading path on the home page (see below)
series-part: 2
toc: true
toc-depth: 2          # 3 for long multi-part articles
bibliography: references.bib
link-citations: true
format:
  html:
    code-copy: true
    code-overflow: scroll
    lightbox: true
execute:
  enabled: false
---
```

- **Existing categories:** LLMs, Post-training, Instruction tuning, Reinforcement learning, Optimization, Quantization, Model compression, PyTorch, Language models, Tokenization, From scratch. Add a new one only when none fits.
- **Slug:** lowercase, hyphenated, naming the topic: `from-policy-gradients-to-ppo`, `adaround-quantization`.
- **Featured:** `featured: true` on exactly one published article; it fills the home page's Featured slot (currently the AdaRound article). Give that article a `key-figure:`.
- **Series:** the home page groups articles and project parts into reading paths: Post-training, Model compression, A language model from scratch. They are defined under `template-params` of the `series` listing in `index.qmd`, each with a one-line intro and an optional `next:` that names the coming part. An article joins one with `series:` and `series-part:`; a project page can add a short `series-title:` ("Part 1 · The tokenizer"). Start the article with the series marker of §3 ("*Post-training, part 1.*") and update `next:` when you publish the part it announced.
- **Navigation:** the menu is Writing, Projects, About. The Topics page stays reachable from the tags, the Writing page and the home page's Series heading. The tags under an article's title open the Topics page filtered to that tag (`assets/reading-aids.html`): left to Quarto, they would often open the home page filtered, where the featured article and the Series disappear. A project page's tags are plain text, since Topics lists articles only.
- **Missing pages:** `404.qmd` becomes `404.html`, which GitHub Pages shows for any address that does not exist. It points to Writing, Series, Projects and About; keep it in step with the menu.
- **Project pages** also set `status:` (for example "In progress · Part 1 of 4 done") and `code:` (the repository URL), shown in the Projects listing. Keep `status` in step with the status list on the page.
- Add `date-modified` when revising a published article.

## 10. Post folder

```
posts/<slug>/
  index.qmd                 the article
  references.bib
  figures/ or assets/       images; figures/src/ for editable sources
  README.md                 how to render and reproduce; what was and was not run
  figure-attributions.md    provenance and license of every non-original asset
  implementations/ experiments/ tests/ demos/   when the article has code or experiments
```

Keep the README up to date with the article: it describes what is actually in the folder.

## 11. Changelog

Every article ends with a changelog:

```
::: {.changelog}
Changelog

- [YYYY-MM-DD]{.date} First version.
:::
```

Add an entry for every visible change after publication, describing what changed for the reader. Project pages use a collapsible `<details><summary>Changelog</summary>` block near the top instead.

## 12. Before publishing

- [ ] Every result is backed by an executed experiment or a cited paper, or is explicitly marked as illustrative or proposed.
- [ ] Facts (versions, APIs, dates, numbers) are checked against current sources.
- [ ] Every code sample runs as shown.
- [ ] Every figure has an id, a caption, a `fig-alt`, and a credit if it is external.
- [ ] Equation and figure references resolve; the bibliography renders.
- [ ] The changelog has an entry; `date-modified` is updated for a revision.
- [ ] `draft: false` is set only after review.
- [ ] Render with `quarto render`, check `_site/` locally, then `quarto publish gh-pages --no-render --no-browser`. Never publish a preview rendered with `draft-mode: visible`.
