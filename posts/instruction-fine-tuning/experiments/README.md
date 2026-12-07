# Pilot run of the article's training pipeline

A small, single-seed pilot of the pipeline described in `../index.qmd`, run on a laptop GPU
(RTX 4050 Laptop, 6 GB). It is **not** the proposed full run (20,000 conversations, three seeds,
a 24 GB GPU, conversations up to 2,048 tokens). It checks that the article's code trains a real
Qwen2.5-1.5B adapter end to end, and records what one short run measures.

Run on 2026-12-07. One seed, one short run: none of the numbers below is a benchmark result.

## Results

**The article's code trains a real adapter, and the bookkeeping matches the text.**
Trainable parameters: 18,464,768 of 1,562,179,072, as printed in the article. Before the first step, all 196 `lora_B`
matrices have a gradient, no `lora_A` matrix does, and no frozen parameter does; after training, all 392 adapter
matrices have one. Every copied function (`build_labels`, `collate`, `summed_loss`, `keep`, `optimizer_step`,
`microbatches`, `score`) is checked against the article text at run time.

**Loss.** Validation loss per supervised token, 200 conversations: 1.100 before training, then 1.032, 1.010, 1.002,
0.999 and 0.997 after steps 20, 40, 60, 80 and 100. The training loss of individual steps ranges from 0.63 to 1.43,
because each step sees 32 different conversations from 18 sources (`../figures/fig-pilot-loss.png`,
`results/train_log_Qwen2.5-1.5B_seed0.jsonl`).

**Memory** (`results/memory_probe_Qwen2.5-1.5B.json`, `../figures/fig-pilot-memory.png`). One training step on one
conversation, with AdamW state allocated:

| Conversation length (tokens) | 256 | 512 | 1,024 | 1,536 | 2,048 |
|:--|--:|--:|--:|--:|--:|
| Peak allocated (GiB) | 3.55 | 4.02 | 4.92 | 5.84 | 6.75 |
| Peak reserved (GiB) | 3.97 | 4.50 | 5.67 | 6.83 | 7.95 |
| Seconds per step | 1.00 | 0.97 | 1.28 | 2.06 | 3.35 |

The card has 6.0 GiB. Weights and adapters take 2.95 GiB before the first step, close to the article's 3.09 GB
(= 2.88 GiB) of frozen BF16 weights plus the adapters. Conversations of 1,024 tokens fit within the card's dedicated memory; at 1,536 and 2,048 tokens the reserved pool
exceeds it, and at 2,048 so does the allocated memory. During the full run, the peak *allocated* memory was
4.99 GiB (5.36 GB), but the peak *reserved* by PyTorch's caching allocator reached 12.35 GiB (13.26 GB): over 100
steps of varying lengths the cached pool outgrew the card, so part of it lived in shared system memory. Throughput
stayed between 218 and 278 tokens per second in every block of 20 steps, so the run shows no clear slowdown from it.
`max_memory_allocated` alone would have hidden this.

**Throughput.** 1,239,059 tokens (801,506 supervised) in 5,192 seconds of step time: 239 tokens per second, 154
supervised tokens per second. This laptop is limited by per-kernel launch overhead under Windows, not by arithmetic:
a step costs about one second for any conversation up to about 700 tokens, and the median conversation has 339.
A BF16 matmul reaches 19 TFLOP/s on the same GPU. These figures say nothing about a 24 GB desktop GPU.

**The tuned model does not stop.** On the Mina/Elias paired test (`results/paired_Qwen2.5-1.5B.json`, 2 contexts ×
2 wordings × 2 variants), all 8 tuned generations run to the 1,024-token limit. The answer comes first, then the model
continues ("I hope it's correct. If you have any other questions…" on repeat, or a stray `.mPid` and an unrelated
refusal). Scored with the article's `score`, unrepaired:

| Condition | Correct | JSON only | Both | Pairs passed (of 4) | Hit the token limit |
|:--|--:|--:|--:|--:|--:|
| Base, chat template | 0 / 8 | 0 / 8 | 0 / 8 | 0 | 8 / 8 |
| Base, plain text | 5 / 8 | 4 / 8 | 2 / 8 | 0 | 0 / 8 |
| Tuned, chat template | 4 / 8 | 0 / 8 | 0 / 8 | 0 | 8 / 8 |

The tuned model writes `["Elias", "Mina"]` (in a code block, after a sentence) in every case, whatever the dates and
the requested order: its 4 "correct" answers are the 4 prompts whose gold order happens to be Elias first. The base
model with a plain-text prompt does the same in the paraphrased wording. `names_in_order` also counts as correct a
JSON object that lists the names with their dates in the gold order (3 of the 5 correct base plain-text answers); the scorer
checks order of appearance, not structure.

**Why it does not stop** (`diagnose_end_marker.py`, `results/end_marker_diagnosis.txt`, FP32 on CPU, the 33 end
markers of 30 validation conversations). In this base checkpoint `<|im_start|>` and `<|im_end|>` look untrained:
their embeddings have norm 0.414 against a median of 1.03 for ordinary tokens, and they point the same way
(cosine above 0.9999, norm 0.4142) as 2,234 rows of the embedding matrix: all 271 unused rows past the tokenizer,
21 of the 22 special tokens (all but `<|endoftext|>`) and 1,942 ordinary byte-level entries such as `À`. Qwen2.5-1.5B
ties its output head to the input embeddings, and the article's LoRA setup freezes both, so those 2,234 rows always
receive the same logit: whatever the adapters do, `<|im_end|>` can get at most 1/2,234 ≈ 4.5 × 10⁻⁴ of the probability.
Training moved it to that ceiling and no further:

| Where the label is `<|im_end|>` | Base | Tuned |
|:--|--:|--:|
| Median probability of `<|im_end|>` | 3.1 × 10⁻⁷ | 1.7 × 10⁻⁴ |
| Largest probability | 1.1 × 10⁻⁵ | 2.8 × 10⁻⁴ |
| Median rank among 151,936 tokens | 28,814 | 1,642 |
| Most frequent greedy token instead | `<|endoftext|>` (13 of 33) | ` I` (10 of 33) |

Loss on the other answer tokens of the same conversations fell from 1.344 to 1.272: the adapters learned the answers,
but in this configuration they cannot learn to end them. A candidate fix, not tested here: let the two delimiter rows
train, for example with PEFT's `trainable_token_indices=[151644, 151645]` in `LoraConfig` (available in PEFT 0.22),
and check how it handles the tied output head.

**The base model under the chat template is not a meaningful baseline** (`check_base_prompt.py`,
`results/base_prompt_check.txt`). After `<|im_start|>assistant\n`, the base model's next-token distribution is nearly
flat even in FP32 (top five: `M` 3.1%, `鸸` 2.8%, `E` 2.2%, `The` 1.2%, `I` 1.1%), so greedy decoding picks whichever
wins after BF16 rounding: here, `鸸鹋` repeated. With the plain-text prompt it is confident (` {\n` 19.5%,
` [\n` 19.2%). This is the handicap the article's Section 6 warns about.

**Data findings.** 15 of the roughly 9,200 sampled rows that passed the length filter break the prefix assertion in `build_labels`: an answer that starts
with a newline merges with the newline that ends the assistant header into one token (`\n\n`), so the generation
prompt is not a token prefix of the training sequence. The assertion caught it, as intended; those conversations were
dropped. 2,803 rows were longer than 1,024 tokens, 3 named another model's identity, 25 first prompts appeared more
than once, and no training conversation contains an IFEval prompt (`results/data_selection.json`).

**IFEval was not run to completion.** A tuned model that never stops generates 1,024 tokens for every prompt, about
2.3 hours per condition on this GPU, and its strict accuracy would mostly measure the missing end marker. It is
worth running after the stopping problem is fixed; `run_ifeval.py` is ready for it.

## What differs from the article's proposed setup

| | Proposed in the article | This pilot |
|:--|:--|:--|
| Model | `Qwen/Qwen2.5-1.5B` @ `8faed76` | same |
| LoRA, optimizer, schedule | r=16, α=32, 7 projections; AdamW 1e-4, clip 1.0, linear decay, 3% warmup, effective batch 32 | same |
| Precision and memory | BF16, gradient checkpointing, microbatch 1 | same |
| Training data | 20,000 conversations, ≤ 2,048 tokens | 3,200 conversations, ≤ 1,024 tokens (100 optimizer steps) |
| Validation data | 1,000 conversations | 200 conversations |
| Seeds | three | one (seed 0) |
| GPU | 24 GB | RTX 4050 Laptop, 6 GB (6,141 MiB), Windows 11 |
| Data cleaning | English only, identity conflicts, deduplication | no language identification (the Aya multilingual source is 404 of the 3,200); identity conflicts by a string match; exact duplicate first prompts kept on one side of the split; no near-duplicate detection |

The 1,024-token limit comes from the memory probe: 2,048-token conversations do not fit in 6 GB.

## Files

| File | What it does |
|:--|:--|
| `pilot_common.py` | The article's `build_labels`, `collate`, `summed_loss`, `names_in_order` and `score`, copied verbatim; the PEFT setup and the generation block wrapped in functions. `check_against_article()` fails if a copy differs from `index.qmd`. |
| `prepare_data.py` | Samples 12,000 rows of the Tülu 3 SFT mixture uniformly (seed 0), applies the article's `keep` verbatim with `max_tokens=1024`, and splits 3,200 training / 200 validation conversations. |
| `memory_probe.py` | Peak GPU memory of one training step (forward, backward, AdamW) against conversation length. |
| `train_pilot.py` | The article's optimizer, schedule, `optimizer_step`, `microbatches` and outer loop (verbatim), with timing, token counts, peak memory and validation loss recorded around each step. |
| `evaluate_paired.py` | Base and tuned generations on the Mina/Elias paired test, scored with the article's `score`. |
| `diagnose_end_marker.py` | Probability and rank of `<\|im_end\|>` where it is the target, base versus tuned, and the embedding rows that share its direction. |
| `check_base_prompt.py` | The base model's next-token distribution after the chat template and after a plain-text prompt, in FP32. |
| `run_ifeval.py` | IFEval generations for base and tuned (left-padded batches of 24), scored with the official evaluator. Written and tested on dummy responses; not run to completion (see Results). |
| `make_figures.py` | `../figures/fig-pilot-loss.png` and `../figures/fig-pilot-memory.png` from `results/`. |
| `results/` | Every raw output: logs, per-step training log, summaries, all generations, IFEval responses and the evaluator's per-prompt results. |

Not committed (`.gitignore`): `cache/` (the selected conversations, the sampled rows and the IFEval prompts) and `checkpoints/` (the trained adapter, 74 MB).

## Reproduce

Python 3.12 (the article's loop uses `itertools.batched`), from this folder:

```powershell
uv venv --python 3.12 .venv-pilot
uv pip install --python .venv-pilot "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu130
uv pip install --python .venv-pilot -r requirements.txt
```

The official IFEval evaluator is not vendored. Download it at the commit used here, outside the blog repository:

```powershell
$sha = "e6890f85757dd84e27ca6df2dd30651dafad28e0"
$dst = "..\..\..\..\ifeval-official\instruction_following_eval"
New-Item -ItemType Directory -Force "$dst\data" | Out-Null
foreach ($f in "evaluation_lib.py","evaluation_main.py","instructions.py","instructions_registry.py","instructions_util.py","data/input_data.jsonl") {
  Invoke-WebRequest "https://raw.githubusercontent.com/google-research/google-research/$sha/instruction_following_eval/$f" -OutFile "$dst\$f"
}
New-Item -ItemType File "$dst\__init__.py" | Out-Null
New-Item -ItemType Directory -Force cache | Out-Null
Copy-Item "$dst\data\input_data.jsonl" cache\ifeval_input_data.jsonl
```

The evaluator needs NLTK's `punkt` sentence tokenizer (`python -c "import nltk; nltk.download('punkt')"`).
Then, in order. On the RTX 4050 Laptop, data selection took about 20 minutes (network-bound), training 87 minutes of step time plus validation, and the paired test about 25 minutes (every chat-template generation runs to 1,024 tokens).

```powershell
.venv-pilot\Scripts\python prepare_data.py --max-tokens 1024 --train 3200 --val 200   # streams the 1.4 GB mixture once
.venv-pilot\Scripts\python memory_probe.py --model Qwen/Qwen2.5-1.5B
.venv-pilot\Scripts\python train_pilot.py --model Qwen/Qwen2.5-1.5B --seed 0
.venv-pilot\Scripts\python evaluate_paired.py --model Qwen/Qwen2.5-1.5B --adapter checkpoints/Qwen2.5-1.5B_seed0
.venv-pilot\Scripts\python diagnose_end_marker.py > results\end_marker_diagnosis.txt     # CPU, FP32
.venv-pilot\Scripts\python check_base_prompt.py > resultsase_prompt_check.txt           # CPU, FP32
.venv-pilot\Scripts\python run_ifeval.py --model Qwen/Qwen2.5-1.5B --adapter checkpoints/Qwen2.5-1.5B_seed0 --evaluator ..\..\..\..\ifeval-official
.venv-pilot\Scripts\python make_figures.py
```
