"""Select the pilot's training and validation conversations from the Tülu 3 SFT mixture.

1. Draw a uniform random sample of row indices from the 939,343 rows (seed 0), so that
   every source of the mixture can appear (the rows are grouped by source in the files).
2. Stream the mixture at the pinned revision and keep the sampled rows.
3. Apply the article's `keep` filter, verbatim, with a shorter length limit for a 6 GB GPU.
4. Drop conversations whose assistant turns name another model's identity (Tülu, OLMo,
   Ai2, Allen Institute): a crude string version of the article's identity rule.
5. Write the system message explicitly when a conversation has none (Section 2).
   Drop conversations on which `build_labels`' prefix assertion fails: an answer that starts
   with a newline merges with the newline of the assistant header into one token, so the
   generation prompt is not a token prefix of the training sequence (15 of the ~9,200 rows that passed the length filter).
6. Split by first user message, so that duplicate prompts never straddle train and
   validation, and drop training conversations whose user text contains an IFEval prompt.

Language identification and near-duplicate detection are not done, as in the article.
The selected conversations are written to cache/ (not committed); their IDs, sources and
statistics are written to results/data_selection.json.

    python prepare_data.py --max-tokens 1024 --train 3200 --val 200
"""
import argparse
import collections
import json
import random
import re

from datasets import load_dataset
from transformers import AutoTokenizer

from pilot_common import CACHE, DATASET, DATASET_REVISION, MODELS, RESULTS, SYSTEM, build_labels, check_against_article, write_json

parser = argparse.ArgumentParser()
parser.add_argument("--max-tokens", type=int, default=1024)
parser.add_argument("--train", type=int, default=3200)
parser.add_argument("--val", type=int, default=200)
parser.add_argument("--sample", type=int, default=12_000, help="rows drawn before filtering")
parser.add_argument("--ifeval", default=str(CACHE / "ifeval_input_data.jsonl"))
args = parser.parse_args()
check_against_article()

N_ROWS = 939_343
tokenizer = AutoTokenizer.from_pretrained(
    "Qwen/Qwen2.5-1.5B",
    revision="8faed761d45a263340a0528343f099c05c9a4323",
)
assert MODELS["Qwen/Qwen2.5-1.5B"] == "8faed761d45a263340a0528343f099c05c9a4323"
mixture = load_dataset(
    DATASET,
    split="train",
    revision=DATASET_REVISION,
    streaming=True,
)

# ---- verbatim from index.qmd, "Select a subset of a public mixture"
def keep(example, max_tokens=2048):
    messages = example["messages"]
    if {m["role"] for m in messages} - {"system", "user", "assistant"}:
        return False  # tool calls or other roles
    if messages[-1]["role"] != "assistant":
        return False  # nothing to supervise at the end
    ids = tokenizer.apply_chat_template(messages, tokenize=True)
    return len(ids) <= max_tokens  # keep whole conversations, never cut answers
# ----

check_against_article(keep)
IDENTITY = re.compile(r"T[üu]lu|OLMo|\bAi2\b|\bAI2\b|Allen Institute", re.IGNORECASE)

chosen = set(random.Random(0).sample(range(N_ROWS), args.sample))
SAMPLED = CACHE / f"sampled_rows_seed0_{args.sample}.jsonl"
if not SAMPLED.exists():  # streaming the whole mixture takes a while: do it once
    CACHE.mkdir(exist_ok=True)
    with open(SAMPLED, "w", encoding="utf-8") as f:
        for example in mixture.filter(lambda example, i: i in chosen, with_indices=True):
            f.write(json.dumps(example, ensure_ascii=False) + "\n")
sampled = [json.loads(line) for line in open(SAMPLED, encoding="utf-8")]
counts = collections.Counter()
kept = []
for example in sampled:
    counts["sampled"] += 1
    if not keep(example, max_tokens=args.max_tokens):
        counts["dropped_by_keep"] += 1
        continue
    if any(m["role"] == "assistant" and IDENTITY.search(m["content"]) for m in example["messages"]):
        counts["dropped_identity"] += 1
        continue
    messages = example["messages"]
    if messages[0]["role"] != "system":
        messages = [SYSTEM, *messages]
        counts["system_message_added"] += 1
    try:
        build_labels(messages, tokenizer)
    except AssertionError:  # an answer that starts with a newline merges with the header's
        counts["dropped_prefix_unstable"] += 1  # newline: the prompt is no longer a token prefix
        continue
    kept.append({"id": example["id"], "source": example["source"], "messages": messages})
    if counts["sampled"] % 1000 == 0:
        print(dict(counts), flush=True)
counts["kept"] = len(kept)
print(dict(counts))

# split by first user message
def first_user(conversation):
    return next(m["content"] for m in conversation["messages"] if m["role"] == "user").strip()

groups = collections.defaultdict(list)
for conversation in kept:
    groups[first_user(conversation)].append(conversation)
keys = sorted(groups)
random.Random(1).shuffle(keys)
val, train = [], []
for key in keys:
    (val if len(val) < args.val else train).extend(groups[key])
counts["duplicate_prompt_groups"] = sum(len(g) > 1 for g in groups.values())

ifeval_prompts = [json.loads(line)["prompt"].strip() for line in open(args.ifeval, encoding="utf-8")]
def overlaps_ifeval(conversation):
    text = "\n".join(m["content"] for m in conversation["messages"] if m["role"] == "user")
    return any(prompt in text for prompt in ifeval_prompts)
before = len(train)
train = [c for c in train if not overlaps_ifeval(c)]
counts["dropped_ifeval_overlap"] = before - len(train)
assert len(train) >= args.train, f"only {len(train)} training conversations; raise --sample"
train = train[: args.train]

def stats(split):
    lengths, targets = [], []
    for conversation in split:
        ids, labels = build_labels(conversation["messages"], tokenizer)
        lengths.append(len(ids))
        targets.append(sum(l != -100 for l in labels[1:]))
    lengths.sort()
    return {
        "conversations": len(split),
        "tokens": sum(lengths),
        "supervised_tokens": sum(targets),
        "median_length": lengths[len(lengths) // 2],
        "max_length": lengths[-1],
        "sources": dict(collections.Counter(c["source"] for c in split).most_common()),
    }

CACHE.mkdir(exist_ok=True)
for name, split in [("train", train), ("val", val)]:
    with open(CACHE / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for conversation in split:
            f.write(json.dumps(conversation, ensure_ascii=False) + "\n")

write_json(RESULTS / "data_selection.json", {
    "dataset": DATASET, "revision": DATASET_REVISION,
    "rule": f"uniform sample of {args.sample} row indices (seed 0); article keep() with "
            f"max_tokens={args.max_tokens}; identity-string filter; explicit system message; "
            "build_labels prefix assertion must hold; "
            "split by first user message (seed 1); IFEval prompt overlap removed from train",
    "counts": dict(counts),
    "train": stats(train), "val": stats(val),
    "train_ids": [c["id"] for c in train], "val_ids": [c["id"] for c in val],
})
print("train", stats(train)["tokens"], "tokens; val", stats(val)["tokens"], "tokens")
