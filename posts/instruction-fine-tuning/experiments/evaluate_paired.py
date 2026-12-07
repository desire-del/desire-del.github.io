"""Base versus tuned model on the article's Mina/Elias paired test (Section 6).

Two source contexts (the article's dates, and the dates swapped so that Mina comes first)
times two wordings of the request, each asked in a chronological and a reverse variant:
8 prompts, 4 pairs. Every prompt is a fresh conversation with the explicit system message,
generated with the article's protocol (greedy, 1,024 new tokens, stop on <|im_end|> or
<|endoftext|>) and scored with the article's `score`, unrepaired. The base model is also
asked with a plain-text prompt (the request, then a line "Answer:"), as Section 6 suggests.

    python evaluate_paired.py --model Qwen/Qwen2.5-1.5B --adapter checkpoints/Qwen2.5-1.5B_seed0
"""
import argparse
import json

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from pilot_common import MODELS, RESULTS, SYSTEM, check_against_article, environment, generate, score, write_json

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
parser.add_argument("--adapter", required=True)
args = parser.parse_args()
check_against_article()

CONTEXTS = {
    "article": ("Mina submitted her report on 14 March. Elias submitted his on 11 March.", ["Elias", "Mina"]),
    "swapped": ("Mina submitted her report on 9 March. Elias submitted his on 11 March.", ["Mina", "Elias"]),
}
WORDINGS = {
    "article": {
        "chronological": "Return the names in submission order as a JSON array. Return nothing else.",
        "reverse": "Return the names in reverse submission order as a JSON array. Return nothing else.",
    },
    "paraphrase": {
        "chronological": "List the two names as a JSON array, earliest submission first. Output only the array.",
        "reverse": "List the two names as a JSON array, latest submission first. Output only the array.",
    },
}
PROMPTS = []
for context_name, (facts, chronological) in CONTEXTS.items():
    for wording_name, variants in WORDINGS.items():
        for variant, request in variants.items():
            gold = chronological if variant == "chronological" else chronological[::-1]
            PROMPTS.append({"context": context_name, "wording": wording_name, "variant": variant,
                            "user": f"{facts} {request}", "gold": gold})


def plain_generate(model, tokenizer, text, max_new_tokens=1024):
    """Same decoding settings as `generate`, on a plain-text prompt instead of the chat template."""
    stop_ids = [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id]
    prompt = tokenizer(text, return_tensors="pt").input_ids.to(model.device)
    output = model.generate(prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=max_new_tokens,
                            do_sample=False, eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id)
    new_tokens = output[0, prompt.shape[1]:]
    return {"response": tokenizer.decode(new_tokens, skip_special_tokens=True),
            "stopped": new_tokens[-1].item() in stop_ids, "new_tokens": len(new_tokens)}


tokenizer = AutoTokenizer.from_pretrained(args.model, revision=MODELS[args.model])
model = AutoModelForCausalLM.from_pretrained(args.model, revision=MODELS[args.model],
                                             dtype=torch.bfloat16).to("cuda")
rows = []

def run(condition, fn):
    for p in PROMPTS:
        out = fn(p)
        row = {"condition": condition, **{k: p[k] for k in ("context", "wording", "variant", "gold")},
               **out, **score(out["response"], p["gold"])}
        rows.append(row)
        print(condition, p["context"], p["wording"], p["variant"], row["correct"], row["compliant"],
              repr(out["response"][:120]), flush=True)

run("base, chat template", lambda p: generate(model, tokenizer, [SYSTEM, {"role": "user", "content": p["user"]}]))
run("base, plain text", lambda p: plain_generate(model, tokenizer, f"{p['user']}\nAnswer:"))
model = PeftModel.from_pretrained(model, args.adapter)
run("tuned, chat template", lambda p: generate(model, tokenizer, [SYSTEM, {"role": "user", "content": p["user"]}]))

summary = {}
for condition in dict.fromkeys(r["condition"] for r in rows):
    cond = [r for r in rows if r["condition"] == condition]
    pairs = {}
    for r in cond:
        pairs.setdefault((r["context"], r["wording"]), []).append(r["correct"] and r["compliant"])
    summary[condition] = {
        "prompts": len(cond),
        "correct": sum(r["correct"] for r in cond),
        "compliant": sum(r["compliant"] for r in cond),
        "both": sum(r["correct"] and r["compliant"] for r in cond),
        "pairs": len(pairs), "pairs_both_variants": sum(all(v) for v in pairs.values()),
        "hit_token_limit": sum(not r["stopped"] for r in cond),
    }
print(json.dumps(summary, indent=2))
short = args.model.split("/")[-1]
write_json(RESULTS / f"paired_{short}.json", {"model": args.model, "revision": MODELS[args.model],
                                              "adapter": args.adapter.replace("\\", "/"), "environment": environment(),
                                              "summary": summary, "generations": rows})
