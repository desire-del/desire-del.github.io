"""IFEval for the base and the tuned model, scored by the official evaluator.

Generation follows the article's protocol (explicit system message, chat template, greedy,
1,024 new tokens, stop on <|im_end|> or <|endoftext|>), with one change for speed: prompts
are generated in left-padded batches instead of one at a time. Greedy decoding in a batch
can differ from single-prompt decoding by BF16 rounding, so an individual response may
differ from what `pilot_common.generate` would return.

The official evaluator (google-research/instruction_following_eval) is not vendored: download
it at the pinned commit (see README.md) and pass its parent folder as --evaluator.

    python run_ifeval.py --model Qwen/Qwen2.5-1.5B --adapter checkpoints/Qwen2.5-1.5B_seed0 --evaluator <folder>
"""
import argparse
import json
import subprocess
import sys
import time

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from pilot_common import CACHE, MODELS, RESULTS, SYSTEM, environment, write_json

EVALUATOR_COMMIT = "e6890f85757dd84e27ca6df2dd30651dafad28e0"
parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
parser.add_argument("--adapter", default=None, help="needed for the tuned condition")
parser.add_argument("--evaluator", required=True, help="folder that contains instruction_following_eval/")
parser.add_argument("--batch-size", type=int, default=24)  # 32 spilled out of 6 GB on long generations
parser.add_argument("--conditions", default="base,tuned")
args = parser.parse_args()

input_data = CACHE / "ifeval_input_data.jsonl"
prompts = [json.loads(line)["prompt"] for line in open(input_data, encoding="utf-8")]
tokenizer = AutoTokenizer.from_pretrained(args.model, revision=MODELS[args.model])
tokenizer.padding_side = "left"
stop_ids = [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id]
model = AutoModelForCausalLM.from_pretrained(args.model, revision=MODELS[args.model],
                                             dtype=torch.bfloat16).to("cuda")
model.eval()
short = args.model.split("/")[-1]


def generate_all():
    texts = [tokenizer.apply_chat_template([SYSTEM, {"role": "user", "content": p}],
                                           add_generation_prompt=True, tokenize=False) for p in prompts]
    order = sorted(range(len(texts)), key=lambda i: len(tokenizer(texts[i]).input_ids))
    results = [None] * len(texts)
    for start in range(0, len(order), args.batch_size):
        idx = order[start:start + args.batch_size]
        t0 = time.perf_counter()
        enc = tokenizer([texts[i] for i in idx], return_tensors="pt", padding=True,
                        add_special_tokens=False).to("cuda")
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=1024, do_sample=False,
                                 eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id)
        for row, i in enumerate(idx):
            new = out[row, enc["input_ids"].shape[1]:].tolist()
            end = next((k for k, t in enumerate(new) if t in stop_ids), None)
            kept = new if end is None else new[:end]
            results[i] = {"prompt": prompts[i],
                          "response": tokenizer.decode(kept, skip_special_tokens=True),
                          "stopped": end is not None, "new_tokens": len(kept) + (end is not None)}
        print(f"{start + len(idx)}/{len(order)} prompts, {time.perf_counter() - t0:.0f} s, "
              f"peak reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB", flush=True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return results


summary_path = RESULTS / f"ifeval_{short}.json"
previous = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
summary = {"model": args.model, "revision": MODELS[args.model],
           "evaluator": f"google-research/google-research@{EVALUATOR_COMMIT}/instruction_following_eval",
           "batch_size": args.batch_size, "environment": environment(),
           "conditions": previous.get("conditions", {})}
import contextlib

if "tuned" in args.conditions.split(","):
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
for condition in args.conditions.split(","):
    # the base condition runs the same object with the adapter switched off
    switch = model.disable_adapter() if condition == "base" and isinstance(model, PeftModel) else contextlib.nullcontext()
    start = time.perf_counter()
    with switch:
        results = generate_all()
    seconds = time.perf_counter() - start
    responses = RESULTS / f"ifeval_{short}_{condition}_responses.jsonl"
    with open(responses, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    out_dir = RESULTS / f"ifeval_{short}_{condition}"
    out_dir.mkdir(exist_ok=True)
    report = subprocess.run(
        [sys.executable, "-m", "instruction_following_eval.evaluation_main",
         f"--input_data={input_data.resolve()}", f"--input_response_data={responses.resolve()}",
         f"--output_dir={out_dir.resolve()}"],
        cwd=args.evaluator, capture_output=True, text=True, check=True).stdout
    (out_dir / "report.txt").write_text(report, encoding="utf-8")
    scores = {}
    for kind in ("strict", "loose"):
        rows = [json.loads(l) for l in open(out_dir / f"eval_results_{kind}.jsonl", encoding="utf-8")]
        instructions = [x for r in rows for x in r["follow_instruction_list"]]
        scores[kind] = {"prompt_level": sum(r["follow_all_instructions"] for r in rows) / len(rows),
                        "instruction_level": sum(instructions) / len(instructions),
                        "prompts": len(rows), "instructions": len(instructions)}
    summary["conditions"][condition] = {
        **scores, "adapter": args.adapter.replace("\\", "/") if condition == "tuned" else None, "generation_seconds": seconds,
        "hit_token_limit": sum(not r["stopped"] for r in results),
        "median_new_tokens": sorted(r["new_tokens"] for r in results)[len(results) // 2],
    }
    print(condition, json.dumps(summary["conditions"][condition]), flush=True)
    write_json(summary_path, summary)  # after each condition
