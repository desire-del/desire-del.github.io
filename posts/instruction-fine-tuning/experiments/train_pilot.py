"""Pilot training run: the article's training step and outer loop on the selected conversations.

The optimizer, schedule, `optimizer_step`, `microbatches` and the loop body are the article's
code (Section 5); the only changes are the schedule length (one epoch of the pilot's training
set instead of 20,000 conversations) and the measurements wrapped around each step: wall time,
tokens processed, supervised tokens, learning rate and peak GPU memory. Validation loss is the
same calculation under torch.no_grad(), summed over the validation set and divided by its
supervised-token count.

    python train_pilot.py --model Qwen/Qwen2.5-1.5B --seed 0
"""
import argparse
import itertools
import json
import random
import time

import torch
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from pilot_common import (CACHE, CHECKPOINTS, MODELS, RESULTS, build_labels, check_against_article, collate,
                          environment, load_lora_model, summed_loss, write_json)

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--val-every", type=int, default=20)
args = parser.parse_args()
check_against_article()

short = args.model.split("/")[-1]
run = f"{short}_seed{args.seed}"
torch.manual_seed(args.seed)  # LoRA's random A matrices
tokenizer = AutoTokenizer.from_pretrained(args.model, revision=MODELS[args.model])
train = [json.loads(line) for line in open(CACHE / "train.jsonl", encoding="utf-8")]
val = [json.loads(line) for line in open(CACHE / "val.jsonl", encoding="utf-8")]

model = load_lora_model(args.model, MODELS[args.model])
trainable, total_params = model.get_nb_trainable_parameters()
print(f"trainable params: {trainable:,} || all params: {total_params:,}")

# ---- article, Section 5 (total_steps: one epoch of the pilot's training set)
params = [p for p in model.parameters() if p.requires_grad]
optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.0)
total_steps = len(train) // 32  # one epoch
scheduler = get_linear_schedule_with_warmup(
    optimizer, num_warmup_steps=round(0.03 * total_steps), num_training_steps=total_steps
)

def optimizer_step(model, microbatches):
    n_targets = sum((mb["labels"][:, 1:] != -100).sum() for mb in microbatches)
    step_loss = 0.0
    for mb in microbatches:
        loss = summed_loss(model, mb) / n_targets
        loss.backward()  # gradients add up across microbatches
        step_loss += loss.item()
    torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return step_loss  # @eq-sft for this effective batch

def microbatches(conversations, seed):
    order = list(range(len(conversations)))
    random.Random(seed).shuffle(order)
    for i in order:
        example = build_labels(conversations[i]["messages"], tokenizer)
        batch = collate([example], tokenizer.pad_token_id)
        yield {k: v.to(model.device) for k, v in batch.items()}
# ----

check_against_article(optimizer_step, microbatches)


def validation_loss():
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for mb in microbatches(val, seed=0):
            total += summed_loss(model, mb).item()
            n += (mb["labels"][:, 1:] != -100).sum().item()
    model.train()
    return total / n


def gradient_check():
    """Which parameters receive a gradient from one conversation? (Section 5, 'Start with a pilot')"""
    mb = next(microbatches(train, seed=12345))
    (summed_loss(model, mb) / (mb["labels"][:, 1:] != -100).sum()).backward()
    result = {"lora_A_nonzero": 0, "lora_A_total": 0, "lora_B_nonzero": 0, "lora_B_total": 0,
              "frozen_with_grad": 0}
    for name, p in model.named_parameters():
        has = p.grad is not None and p.grad.abs().sum().item() > 0
        if "lora_A" in name:
            result["lora_A_total"] += 1
            result["lora_A_nonzero"] += has
        elif "lora_B" in name:
            result["lora_B_total"] += 1
            result["lora_B_nonzero"] += has
        elif p.grad is not None:
            result["frozen_with_grad"] += 1
    model.zero_grad(set_to_none=True)
    return result


model.train()
summary = {"run": run, "model": args.model, "revision": MODELS[args.model], "seed": args.seed,
           "trainable_params": trainable, "all_params": total_params,
           "train_conversations": len(train), "val_conversations": len(val),
           "effective_batch": 32, "optimizer_steps": total_steps, "lr": 1e-4,
           "warmup_steps": round(0.03 * total_steps), "environment": environment()}
summary["gradients_before_training"] = gradient_check()
print("gradients before training:", summary["gradients_before_training"])
summary["val_loss_before"] = validation_loss()
print(f"val loss before training: {summary['val_loss_before']:.4f}")

log = []
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
wall_start = time.perf_counter()
# ---- article's outer loop, with measurements around optimizer_step
for step, group in enumerate(itertools.batched(microbatches(train, seed=args.seed), 32)):
    group = list(group)
    torch.cuda.synchronize()
    start = time.perf_counter()
    loss = optimizer_step(model, group)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    row = {"step": step, "loss": loss, "seconds": seconds,
           "lr": scheduler.get_last_lr()[0],
           "tokens": sum(int(mb["attention_mask"].sum()) for mb in group),
           "supervised_tokens": sum(int((mb["labels"][:, 1:] != -100).sum()) for mb in group),
           "max_length": max(mb["input_ids"].shape[1] for mb in group),
           "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
    if (step + 1) % args.val_every == 0 or step + 1 == total_steps:
        row["val_loss"] = validation_loss()
    log.append(row)
    if step % 10 == 0 or "val_loss" in row:
        print(f"step {step}: loss {loss:.3f}" + (f" val {row['val_loss']:.3f}" if "val_loss" in row else "")
              + f" ({row['tokens'] / seconds:.0f} tok/s, peak {row['peak_allocated_bytes'] / 2**30:.2f} GiB)",
              flush=True)
wall = time.perf_counter() - wall_start

summary["gradients_after_training"] = gradient_check()
print("gradients after training:", summary["gradients_after_training"])
compute = sum(r["seconds"] for r in log)
summary.update({
    "val_loss_after": log[-1]["val_loss"],
    "train_loss_first_step": log[0]["loss"], "train_loss_last_step": log[-1]["loss"],
    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    "tokens": sum(r["tokens"] for r in log),
    "supervised_tokens": sum(r["supervised_tokens"] for r in log),
    "step_seconds_total": compute,
    "wall_seconds_including_validation": wall,
    "tokens_per_second": sum(r["tokens"] for r in log) / compute,
    "supervised_tokens_per_second": sum(r["supervised_tokens"] for r in log) / compute,
})
CHECKPOINTS.mkdir(exist_ok=True)
model.save_pretrained(CHECKPOINTS / run)
with open(RESULTS / f"train_log_{run}.jsonl", "w", encoding="utf-8") as f:
    for row in log:
        f.write(json.dumps(row) + "\n")
write_json(RESULTS / f"train_summary_{run}.json", summary)
print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, dict)}, indent=2))
