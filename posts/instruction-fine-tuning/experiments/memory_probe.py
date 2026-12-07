"""Does Qwen2.5 with LoRA r=16, BF16, gradient checkpointing and microbatch 1 fit on this GPU?

For each sequence length, run one forward pass, backward pass and AdamW step of the article's loss on one
synthetic conversation (random token IDs, the second half supervised) and record the peak
of torch.cuda.max_memory_allocated(). On Windows the NVIDIA driver can spill to system
memory instead of raising an out-of-memory error, so a length whose peak *reserved* memory
(PyTorch's cached pool, which holds the allocations) exceeds the card's dedicated memory is
reported as "does not fit" even if the step completes.

    python memory_probe.py --model Qwen/Qwen2.5-1.5B
"""
import argparse
import time

import torch

from pilot_common import MODELS, RESULTS, check_against_article, environment, load_lora_model, summed_loss, write_json

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
parser.add_argument("--lengths", default="256,512,1024,1536,2048")
args = parser.parse_args()
check_against_article()

torch.manual_seed(0)
model = load_lora_model(args.model, MODELS[args.model])
model.train()
# Adam state is part of the training footprint: allocate it with a zero learning rate.
optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.0)
total = torch.cuda.get_device_properties(0).total_memory
weights = torch.cuda.memory_allocated()
rows = []
for length in [int(x) for x in args.lengths.split(",")]:
    ids = torch.randint(0, 151_000, (1, length), device="cuda")
    labels = ids.clone()
    labels[:, : length // 2] = -100
    batch = {"input_ids": ids, "labels": labels, "attention_mask": torch.ones_like(ids)}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        for _ in range(2):  # the second pass is the steady state
            loss = summed_loss(model, batch) / (labels[:, 1:] != -100).sum()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        row = {"length": length, "peak_allocated_bytes": peak,
               "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
               "seconds_per_pass": (time.perf_counter() - start) / 2,
               # the caching allocator's reserved pool is what must fit on the card
               "fits_dedicated_memory": torch.cuda.max_memory_reserved() < total}
    except torch.OutOfMemoryError:
        row = {"length": length, "error": "out of memory", "fits_dedicated_memory": False}
    del batch
    torch.cuda.empty_cache()
    rows.append(row)
    print(row, flush=True)

write_json(RESULTS / f"memory_probe_{args.model.split('/')[-1]}.json", {
    "model": args.model, "revision": MODELS[args.model],
    "setup": "LoRA r=16 on 7 projections, BF16 base, gradient checkpointing, microbatch 1",
    "gpu_total_memory_bytes": total, "model_state_allocated_bytes": weights,
    "environment": environment(), "rows": rows,
})
