"""Plumbing check for the article's code, on a tiny randomly initialized Qwen2 model (CPU, a few minutes).

It uses the real pinned Qwen2.5 tokenizer (downloaded once, a few MB) and checks:
multi-turn labels, padding, token-normalized gradient accumulation against a full batch,
a short training loop, generation with stop tokens, the content/format scorer, and merging.
It proves the code runs and the objective is computed as described; it says nothing about
the quality of a trained model.

    uv venv --python 3.12 .venv
    uv pip install --python .venv "transformers==4.56.2" "peft==0.22.0" torch
    .venv/Scripts/python tests/plumbing_check.py      # or .venv/bin/python on Linux/macOS
"""
import json
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model

REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B", revision=REVISION)


# ---- article: build_labels
def build_labels(messages, tokenizer):
    input_ids = tokenizer.apply_chat_template(messages, tokenize=True)
    labels = [-100] * len(input_ids)
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        prefix = tokenizer.apply_chat_template(
            messages[:i], tokenize=True, add_generation_prompt=True
        )
        assert input_ids[:len(prefix)] == prefix
        end = input_ids.index(end_id, len(prefix))
        labels[len(prefix):end + 1] = input_ids[len(prefix):end + 1]
    return input_ids, labels


# ---- article: collate
def collate(examples, pad_id):
    width = max(len(ids) for ids, _ in examples)
    batch = {
        "input_ids": torch.full((len(examples), width), pad_id),
        "labels": torch.full((len(examples), width), -100),
        "attention_mask": torch.zeros((len(examples), width), dtype=torch.long),
    }
    for row, (ids, labels) in enumerate(examples):
        batch["input_ids"][row, :len(ids)] = torch.tensor(ids)
        batch["labels"][row, :len(ids)] = torch.tensor(labels)
        batch["attention_mask"][row, :len(ids)] = 1
    return batch


# ---- article: summed loss + optimizer step
def summed_loss(model, batch):
    logits = model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
    ).logits
    shift_logits = logits[:, :-1, :].float()
    shift_labels = batch["labels"][:, 1:]
    return F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )


def optimizer_step(model, microbatches, optimizer, scheduler, params):
    n_targets = sum((mb["labels"][:, 1:] != -100).sum() for mb in microbatches)
    step_loss = 0.0
    for mb in microbatches:
        loss = summed_loss(model, mb) / n_targets
        loss.backward()
        step_loss += loss.item()
    torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return step_loss


# ---- article: scoring
def names_in_order(text, names=("Elias", "Mina")):
    found = sorted((text.find(name), name) for name in names if name in text)
    return [name for _, name in found]


def score(text, gold):
    try:
        value = json.loads(text)
        compliant = isinstance(value, list) and all(isinstance(v, str) for v in value)
    except json.JSONDecodeError:
        compliant = False
    return {"correct": names_in_order(text) == gold, "compliant": compliant}


if __name__ == "__main__":
    conv = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Return the integer two. Nothing else."},
        {"role": "assistant", "content": "2"},
        {"role": "user", "content": "And three?"},
        {"role": "assistant", "content": "3"},
    ]
    ids, labels = build_labels(conv, tokenizer)
    print("supervised:", [tokenizer.decode([i]) for i, l in zip(ids, labels) if l != -100])
    single, single_labels = build_labels(conv[:3], tokenizer)
    print("single supervised:", [tokenizer.decode([i]) for i, l in zip(single, single_labels) if l != -100], len(single))

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True)
    base = Qwen2ForCausalLM(cfg).to(torch.bfloat16)
    lcfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(base, lcfg)
    print("adapter dtype:", {p.dtype for n, p in model.named_parameters() if p.requires_grad})
    params = [p for p in model.parameters() if p.requires_grad]
    # make B nonzero so gradients reach A as well
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.02)

    exs = [build_labels(conv, tokenizer), build_labels(conv[:3], tokenizer)]
    full = collate(exs, tokenizer.pad_token_id)
    micro = [collate([e], tokenizer.pad_token_id) for e in exs]
    # gradient equivalence: two uneven microbatches vs one padded batch
    n_full = (full["labels"][:, 1:] != -100).sum()
    (summed_loss(model, full) / n_full).backward()
    g_full = [p.grad.clone() for p in params]
    model.zero_grad()
    n_micro = sum((mb["labels"][:, 1:] != -100).sum() for mb in micro)
    for mb in micro:
        (summed_loss(model, mb) / n_micro).backward()
    g_micro = [p.grad.clone() for p in params]
    model.zero_grad()
    print("targets", n_full.item(), n_micro.item(),
          "max grad diff", max((a - b).abs().max().item() for a, b in zip(g_full, g_micro)),
          "max grad", max(a.abs().max().item() for a in g_full))
    # naive averaging of microbatch means differs
    for mb in micro:
        (summed_loss(model, mb) / (mb["labels"][:, 1:] != -100).sum() / len(micro)).backward()
    print("naive diff", max((a - p.grad).abs().max().item() for a, p in zip(g_full, params)))
    model.zero_grad()

    optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.0)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=1, num_training_steps=20)
    import itertools, random

    def microbatches(conversations, seed):
        order = list(range(len(conversations)))
        random.Random(seed).shuffle(order)
        for i in order:
            example = build_labels(conversations[i]["messages"], tokenizer)
            batch = collate([example], tokenizer.pad_token_id)
            yield {k: v.to(model.device) for k, v in batch.items()}

    train = [{"messages": conv}, {"messages": conv[:3]}] * 20  # 40 conversations, groups of 2
    model.train()
    for step, group in enumerate(itertools.batched(microbatches(train, seed=0), 2)):
        loss = optimizer_step(model, list(group), optimizer, scheduler, params)
        if step % 5 == 0 or step == 19:
            print(f"step {step}: loss {loss:.3f}")
    # the model's own loss equals summed_loss / supervised-token count (single shift)
    with torch.no_grad():
        own = model(**full).loss.item()
        ref = (summed_loss(model, full) / n_full).item()
    print("internal vs reference loss", own, ref)

    # generation with stop tokens
    model.eval()
    model.config.use_cache = True
    messages = conv[:2]
    stop_ids = [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id]
    prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt")
    output = model.generate(prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=8,
                            do_sample=False, eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id)
    new_tokens = output[0, prompt.shape[1]:]
    stopped = new_tokens[-1].item() in stop_ids
    print("generated", new_tokens.tolist(), "stopped", stopped, repr(tokenizer.decode(new_tokens, skip_special_tokens=True)))

    for t in ['Elias submitted first, then Mina.', '["Mina", "Elias"]', '["Elias", "Mina"]', 'Sure! ["Elias", "Mina"]']:
        print(t, score(t, ["Elias", "Mina"]))
    merged = model.merge_and_unload()
    print(type(merged).__name__)
