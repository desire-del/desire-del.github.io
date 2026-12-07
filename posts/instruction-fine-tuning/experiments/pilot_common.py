"""Shared pieces of the pilot: the article's own functions, copied verbatim, plus small helpers.

The functions marked "verbatim" are copied character for character from ../index.qmd;
`check_against_article()` fails if a copy drifts from the article text. The helpers below
them (paths, JSON writing, generation wrapper) are pilot plumbing, not article code.
"""
import inspect
import json
import pathlib
import time

import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
ARTICLE = HERE.parent / "index.qmd"
RESULTS = HERE / "results"
CACHE = HERE / "cache"            # selected conversations, IFEval data: not committed
CHECKPOINTS = HERE / "checkpoints"  # trained adapters: not committed

DATASET = "allenai/tulu-3-sft-mixture"
DATASET_REVISION = "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be"
MODELS = {
    "Qwen/Qwen2.5-1.5B": "8faed761d45a263340a0528343f099c05c9a4323",
    "Qwen/Qwen2.5-0.5B": "060db6499f32faf8b98477b0a26969ef7d8b9987",
}
SYSTEM = {"role": "system", "content": "You are a helpful assistant."}


# ---- verbatim from index.qmd, "Extend the labels to multi-turn conversations"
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
        assert input_ids[:len(prefix)] == prefix  # the template is prefix-stable
        end = input_ids.index(end_id, len(prefix))
        labels[len(prefix):end + 1] = input_ids[len(prefix):end + 1]
    return input_ids, labels


# ---- verbatim from index.qmd, "Pad by position, not by token"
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


# ---- verbatim from index.qmd, "Align predictions with targets"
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


# ---- verbatim from index.qmd, "Change the instruction while holding the facts fixed"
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


VERBATIM = [build_labels, collate, summed_loss, names_in_order, score]


def check_against_article(*extra):
    """Fail if any copied function no longer appears, character for character, in index.qmd."""
    text = ARTICLE.read_text(encoding="utf-8")
    for fn in [*VERBATIM, *extra]:
        source = inspect.getsource(fn)
        assert source.strip() in text, f"{fn.__name__} differs from the article"


# ---- model setup: the article's "Attach the adapters" block, with the model name and
# revision as arguments and the model moved to the GPU.
def load_lora_model(name, revision, device="cuda"):
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model

    model = AutoModelForCausalLM.from_pretrained(
        name,
        revision=revision,
        dtype=torch.bfloat16,
    ).to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False  # the generation cache is useless during training

    config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, config)
    return model


# ---- generation: the body is the article's "Generate under a fixed protocol" block,
# wrapped in a function so that it can be called once per prompt.
def generate(model, tokenizer, messages, max_new_tokens=1024):
    model.eval()
    model.config.use_cache = True  # turned off for training
    stop_ids = [tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id]
    prompt = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    output = model.generate(
        prompt,
        attention_mask=torch.ones_like(prompt),
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=stop_ids,
        pad_token_id=tokenizer.pad_token_id,
    )
    new_tokens = output[0, prompt.shape[1]:]
    stopped = new_tokens[-1].item() in stop_ids  # False means the token limit was hit
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return {"response": response, "stopped": stopped, "new_tokens": len(new_tokens)}


def write_json(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def environment():
    import peft
    import transformers
    info = {
        "date": time.strftime("%Y-%m-%d"),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "cuda": torch.version.cuda,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        info["gpu_total_memory_bytes"] = props.total_memory
    return info
