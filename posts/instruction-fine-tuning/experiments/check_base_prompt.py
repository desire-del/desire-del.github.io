"""The base model's next-token distribution after the chat template versus a plain-text prompt.

FP32 on CPU, so that BF16 rounding plays no part: top five next tokens for the Mina/Elias request,
and the norms of the chat delimiters' embeddings against the rest of the vocabulary.

    python check_base_prompt.py > results/base_prompt_check.txt
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pilot_common import MODELS, SYSTEM
torch.set_num_threads(8)
name = "Qwen/Qwen2.5-1.5B"
tok = AutoTokenizer.from_pretrained(name, revision=MODELS[name])
request = ("Mina submitted her report on 14 March. Elias submitted his on 11 March. "
           "Return the names in submission order as a JSON array. Return nothing else.")
prompts = {
    "chat template": tok.apply_chat_template([SYSTEM, {"role": "user", "content": request}],
                                             add_generation_prompt=True, return_tensors="pt"),
    "plain text (request, then 'Answer:')": tok(request + "\nAnswer:", return_tensors="pt").input_ids,
}
model = AutoModelForCausalLM.from_pretrained(name, revision=MODELS[name], dtype=torch.float32,
                                             attn_implementation="eager").eval()
with torch.no_grad():
    for label, ids in prompts.items():
        p = model(ids).logits[0, -1].softmax(-1)
        v, i = p.topk(5)
        print(f"{label}: " + ", ".join(f"{tok.decode([j])!r} {x:.3f}" for x, j in zip(v.tolist(), i.tolist())))
    E = model.get_input_embeddings().weight
    norms = E.norm(dim=-1)
    a, b = E[tok.convert_tokens_to_ids("<|im_start|>")], E[tok.convert_tokens_to_ids("<|im_end|>")]
    print(f"embedding norm: <|im_start|> {norms[151644]:.3f}, <|im_end|> {norms[151645]:.3f}, "
          f"<|endoftext|> {norms[151643]:.3f}, median of ordinary tokens {norms[:151643].median():.3f}")
    print(f"cosine(<|im_start|>, <|im_end|>) = {torch.nn.functional.cosine_similarity(a, b, 0):.6f}")
    print(f"norms of the unused rows 151665-151935: min {norms[151665:].min():.3f}, max {norms[151665:].max():.3f}")
    same = (torch.nn.functional.cosine_similarity(E, b[None], dim=-1) > 0.9999).nonzero().flatten()
    print(f"rows pointing the same way as <|im_end|> (cosine > 0.9999): {len(same)}; "
          f"ordinary vocabulary {int((same < 151643).sum())}, "
          f"special tokens 151643-151664 {int(((same >= 151643) & (same < 151665)).sum())} of 22, "
          f"unused rows {int((same >= 151665).sum())} of {E.shape[0] - 151665}; "
          f"norms {norms[same].min():.4f}-{norms[same].max():.4f}")
    print("first ordinary tokens among them:", [tok.convert_ids_to_tokens(int(i)) for i in same[same < 151643][:8]])
