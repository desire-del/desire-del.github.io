"""Why does the tuned model not stop? At every position whose label is <|im_end|>, in 30
validation conversations (FP32, CPU): probability and rank of <|im_end|>, and the winning token.

Also counts the rows of the tied embedding matrix that point the same way as <|im_end|>:
their logits are equal, so they share whatever probability that direction receives.

    python diagnose_end_marker.py > results/end_marker_diagnosis.txt
"""
import json, torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from pilot_common import MODELS, build_labels
torch.set_num_threads(8)
name = "Qwen/Qwen2.5-1.5B"
tok = AutoTokenizer.from_pretrained(name, revision=MODELS[name])
END = tok.convert_tokens_to_ids("<|im_end|>")
val = [json.loads(l) for l in open("cache/val.jsonl", encoding="utf-8")][:30]
model = AutoModelForCausalLM.from_pretrained(name, revision=MODELS[name], dtype=torch.float32).eval()
E = model.get_input_embeddings().weight
same = (torch.nn.functional.cosine_similarity(E, E[END][None], dim=-1) > 0.9999).sum().item()
print(f"rows of the (tied) embedding matrix pointing the same way as <|im_end|>: {same} of {E.shape[0]}")
print("output row of <|im_end|> is the input row (tied):", model.get_output_embeddings().weight.data_ptr() == E.data_ptr())

def measure(m, label):
    probs, ranks, winners, answer_nll, n_answer = [], [], {}, 0.0, 0
    with torch.no_grad():
        for c in val:
            ids, labels = build_labels(c["messages"], tok)
            logits = m(torch.tensor([ids])).logits[0, :-1].float()
            lp = logits.log_softmax(-1)
            tgt = torch.tensor(labels[1:])
            for t in (tgt == END).nonzero().flatten().tolist():
                probs.append(lp[t, END].exp().item())
                ranks.append(int((logits[t] > logits[t, END]).sum().item()) + 1)
                w = tok.convert_ids_to_tokens(int(logits[t].argmax()))
                winners[w] = winners.get(w, 0) + 1
            mask = (tgt != -100) & (tgt != END)
            answer_nll += -lp[mask.nonzero().flatten(), tgt[mask]].sum().item(); n_answer += int(mask.sum())
    probs.sort(); ranks.sort()
    print(f"{label}: {len(probs)} end markers; median p(<|im_end|>) {probs[len(probs)//2]:.2e}, "
          f"max {probs[-1]:.2e}; median rank {ranks[len(ranks)//2]}; "
          f"loss on other answer tokens {answer_nll / n_answer:.3f}")
    print("   most frequent argmax where <|im_end|> should be:", sorted(winners.items(), key=lambda x: -x[1])[:6])

measure(model, "base ")
model = PeftModel.from_pretrained(model, "checkpoints/Qwen2.5-1.5B_seed0").eval()
measure(model, "tuned")
