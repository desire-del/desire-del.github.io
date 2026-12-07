"""Timings for section 1.4 of the CS336 project page: naive vs incremental BPE merge loop.

Run from the assignment directory (assignments/01-basics of desire-del/llm-from-scratch), in order:
    uv run python merge_loop_timing.py valid   # Algorithm 1 vs Algorithm 3, first 1,000 merges, validation split
    uv run python merge_loop_timing.py train   # instrumented Algorithm 3, 10,000-token vocabulary, training split
    uv run python merge_loop_timing.py full    # the repository's train_bpe, wall time, same merges as `train`
The loops below use the repository's own helpers (get_token_stats, merge_word) and mirror train_bpe.
Results from 2026-12-08 (12 cores, 15 GB RAM, WSL) are quoted on the page.
"""
import json
import sys
import time
from collections import Counter, defaultdict

sys.path.insert(0, ".")
from cs336_basics.tokenizer import (  # noqa: E402
    PAT, get_token_stats, merge_word, parallel_pretokenize, train_bpe,
)

SPECIAL = ["<|endoftext|>"]


def to_bytes_tuples(pretoken_counts):
    return {tuple(bytes([b]) for b in w.encode("utf-8")): f for w, f in pretoken_counts.items()}


def naive(tokens_freq, n_merges):
    words = dict(tokens_freq)
    merges = []
    t_count = t_merge = 0.0
    for _ in range(n_merges):
        t0 = time.perf_counter()
        counts = Counter()
        for toks, f in words.items():
            for pair in zip(toks, toks[1:]):
                counts[pair] += f
        if not counts:
            break
        best = max(counts, key=lambda p: (counts[p], p))
        t1 = time.perf_counter()
        new = {}
        for toks, f in words.items():
            nt = merge_word(toks, best)
            new[nt] = new.get(nt, 0) + f
        words = new
        t2 = time.perf_counter()
        t_count += t1 - t0
        t_merge += t2 - t1
        merges.append(best)
    return merges, t_count, t_merge


def incremental(tokens_freq, n_merges):
    words = list(tokens_freq.keys())
    freqs = list(tokens_freq.values())
    t0 = time.perf_counter()
    pair_counts = Counter()
    pair_to_words = defaultdict(set)
    for idx, (toks, f) in enumerate(zip(words, freqs)):
        st = get_token_stats(toks, f)
        pair_counts.update(st)
        for p in st:
            pair_to_words[p].add(idx)
    t_init = time.perf_counter() - t0
    n_pairs0 = len(pair_counts)
    merges, affected_sizes = [], []
    t_max = t_upd = 0.0
    for _ in range(n_merges):
        if not pair_counts:
            break
        a = time.perf_counter()
        best = max(pair_counts, key=lambda p: (pair_counts[p], p))
        b = time.perf_counter()
        affected = list(pair_to_words[best])
        affected_sizes.append(len(affected))
        touched = set()
        for idx in affected:
            old, f = words[idx], freqs[idx]
            os_ = get_token_stats(old, f)
            nt = merge_word(old, best)
            ns = get_token_stats(nt, f)
            pair_counts.subtract(os_)
            pair_counts.update(ns)
            for p in os_.keys() - ns.keys():
                pair_to_words[p].discard(idx)
            for p in ns.keys() - os_.keys():
                pair_to_words[p].add(idx)
            touched.update(os_)
            touched.update(ns)
            words[idx] = nt
        for p in touched:
            if pair_counts[p] <= 0:
                pair_counts.pop(p, None)
                pair_to_words.pop(p, None)
        merges.append(best)
        c = time.perf_counter()
        t_max += b - a
        t_upd += c - b
    return merges, dict(t_init=t_init, t_max=t_max, t_upd=t_upd, n_pairs0=n_pairs0,
                        affected_mean=sum(affected_sizes) / len(affected_sizes),
                        affected_median=sorted(affected_sizes)[len(affected_sizes) // 2],
                        affected_max=max(affected_sizes), n_merges=len(merges))


def main(which):
    out = {}
    if which == "valid":
        path = "data/TinyStoriesV2-GPT4-valid.txt"
        t = time.perf_counter()
        pc = parallel_pretokenize(input_path=path, pattern=PAT, special_tokens=SPECIAL, num_processes=10)
        out["pretok_s"] = time.perf_counter() - t
        tf = to_bytes_tuples(pc)
        out["distinct_words"] = len(tf)
        for n in (1000,):
            t = time.perf_counter(); m_n, tc, tm = naive(tf, n); out[f"naive_{n}_s"] = time.perf_counter() - t
            out[f"naive_{n}_count_s"], out[f"naive_{n}_merge_s"] = tc, tm
            t = time.perf_counter(); m_i, st = incremental(tf, n); out[f"incr_{n}_s"] = time.perf_counter() - t
            out[f"incr_{n}_stats"] = st
            out[f"same_merges_{n}"] = m_n == m_i
    elif which == "train":
        path = "data/TinyStoriesV2-GPT4-train.txt"
        t = time.perf_counter()
        pc = parallel_pretokenize(input_path=path, pattern=PAT, special_tokens=SPECIAL, num_processes=10)
        out["pretok_s"] = time.perf_counter() - t
        tf = to_bytes_tuples(pc)
        out["distinct_words"] = len(tf)
        t = time.perf_counter(); m_i, st = incremental(tf, 10_000 - 257); out["incr_total_s"] = time.perf_counter() - t
        out["incr_stats"] = st
        ref = json.load(open("cs336_basics/outputs/tinystories_merges.json"))
        out["ref_merges_type"] = type(ref).__name__
        out["ref_merges_len"] = len(ref)
        out["ref_first"] = ref[:3] if isinstance(ref, list) else list(ref)[:3]
        out["mine_first"] = [[a.decode("latin-1"), b.decode("latin-1")] for a, b in m_i[:3]]
        json.dump([[a.hex(), b.hex()] for a, b in m_i], open("incr_merges_hex.json", "w"))
    elif which == "full":
        t = time.perf_counter()
        vocab, merges = train_bpe("data/TinyStoriesV2-GPT4-train.txt", 10_000, SPECIAL)
        out["train_bpe_wall_s"] = time.perf_counter() - t
        out["n_merges"] = len(merges)
        mine = json.load(open("incr_merges_hex.json"))
        out["same_as_instrumented"] = mine == [[a.hex(), b.hex()] for a, b in merges]
        out["longest"] = sorted({v for v in vocab.values()}, key=len)[-3:]
        out["longest"] = [x.decode("utf-8", "replace") for x in out["longest"]]
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
