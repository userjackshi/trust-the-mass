"""Decoding-task data -- passkey retrieval + LongBench few-shot subsets.

Two base-model-friendly generation tasks for the decode-time eviction slice:

* ``build_passkey`` -- the Landmark-Attention passkey needle (arXiv:2305.16300): a random 5-digit key
  is buried at a controlled depth inside a filler haystack drawn from ``data/diverse/prose.txt`` (no
  download needed), and the prompt ends "The pass key is" for greedy completion.
  Token-exact assembly at target lengths (2048, 3968) with prompt+gen <= 4096 (the OLMo-2 context
  bound), across a depth x length grid -- the classic long-context retrieval stressor.

* ``load_longbench_subset`` -- LongBench (arXiv:2308.14508) ``triviaqa`` / ``samsum``.
  ``datasets.load_dataset("THUDM/LongBench", ...)`` fails under datasets 5.0 (the script-dataset loader
  was removed and there is no parquet branch), so we read the repository's ``data.zip`` through
  ``huggingface_hub.hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset")`` (pinned to
  LONGBENCH_REVISION) + ``zipfile`` + jsonl (members ``data/triviaqa.jsonl`` / ``data/samsum.jsonl``).
  Each record is already few-shot formatted: ``context`` holds several
  "Passage:...\\nQuestion:...\\nAnswer:X" (or "Dialogue:...\\nSummary:X")
  shots and ``input`` is the final unanswered shot ending in "Answer:\\n" / "Summary: ", so a BASE
  model completes it directly. Prompts over ``max_ctx`` are middle-truncated (the LongBench convention:
  keep the head and the tail, which carry the instruction/shots and the final question). The gold
  ``answers`` list drives EM / token-F1 / ROUGE-L in the driver; generation stops at the first newline.
"""

from __future__ import annotations

import ast
import os
import zipfile
from typing import Dict, List, Optional, Sequence

import paths
import torch
from torch import Tensor

LONGBENCH_REVISION = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"   # THUDM/LongBench revision recorded in RUNS.md

# LongBench prompt templates and generation caps, verbatim: from THUDM/LongBench config/dataset2prompt.json
# and config/dataset2maxlen.json, MIT License, Copyright (c) 2023 THU-KEG & Zhipu AI.
_LB_PROMPT = {
    "triviaqa": ("Answer the question based on the given passage. Only give me the answer and do not "
                 "output any other words. The following are some examples.\n\n{context}\n\n{input}"),
    "samsum": ("Summarize the dialogue into a few short sentences. The following are some examples."
               "\n\n{context}\n\n{input}"),
}
_LB_MAXGEN = {"triviaqa": 32, "samsum": 128}


def _prose_path(path: Optional[str]) -> str:
    if path is not None:
        return path
    return os.path.join(paths.DATA, "diverse", "prose.txt")


def _filler_stream(tok, prose_path: Optional[str]) -> List[int]:
    with open(_prose_path(prose_path)) as f:
        text = f.read()
    return tok(text, add_special_tokens=False).input_ids


def _take(stream: List[int], rng, n: int) -> List[int]:
    """`n` contiguous filler tokens from a random offset, wrapping around the stream."""
    if n <= 0:
        return []
    L = len(stream)
    start = rng.randrange(0, max(1, L))
    out: List[int] = []
    while len(out) < n:
        end = min(start + (n - len(out)), L)
        out.extend(stream[start:end])
        start = 0
    return out[:n]


def _key_digit_span(tok, key_ids: List[int], key: str, window: int = 8):
    """Tight token span ``[a, b)`` of the FIRST occurrence of ``key`` (the 5-digit passkey) inside the
    tokenised key sentence ``key_ids``: the minimal-``a``, minimal-``b`` window whose decoded digits
    contain the key and whose first token is load-bearing (dropping it loses the key). Decode-based, so
    it is robust to digit-splitting tokenizers (Qwen/Llama split digits) AND to byte-level / slow / stub
    tokenizers that lack ``return_offsets_mapping`` -- it only calls ``tok.decode`` on short slices.
    Returns None if the key cannot be located (caller raises)."""
    n = len(key_ids)
    for a in range(n):
        b_found = None
        for b in range(a + 1, min(a + window, n) + 1):
            digs = "".join(ch for ch in tok.decode(key_ids[a:b]) if ch.isdigit())
            if key in digs:
                b_found = b
                break
        if b_found is None:
            continue
        inner = ("".join(ch for ch in tok.decode(key_ids[a + 1:b_found]) if ch.isdigit())
                 if b_found > a + 1 else "")
        if key not in inner:                                       # dropping token a loses the key
            return a, b_found
    return None


def build_passkey(tok, n: int = 90, lengths: Sequence[int] = (2048, 3968), depths: int = 9,
                  seed: int = 0, max_new: int = 16, max_pos: int = 4096,
                  prose_path: Optional[str] = None) -> List[Dict]:
    """`n` passkey examples over a depth x length grid. Each example is a dict:
    ``{ids (LongTensor, len == length), answer (str, the 5-digit key), depth (float in [0,1]),
    length (int), needle_span ((start, end) token indices of the passkey digits in ``ids``)}``.
    Token-exact: prompt length == ``length`` and ``length + max_new <= max_pos`` (the OLMo-2 bound) is
    asserted, so the generation never overruns the context window. ``needle_span`` marks the FIRST of
    the two key mentions (``decode(ids[start:end])`` recovers the 5-digit key -- pinned in a test); the
    decoding task's needle-survival instrumentation tracks how many of those tokens the eviction rule keeps alive."""
    import random

    rng = random.Random(seed)
    stream = _filler_stream(tok, prose_path)
    # Passkey prompt strings (header, question, key sentence): from epfml/landmark-attention, Apache-2.0.
    header = ("There is an important piece of information hidden inside the following text. Find it and "
              "memorise it -- I will quiz you about it afterwards.\n\n")
    question = "\n\nWhat is the pass key? The pass key is"
    header_ids = tok(header, add_special_tokens=True).input_ids           # includes BOS if the tok uses one
    q_ids = tok(question, add_special_tokens=False).input_ids
    depth_grid = [round(i / (depths - 1), 4) for i in range(depths)] if depths > 1 else [0.5]
    combos = [(int(L), d) for L in lengths for d in depth_grid]
    out: List[Dict] = []
    for k in range(int(n)):
        L, d = combos[k % len(combos)]
        if L + max_new > max_pos:
            raise ValueError(f"passkey length {L} + max_new {max_new} exceeds max_pos {max_pos}")
        key = f"{rng.randint(10000, 99999)}"
        key_sent = f" The pass key is {key}. Remember it. {key} is the pass key. "
        key_ids = tok(key_sent, add_special_tokens=False).input_ids
        budget = L - len(header_ids) - len(q_ids) - len(key_ids)
        budget = max(0, budget)
        n_pre = int(round(budget * d))
        n_post = budget - n_pre
        pre = _take(stream, rng, n_pre)
        post = _take(stream, rng, n_post)
        ids = header_ids + pre + key_ids + post + q_ids
        # needle token span: tight [start,end) of the passkey digits in ``ids`` (the FIRST of the two
        # key mentions), by locating them inside the spliced key_ids block. decode(ids[start:end])
        # recovers the key (test-pinned); the decoding task uses it to measure per-cell needle survival under eviction.
        loc = _key_digit_span(tok, key_ids, key)
        if loc is None:
            raise ValueError(f"could not locate the passkey digits in the tokenised key sentence for "
                             f"key {key!r}; tokenizer {type(tok).__name__} unsupported")
        off = len(header_ids) + len(pre)
        needle_span = (off + loc[0], off + loc[1])
        out.append({"ids": torch.tensor(ids, dtype=torch.long), "answer": key,
                    "depth": float(d), "length": int(L), "needle_span": needle_span})
    return out


def load_longbench_subset(task: str, tok, max_ctx: int = 3584, n: int = 100,
                          seed: int = 0) -> List[Dict]:
    """Up to ``n`` LongBench ``triviaqa`` / ``samsum`` few-shot examples read from the LongBench
    data.zip (module docstring). Each example: ``{ids (LongTensor, <= max_ctx), answers (List[str]
    gold), length (int), max_new (int, the LongBench generation cap), depth (None), task}``. Prompts
    over ``max_ctx`` are middle-truncated (keep first + last halves)."""
    if task not in _LB_PROMPT:
        raise ValueError(f"task {task!r} not in {sorted(_LB_PROMPT)}")
    from huggingface_hub import hf_hub_download

    zpath = hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset", revision=LONGBENCH_REVISION)
    fmt = _LB_PROMPT[task]
    maxgen = _LB_MAXGEN[task]
    half = int(max_ctx) // 2
    out: List[Dict] = []
    with zipfile.ZipFile(zpath) as z:
        with z.open(f"data/{task}.jsonl") as f:
            for raw in f:
                import json
                rec = json.loads(raw.decode("utf-8"))
                prompt = fmt.format(context=rec["context"], input=rec["input"])
                ids = tok(prompt, add_special_tokens=True, return_tensors="pt").input_ids[0]
                if ids.numel() > max_ctx:                                 # LongBench middle truncation
                    ids = torch.cat([ids[:half], ids[-half:]])
                ans = rec["answers"]
                if isinstance(ans, str):
                    ans = ast.literal_eval(ans)
                out.append({"ids": ids.to(torch.long), "answers": [str(a) for a in ans],
                            "length": int(rec.get("length", ids.numel())), "max_new": maxgen,
                            "depth": None, "task": task})
                if len(out) >= int(n):
                    break
    return out


def longbench_available() -> bool:
    """True iff the LongBench data.zip is reachable (downloadable or already in the Hugging Face cache);
    tests skip gracefully when absent."""
    try:
        from huggingface_hub import hf_hub_download

        hf_hub_download("THUDM/LongBench", "data.zip", repo_type="dataset", revision=LONGBENCH_REVISION)
        return True
    except Exception:
        return False


__all__ = ["build_passkey", "load_longbench_subset", "longbench_available"]
