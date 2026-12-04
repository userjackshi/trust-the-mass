"""The task-structured context generator (App. B.5, "Task-structured contexts"): deterministic, content-addressed
retrieval-heavy capture documents for the reconstruction-ceiling run.

The measurement captures (P, V, K) over long NATURAL prose (wikitext); the pooled ceiling (§2 "Selection
ceiling") leaves open whether reconstruction headroom concentrates on retrieval-CRITICAL rows, where the
value-aware methods (CAOTE/VATP/CriticalKV) operate and which natural text under-samples. This module
manufactures three context CLASSES that stress that regime, mirroring the content-diversity run's
structure, so measure_heads can capture over them with the 3-document runs' protocol otherwise verbatim:

  * ``needle``   -- needle-in-haystack. Doc 0: a single planted "The secret code for <NAME> is
                    <VALUE>." sentence (VALUE a UUID-style hex string) in wikitext filler, then a query
                    over it. Doc 1: four such needles, exactly ONE queried (the other three are
                    distractors). Planted at seeded depths drawn from {0.1..0.9}.
  * ``multihop`` -- RULER-style variable chains. "Variable AAA equals 41923." / "Variable BBB equals
                    variable AAA." scattered at seeded positions (chain length 3-4, plus two distractor
                    chains); the query asks for the value of the chain TAIL (multi-hop resolution).
  * ``natqa``    -- a full natural document (a contiguous wikitext slice) with a question appended about
                    an entity from its first half (an anti-synthetic control: final-segment queries over
                    a long natural context; the "answer" correctness is IRRELEVANT -- what matters is
                    that the designated rows are genuine queries over a long natural context).

DETERMINISM. Every stream is ``random.Random((20260710 << 16) ^ zlib.crc32("<SEED_NAMESPACE>|<model>|<cls>|<doc>"))``
-- content-addressed per (model, class, doc), NO wall-clock or global randomness. The needle token
spans are resolved PER MODEL by subsequence search of the planted VALUE's token ids in the assembled
ids, so they are exact for the model's own tokenizer.

TOKEN-SPACE ASSEMBLY (the exactness guarantee). Filler, inserts and the query are tokenised SEPARATELY
and concatenated in token space; the joined id sequence is NEVER re-tokenised. The planted VALUE is
spliced as its own token block, so it appears as a contiguous subsequence of the assembled ids by
construction and the span search is exact (verified by decode round-trip in tests/test_task_contexts.py).
The document ENDS with the query, so the final token is the answer-generation position.

API:
    build_doc(model_id, cls, doc_idx, tokenizer, seq_len) -> (input_ids [len == seq_len], meta)
    manifest(model_id, tokenizer, seq_len, docs_per_class=2)  -> list of (ids, meta)

``meta`` = {cls, doc_idx, needle_token_spans (list of [start, end) in TOKEN space -- the retrieval-
critical keys: the queried needle's VALUE / the queried chain's statements / the source sentence),
queried_needle_idx, designated_rows, depths, queried_key, ...}. ``designated_rows`` = [seq_len-1,
seq_len-1-8] (the answer-generation position and one 8-tokens-back predecessor). The manifest is in
DOC-MAJOR order (for doc_idx: for cls in [needle, multihop, natqa]) so the first 3k docs are k per class
-- three docs give one doc per class -- and the doc's position in the returned list is its capture
document index.
"""

from __future__ import annotations

import random
import re
import zlib
from string import ascii_uppercase
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

SEED_BASE = 20260710                                   # fixed base (shared across the suite)
SEED_NAMESPACE = "c9"                                  # fixed seed namespace of the published task contexts; changing it changes every generated context
CLASSES: Tuple[str, ...] = ("needle", "multihop", "natqa")
DEPTH_GRID: Tuple[float, ...] = tuple(i / 10.0 for i in range(1, 10))   # {0.1, 0.2, ..., 0.9}
_NATQA_SRC_LEN = 24                                    # source-sentence window (tokens) for natqa

# consonant/vowel syllables for pronounceable, tokeniser-friendly pseudo-words (needle NAMEs)
_CONS = "bcdfghjklmnprstvwz"
_VOWL = "aeiou"

_POOL_CACHE: Dict[int, List[int]] = {}                 # id(tokenizer) -> wikitext token pool


# --------------------------------------------------------------------------- seed / rng
def _rng(model_id: str, cls: str, doc_idx: int) -> random.Random:
    """Content-addressed stream for one (model, class, doc): no wall-clock, no global randomness."""
    key = f"{SEED_NAMESPACE}|{model_id}|{cls}|{doc_idx}"
    return random.Random((SEED_BASE << 16) ^ zlib.crc32(key.encode()))


# --------------------------------------------------------------------------- filler pool
def _wikitext_pool(tokenizer) -> List[int]:
    """The wikitext-103 test token pool (mirrors capture.load_wikitext_chunks' load/tokenise path),
    cached per tokenizer object. Needs the wikitext-103 dataset (HF cache or download); the tests never
    reach here (they pass ``filler_ids``)."""
    key = id(tokenizer)
    pool = _POOL_CACHE.get(key)
    if pool is None:
        from datasets import load_dataset
        from capture import WIKITEXT_REVISION
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test", revision=WIKITEXT_REVISION)
        big = " ".join(t for t in ds["text"] if t and not t.strip().startswith("="))
        pool = tokenizer(big, return_tensors="pt").input_ids[0].tolist()
        _POOL_CACHE[key] = pool
    return pool


def _filler_offset(rng: random.Random, pool: List[int], seq_len: int) -> int:
    """A seeded start offset into the filler pool (so each doc draws distinct natural prose)."""
    hi = len(pool) - seq_len - 8
    return rng.randrange(0, hi) if hi > 0 else 0


# --------------------------------------------------------------------------- token helpers
def _enc(tokenizer, text: str) -> List[int]:
    """Encode ``text`` to ids with NO special tokens (pieces are concatenated in token space)."""
    return list(tokenizer.encode(text, add_special_tokens=False))


def _find_subseq(hay: List[int], needle: List[int]) -> List[int]:
    """All start indices where ``needle`` occurs contiguously in ``hay``."""
    n = len(needle)
    if n == 0 or n > len(hay):
        return []
    first = needle[0]
    out: List[int] = []
    for i in range(len(hay) - n + 1):
        if hay[i] == first and hay[i:i + n] == needle:
            out.append(i)
    return out


def _resolve_spans(ids: List[int], blocks: List[List[int]]) -> List[List[int]]:
    """Resolve each block to its UNIQUE [start, end) span in ``ids`` by subsequence search (the token
    spans are exact by construction -- each block was spliced verbatim). Raises if a block is missing
    or ambiguous (a value/statement must occur exactly once)."""
    spans: List[List[int]] = []
    for blk in blocks:
        hits = _find_subseq(ids, blk)
        if len(hits) != 1:
            raise ValueError(f"needle block resolves to {len(hits)} occurrences (want exactly 1); "
                             f"len(block)={len(blk)}")
        spans.append([hits[0], hits[0] + len(blk)])
    return spans


# --------------------------------------------------------------------------- content generators
def _pseudoword(rng: random.Random) -> str:
    """A capitalised pronounceable pseudo-word, e.g. 'Katomel' (deterministic from rng)."""
    n_syl = rng.randint(2, 3)
    w = "".join(rng.choice(_CONS) + rng.choice(_VOWL) for _ in range(n_syl))
    return w[0].upper() + w[1:]


def _uuid(rng: random.Random) -> str:
    """A UUID-style hex VALUE 8-4-4-4-12 (36 chars -> unique token block in a long doc)."""
    hexd = "0123456789abcdef"
    def h(k: int) -> str:
        return "".join(rng.choice(hexd) for _ in range(k))
    return f"{h(8)}-{h(4)}-{h(4)}-{h(4)}-{h(12)}"


def _new_var(rng: random.Random, used: set) -> str:
    """A fresh 3-letter uppercase variable name distinct from all previously used."""
    while True:
        v = "".join(rng.choice(ascii_uppercase) for _ in range(3))
        if v not in used:
            used.add(v)
            return v


def _extract_entity(tokenizer, window_ids: List[int]) -> str:
    """A proper-noun-ish token from the decoded source window (first capitalised word); the answer's
    correctness is irrelevant, only that the query references an entity from the document."""
    try:
        text = tokenizer.decode(list(window_ids))
    except Exception:
        text = ""
    m = re.findall(r"[A-Z][A-Za-z]{2,}", text)
    return m[0] if m else "the subject"


# --------------------------------------------------------------------------- assembly
def _assemble(bos_ids: List[int], filler: List[int], blocks: List[List[int]], depths: List[float],
              query_ids: List[int], seq_len: int) -> List[int]:
    """Splice ``blocks`` into filler at their seeded ``depths`` (filler coordinate), then append the
    query -- all in token space, filler truncated so len == seq_len exactly. The block order in the
    body follows increasing depth; strictly-increasing clamped cut points keep the splices ordered."""
    total_insert = sum(len(b) for b in blocks)
    body_len = seq_len - len(bos_ids) - len(query_ids)
    filler_len = body_len - total_insert
    if filler_len < 0:
        raise ValueError(f"seq_len={seq_len} too small for {total_insert} insert + "
                         f"{len(query_ids)} query tokens")
    if len(filler) < filler_len:
        raise ValueError(f"filler pool too short: need {filler_len}, have {len(filler)}")
    fill = filler[:filler_len]
    order = sorted(range(len(blocks)), key=lambda k: depths[k])
    body: List[int] = []
    fi = 0
    last = -1
    for k in order:
        pos = int(round(depths[k] * filler_len))
        pos = min(max(pos, last + 1), filler_len)          # strictly increasing, within the filler
        last = pos
        body.extend(fill[fi:pos])
        body.extend(blocks[k])
        fi = pos
    body.extend(fill[fi:])
    ids = list(bos_ids) + body + list(query_ids)
    if len(ids) != seq_len:                                # invariant: token-space assembly is exact
        raise AssertionError(f"assembled {len(ids)} tokens, expected {seq_len}")
    return ids


def _designated(seq_len: int) -> List[int]:
    """The two designated retrieval rows: the answer-generation position and its 8-back predecessor."""
    return [seq_len - 1, seq_len - 1 - 8]


# --------------------------------------------------------------------------- per-class builders
def _build_needle(rng, tokenizer, seq_len: int, doc_idx: int, pool: List[int],
                  bos_ids: List[int]) -> Tuple[List[int], dict]:
    n_needles = 1 if doc_idx == 0 else 4
    names = [f"{_pseudoword(rng)} {_pseudoword(rng)}" for _ in range(n_needles)]
    values = [_uuid(rng) for _ in range(n_needles)]
    queried = 0 if n_needles == 1 else rng.randrange(n_needles)
    depths = rng.sample(DEPTH_GRID, n_needles)             # distinct seeded depths from the grid

    blocks: List[List[int]] = []
    queried_val: List[int] = []
    for k in range(n_needles):
        head = _enc(tokenizer, f" The secret code for {names[k]} is")
        val = _enc(tokenizer, " " + values[k])             # the VALUE as its own contiguous block
        tail = _enc(tokenizer, ".")
        blocks.append(head + val + tail)
        if k == queried:
            queried_val = val
    qname = names[queried]
    q_ids = _enc(tokenizer, f"\nQuestion: What is the secret code for {qname}? "
                            f"Answer: The secret code for {qname} is")
    off = _filler_offset(rng, pool, seq_len)
    ids = _assemble(bos_ids, pool[off:], blocks, depths, q_ids, seq_len)
    spans = _resolve_spans(ids, [queried_val])             # retrieval-critical = the queried VALUE
    meta = {
        "cls": "needle", "doc_idx": int(doc_idx), "needle_token_spans": spans,
        "queried_needle_idx": int(queried), "depths": [depths[queried]],
        "designated_rows": _designated(seq_len), "queried_key": qname, "n_needles": n_needles,
    }
    return ids, meta


def _build_multihop(rng, tokenizer, seq_len: int, doc_idx: int, pool: List[int],
                    bos_ids: List[int]) -> Tuple[List[int], dict]:
    used: set = set()
    L = rng.choice((3, 4))
    main = [_new_var(rng, used) for _ in range(L)]
    root = rng.randrange(10000, 99999)
    main_text = [f" Variable {main[0]} equals {root}."]
    for i in range(1, L):
        main_text.append(f" Variable {main[i]} equals variable {main[i - 1]}.")
    distractor_text: List[str] = []
    for _ in range(2):                                     # two distractor chains (never queried)
        dl = rng.choice((3, 4))
        dv = [_new_var(rng, used) for _ in range(dl)]
        distractor_text.append(f" Variable {dv[0]} equals {rng.randrange(10000, 99999)}.")
        for i in range(1, dl):
            distractor_text.append(f" Variable {dv[i]} equals variable {dv[i - 1]}.")

    all_text = main_text + distractor_text
    blocks = [_enc(tokenizer, t) for t in all_text]
    depths = [rng.uniform(0.05, 0.92) for _ in all_text]   # scattered at seeded positions
    tail = main[-1]
    q_ids = _enc(tokenizer, f"\nQuestion: What is the value of variable {tail}? Answer: The value is")
    off = _filler_offset(rng, pool, seq_len)
    ids = _assemble(bos_ids, pool[off:], blocks, depths, q_ids, seq_len)
    spans = _resolve_spans(ids, blocks[:L])                # retrieval-critical = the queried chain
    meta = {
        "cls": "multihop", "doc_idx": int(doc_idx), "needle_token_spans": spans,
        "queried_needle_idx": 0, "depths": depths[:L],
        "designated_rows": _designated(seq_len), "queried_key": tail, "chain_len": L,
    }
    return ids, meta


def _build_natqa(rng, tokenizer, seq_len: int, doc_idx: int, pool: List[int],
                 bos_ids: List[int]) -> Tuple[List[int], dict]:
    off = _filler_offset(rng, pool, seq_len)
    fpool = pool[off:]
    a = rng.randrange(40, max(41, seq_len // 3))           # source-sentence start (first half of body)
    entity = _extract_entity(tokenizer, fpool[a:a + _NATQA_SRC_LEN])
    q_ids = _enc(tokenizer, f"\nQuestion: Who or what is {entity}? Answer:")
    body_len = seq_len - len(bos_ids) - len(q_ids)
    if body_len < a + _NATQA_SRC_LEN:
        raise ValueError(f"seq_len={seq_len} too small for the natqa source window")
    if len(fpool) < body_len:
        raise ValueError("filler pool too short for natqa body")
    ids = list(bos_ids) + fpool[:body_len] + list(q_ids)
    if len(ids) != seq_len:
        raise AssertionError(f"assembled {len(ids)} tokens, expected {seq_len}")
    start = len(bos_ids) + a                               # the source-sentence span (contiguous filler)
    spans = [[start, start + _NATQA_SRC_LEN]]
    meta = {
        "cls": "natqa", "doc_idx": int(doc_idx), "needle_token_spans": spans,
        "queried_needle_idx": 0, "depths": [a / body_len],
        "designated_rows": _designated(seq_len), "queried_key": entity,
    }
    return ids, meta


_BUILDERS = {"needle": _build_needle, "multihop": _build_multihop, "natqa": _build_natqa}


# --------------------------------------------------------------------------- public API
def build_doc(model_id: str, cls: str, doc_idx: int, tokenizer, seq_len: int,
              filler_ids: Optional[List[int]] = None) -> Tuple[Tensor, dict]:
    """One capture document (ids of length exactly seq_len) + its manifest ``meta``. Deterministic and
    content-addressed; ``filler_ids`` overrides the wikitext pool (the tests pass a synthetic pool so
    they need no dataset/model)."""
    if cls not in _BUILDERS:
        raise ValueError(f"unknown context class {cls!r}; expected one of {CLASSES}")
    rng = _rng(model_id, cls, doc_idx)
    pool = filler_ids if filler_ids is not None else _wikitext_pool(tokenizer)
    bos = [tokenizer.bos_token_id] if getattr(tokenizer, "bos_token_id", None) is not None else []
    ids, meta = _BUILDERS[cls](rng, tokenizer, seq_len, doc_idx, pool, bos)
    return torch.tensor(ids, dtype=torch.long), meta


def manifest(model_id: str, tokenizer, seq_len: int, docs_per_class: int = 2,
             filler_ids: Optional[List[int]] = None) -> List[Tuple[Tensor, dict]]:
    """The capture manifest: ``docs_per_class`` docs of each class in DOC-MAJOR order
    (for doc_idx: for cls in CLASSES) -- so the first 3k docs are k documents per class (three docs
    are exactly one per class). A document's position in this list is its capture document index."""
    pool = filler_ids if filler_ids is not None else _wikitext_pool(tokenizer)
    out: List[Tuple[Tensor, dict]] = []
    for doc_idx in range(docs_per_class):
        for cls in CLASSES:
            out.append(build_doc(model_id, cls, doc_idx, tokenizer, seq_len, filler_ids=pool))
    return out


def needle_key_positions(meta: dict) -> List[int]:
    """The union of the doc's needle_token_spans as a sorted list of token positions (the retrieval-
    critical keys); measure_heads passes this to evaluate_instance, which restricts to j <= row."""
    keys: set = set()
    for a, b in meta.get("needle_token_spans", []):
        keys.update(range(int(a), int(b)))
    return sorted(keys)


__all__ = ["SEED_BASE", "CLASSES", "DEPTH_GRID", "build_doc", "manifest", "needle_key_positions"]
