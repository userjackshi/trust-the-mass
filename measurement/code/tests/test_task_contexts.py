"""CPU tests for the task-structured context generator (task_contexts) + its capture-path wiring
(the needle anatomy in best_subset.evaluate_instance, measure_heads.task_context_rows, and the pool-extra
clamp). Pure synthetic: a word-level fake tokenizer + a synthetic filler pool, so no dataset, no model,
no GPU. Anchors: token-space assembly is exact (decode round-trip), spans are unique, the manifest is
doc-major, the anatomy counts the needle-drop/oracle-keep configuration on the instance of Example A.1, and
the pool-extra clamp leaves s=8 unchanged while enriching s=4."""

import math

import torch

import task_contexts as tg
from metrics import mean_mu, topmass_subset
from best_subset import OracleConfig, es_oracle, evaluate_instance


# --------------------------------------------------------------------------- fake tokenizer + filler
class FakeTok:
    """A deterministic word-level tokenizer: encode splits on whitespace to stable per-word ids;
    decode inverts (unknown ids -> 'Tok<id>', so a decoded filler window always has a capitalised
    token for the natqa entity)."""

    def __init__(self, bos_token_id=None):
        self.bos_token_id = bos_token_id
        self._vocab = {}
        self._inv = {}
        self._next = 1000

    def encode(self, text, add_special_tokens=False):
        out = []
        for w in text.split():
            i = self._vocab.get(w)
            if i is None:
                i = self._vocab[w] = self._next
                self._inv[self._next] = w
                self._next += 1
            out.append(i)
        return out

    def decode(self, ids):
        return " ".join(self._inv.get(int(i), f"Tok{int(i)}") for i in ids)


def _pool(n):
    """A synthetic filler pool disjoint from the tokenizer's piece-id range (>= 100000), so a spliced
    needle/statement block is a UNIQUE subsequence."""
    return list(range(100000, 100000 + n))


SEQ = 256


def _build(cls, doc_idx, bos=None, model="org/Fake"):
    tok = FakeTok(bos_token_id=bos)
    ids, meta = tg.build_doc(model, cls, doc_idx, tok, SEQ, filler_ids=_pool(4 * SEQ))
    return tok, ids, meta


# --------------------------------------------------------------------------- (1) determinism
def test_generator_determinism_byte_identical():
    for cls in tg.CLASSES:
        _, a, ma = _build(cls, 0)
        _, b, mb = _build(cls, 0)
        assert torch.equal(a, b)                              # identical ids
        assert ma == mb                                       # identical meta
    # a different (class, doc) stream differs
    _, n0, _ = _build("needle", 0)
    _, n1, _ = _build("needle", 1)
    assert not (n0.numel() == n1.numel() and torch.equal(n0, n1))


# --------------------------------------------------------------------------- (2) length + designated rows
def test_length_and_designated_rows_every_doc():
    tok = FakeTok(bos_token_id=2)
    docs = tg.manifest("org/Fake", tok, SEQ, docs_per_class=2, filler_ids=_pool(4 * SEQ))
    assert len(docs) == 6
    for ids, meta in docs:
        assert ids.numel() == SEQ                             # exact length, incl. the bos
        assert meta["designated_rows"] == [SEQ - 1, SEQ - 1 - 8]
        assert all(0 <= a < b <= SEQ for a, b in meta["needle_token_spans"])


def test_manifest_doc_major_one_per_class_first_three():
    tok = FakeTok()
    docs = tg.manifest("org/Fake", tok, SEQ, docs_per_class=2, filler_ids=_pool(4 * SEQ))
    classes = [m["cls"] for _ids, m in docs]
    assert classes == ["needle", "multihop", "natqa", "needle", "multihop", "natqa"]  # doc-major
    assert [m["cls"] for _i, m in docs[:3]] == list(tg.CLASSES)   # the first three docs = one per class


# --------------------------------------------------------------------------- (3) span exactness + uniqueness
def test_needle_span_decode_roundtrip_and_unique():
    for doc_idx in (0, 1):
        tok, ids, meta = _build("needle", doc_idx)
        idl = ids.tolist()
        assert len(meta["needle_token_spans"]) == 1           # only the QUERIED needle is retrieval-critical
        a, b = meta["needle_token_spans"][0]
        block = idl[a:b]
        assert tg._find_subseq(idl, block) == [a]             # the span is a UNIQUE occurrence
        # decode of the span is the planted VALUE (a 36-char UUID-style hex string)
        dec = tok.decode(block)
        assert "-" in dec and len(dec.replace(" ", "")) >= 30
        if doc_idx == 1:
            assert meta["queried_needle_idx"] in range(4)     # one of four; three are distractors


def test_multihop_spans_are_the_queried_chain():
    tok, ids, meta = _build("multihop", 0)
    idl = ids.tolist()
    spans = meta["needle_token_spans"]
    assert len(spans) == meta["chain_len"] >= 3
    for a, b in spans:
        assert tg._find_subseq(idl, idl[a:b]) == [a]          # every chain statement is unique
    # the query asks for the chain tail; the root statement decodes to a "Variable ... equals <num>"
    assert "Variable" in tok.decode(idl[spans[0][0]:spans[0][1]])


def test_natqa_source_span_in_first_half():
    tok, ids, meta = _build("natqa", 0)
    a, b = meta["needle_token_spans"][0]
    assert b - a == tg._NATQA_SRC_LEN
    assert b <= SEQ // 2                                       # the source sentence is in the first half


# --------------------------------------------------------------------------- (4) depth placement
def test_needle_depth_recorded_and_placed_within_tolerance():
    tok, ids, meta = _build("needle", 0)
    depth = meta["depths"][0]
    assert depth in tg.DEPTH_GRID                             # a seeded grid depth, recorded
    bos = 0                                                    # FakeTok default has no bos
    body_len = SEQ - bos - 0                                   # upper bound; the exact body excludes the query
    mid = sum(meta["needle_token_spans"][0]) / 2.0
    frac = mid / body_len
    assert abs(frac - depth) < 0.25                            # planted near its depth (loose tolerance)


# --------------------------------------------------------------------------- (5) needle anatomy in evaluate_instance
def _paper_instance():
    v = torch.tensor([[-1.0], [1.0], [5.0]], dtype=torch.float64)
    p = torch.tensor([0.45, 0.45, 0.10], dtype=torch.float64)
    return p, v


def test_needle_anatomy_counts_drop_keep_config():
    # Example A.1's instance: A* = {0,1}, A_es = {0,2}. key 2 is DROPPED by top-mass but KEPT by the oracle.
    p, v = _paper_instance()
    assert sorted(topmass_subset(p, 2).tolist()) == [0, 1]
    rec = evaluate_instance(p, v, 2, OracleConfig(), needle_keys=[2])
    assert rec["n_needle_keys"] == 1
    assert rec["needle_in_mass"] == 0 and rec["needle_in_aes"] == 1     # the registered drop/keep config
    # key 0 is kept by both; out-of-range keys (>= N) are dropped by the j <= row restriction
    rec0 = evaluate_instance(p, v, 2, OracleConfig(), needle_keys=[0, 99])
    assert rec0["n_needle_keys"] == 1 and rec0["needle_in_mass"] == 1 and rec0["needle_in_aes"] == 1
    # sentinel 0s when no needle key is in context
    recn = evaluate_instance(p, v, 2, OracleConfig(), needle_keys=[7, 8])
    assert recn["n_needle_keys"] == 0 and recn["needle_in_mass"] == 0 and recn["needle_in_aes"] == 0


def test_anatomy_fields_absent_without_needle_keys_bytecompat():
    p, v = _paper_instance()
    rec = evaluate_instance(p, v, 2, OracleConfig())          # no needle_keys -> the standard schema
    for f in ("n_needle_keys", "needle_in_mass", "needle_in_aes"):
        assert f not in rec
    assert "row_class" not in rec and "ctx_class" not in rec  # those are added by measure_heads, taskctx only


# --------------------------------------------------------------------------- (6) measure_heads task_context_rows
def test_task_context_rows_union_and_row_class():
    import measure_heads as rb
    N = 4096
    designated = [N - 1, N - 1 - 8]
    rows, row_class = rb.task_context_rows(N, 6, 256, designated)
    bg = rb.query_rows(N, 6, 256)
    assert set(rows) == set(bg) | set(designated)             # 6 background + 2 designated (deduped)
    assert sorted(rows) == rows
    for r in designated:
        assert row_class[r] == "retrieval"
    for r in bg:
        if r not in designated:
            assert row_class[r] == "background"
    assert sum(1 for r in rows if row_class[r] == "retrieval") == 2


# --------------------------------------------------------------------------- (7) pool-extra clamp
def test_pool_extra_s8_unchanged_s4_enriches():
    torch.manual_seed(0)
    N, d = 64, 4
    p = torch.rand(N, dtype=torch.float64); p /= p.sum()
    v = torch.randn(N, d, dtype=torch.float64)
    mu = mean_mu(p, v)
    def nchall(s, pool_extra):
        _, _, info = es_oracle(p, v, s, mu, OracleConfig(pool_extra=pool_extra, exact_cap=200_000))
        return info["n_chall"]
    assert nchall(8, 24) == nchall(8, 48)                     # s=8: exact-cap binds -> clamp identical
    assert nchall(4, 48) > nchall(4, 24)                      # s=4: pool-extra enriches the challenger set


def test_pool_extra_48_finite_and_exact():
    torch.manual_seed(1)
    N, d = 80, 3
    p = torch.rand(N, dtype=torch.float64); p /= p.sum()
    v = torch.randn(N, d, dtype=torch.float64)
    rec = evaluate_instance(p, v, 8, OracleConfig(pool_extra=48))
    assert rec["es_exact"] == 1.0 and math.isfinite(rec["ES"]) and rec["kappa"] >= 1.0 - 1e-9
