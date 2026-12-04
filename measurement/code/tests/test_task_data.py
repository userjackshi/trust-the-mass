"""Decoding-task data -- passkey builder invariants + the LongBench cached-zip loader.

Pins that ``build_passkey`` assembles token-exact prompts within the OLMo-2 context bound with a key
the EM scorer recovers, and that ``load_longbench_subset`` parses the REAL cached ``data.zip`` and
respects the middle-truncation ``max_ctx`` (skipped when the LongBench data.zip is neither in the HF
cache nor downloadable). The passkey test uses a hermetic byte-level stub tokenizer so it needs no
network.
"""

import pytest

torch = pytest.importorskip("torch")

import task_data as D  # noqa: E402
import decode_with_eviction as T  # noqa: E402


class _StubTok:
    """Minimal HF-tokenizer-shaped stub: byte-level ids, optional BOS, list or (1,L) tensor output."""
    bos_token_id = 256
    eos_token_id = 257

    def __call__(self, text, add_special_tokens=True, return_tensors=None, truncation=False):
        ids = list(text.encode("utf-8"))
        if add_special_tokens:
            ids = [self.bos_token_id] + ids

        class _R:
            pass

        r = _R()
        r.input_ids = torch.tensor([ids], dtype=torch.long) if return_tensors == "pt" else ids
        return r

    def decode(self, ids, skip_special_tokens=True):
        return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", errors="ignore")


def test_passkey_lengths_within_context_bound():
    """Prompt length == target and target + max_new <= max_pos (the OLMo-2 4096 bound)."""
    tok = _StubTok()
    max_new = 16
    ex = D.build_passkey(tok, n=12, lengths=(256, 512), depths=3, seed=0, max_new=max_new, max_pos=4096)
    assert len(ex) == 12
    for e in ex:
        L = e["ids"].numel()
        assert L == e["length"]                                # token-exact assembly
        assert L + max_new <= 4096                             # never overruns the context window
    assert {e["depth"] for e in ex} == {0.0, 0.5, 1.0}         # the depth grid is exercised
    assert {e["length"] for e in ex} == {256, 512}


def test_passkey_key_in_prompt_and_recovered_by_scorer():
    """The key is inside the assembled prompt, and the EM scorer recovers it from a perfect gen."""
    tok = _StubTok()
    ex = D.build_passkey(tok, n=4, lengths=(256,), depths=2, seed=1, max_new=8, max_pos=4096)
    for e in ex:
        key = e["answer"]
        assert len(key) == 5 and key.isdigit()
        assert key in tok.decode(e["ids"].tolist())            # needle really planted in the haystack
        perfect = T._first_line(f"The pass key is {key}\nPassage: next")
        assert T.score("passkey", perfect, [key])["em"] == 1.0  # scorer recovers a perfect generation
    # a wrong number scores 0 (the scorer is not vacuously true)
    assert T.score("passkey", "The pass key is 00000", [ex[0]["answer"]])["em"] == 0.0 \
        or ex[0]["answer"] == "00000"


def test_longbench_loader_real_zip_and_truncation():
    """The LongBench loader parses the REAL cached data.zip and respects max_ctx middle truncation."""
    if not D.longbench_available():
        pytest.skip("needs the LongBench data.zip (HF cache or network)")
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
    except Exception:  # pragma: no cover
        pytest.skip("Qwen2.5 tokenizer not cached")
    for task in ("triviaqa", "samsum"):
        max_ctx = 1024
        ex = D.load_longbench_subset(task, tok, max_ctx=max_ctx, n=3)
        assert 1 <= len(ex) <= 3
        for e in ex:
            assert e["ids"].numel() <= max_ctx                 # middle truncation respected
            assert e["task"] == task
            assert isinstance(e["answers"], list) and e["answers"]
            assert e["max_new"] in (32, 128)
