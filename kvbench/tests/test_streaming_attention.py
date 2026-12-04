"""The streaming attention recompute equals the eager statistic.

kvbench/presses/streaming_attention.py recomputes, from the post-rotary q/k seams, the same
grouped-attention statistic the eager output_attentions path produces, so h2o.py does not need
requires_attentions (no full attention map, sdpa decode). This test drives a probe through the
real engine that declares all three reads (requires_attentions + requires_keys +
requires_queries), so at every phase it holds the eager grouped map and the q/k the streaming
path consumes, from the same forward. It then asserts:

  * the streaming scores agree with grouped[0].sum(dim=1) (prefill) and grouped[0,:,-1,:]
    (decode) to a small float32 tolerance -- the only gap is float re-association of the
    softmax/matmul, quantified here;
  * the keeps H2O draws from the score (h2o_prefill_keep and the decode argmin) are
    bitwise-identical under the eager and streaming scores.
"""

from __future__ import annotations

import pytest
import torch

from kvbench.engine.generation import EvictionContext, generate_case
from kvbench.engine.gqa import sum_query_head_votes
from kvbench.engine.metering import TorchPeakMemoryMeter
from kvbench.engine.needle import NeedleRuleIds, build_needle_case
from kvbench.presses.h2o import h2o_prefill_keep
from kvbench.presses.streaming_attention import (
    grouped_causal_column_mass,
    grouped_live_row,
)
from transformers import LlamaConfig, LlamaForCausalLM


class _StepClock:
    def __init__(self) -> None:
        self.value = 0

    def now_ns(self) -> int:
        self.value += 1_000_000
        return self.value


def _gqa_model(attn: str = "eager", num_kv_heads: int = 2) -> LlamaForCausalLM:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=num_kv_heads,
            head_dim=8,
            max_position_embeddings=512,
            attention_dropout=0.0,
            eos_token_id=None,
        )
        config._attn_implementation = attn
        return LlamaForCausalLM(config).eval()


def _case(length: int = 40):
    needle = (2, 3, 2)
    return build_needle_case(
        haystack_token_ids=tuple(4 + i % 40 for i in range(length - len(needle))),
        needle_token_ids=needle,
        question_token_ids=(1, 1),
        answer_token_ids=(0,),
        document_token_count=length,
        needle_start_token=10,
        requested_depth=0.25,
        generation_seed=7,
        repetition_index=0,
        rules=NeedleRuleIds(
            corpus_assembly="test-only-corpus-v1",
            fact="test-only-fact-v1",
            question="test-only-question-v1",
            depth="test-only-depth-v1",
            prompt="test-only-prompt-v1",
            scoring="test-only-score-v1",
        ),
        corpus_record_ids=("test-only-row",),
    )


class _CaptureProbe:
    """Keep-recent probe that declares all three reads and records, per phase, the eager grouped
    map and the q/k/scaling/softcap the streaming path consumes -- from the SAME forward."""

    identifier = "test-only-capture-probe-v1"
    requires_attentions = True
    requires_keys = True
    requires_queries = True

    def __init__(self, kept: int, num_kv_heads: int) -> None:
        self.kept = kept
        self.num_kv_heads = num_kv_heads
        self.frames: list[dict] = []

    def select(self, context: EvictionContext):
        grouped = tuple(
            sum_query_head_votes(a, num_kv_heads=self.num_kv_heads) for a in context.grouped_attentions
        )
        self.frames.append(
            {
                "phase": context.phase,
                "grouped": tuple(g.detach().clone() for g in grouped),
                "keys": tuple(k.detach().clone() for k in context.cache_keys),
                "queries": tuple(q.detach().clone() for q in context.query_rows),
                "scaling": tuple(context.attention_scaling),
                "softcap": context.attention_softcap,
            }
        )
        selections = []
        for positions in context.cache_positions:
            length = positions.shape[-1]
            idx = torch.arange(max(0, length - self.kept), length)
            selections.append(idx.reshape(1, 1, -1).expand(*positions.shape[:2], -1))
        return tuple(selections)


def _capture(num_kv_heads: int = 2) -> list[dict]:
    probe = _CaptureProbe(kept=8, num_kv_heads=num_kv_heads)
    generate_case(
        model=_gqa_model("eager", num_kv_heads),
        case=_case(),
        max_new_tokens=4,
        generation_seed=5,
        query_visible_to_attachment=True,
        eviction_rule=probe,
        kept_tokens_per_kv_head=8,
        clock=_StepClock(),
        peak_memory_meter=TorchPeakMemoryMeter(),
        required_device_type="cpu",
    )
    assert probe.frames
    return probe.frames


@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_streaming_column_mass_matches_eager_and_keeps_are_identical(num_kv_heads: int) -> None:
    frames = _capture(num_kv_heads)
    prefill = [f for f in frames if f["phase"] == "prefill"]
    assert prefill, "no prefill frame captured"
    max_diff = 0.0
    for frame in prefill:
        for layer, grouped in enumerate(frame["grouped"]):
            eager = grouped[0].float().sum(dim=1)  # (kv, keys) the current implementation's stat
            stream = grouped_causal_column_mass(
                frame["queries"][layer], frame["keys"][layer],
                frame["scaling"][layer], frame["softcap"],
            )
            assert stream.shape == eager.shape
            max_diff = max(max_diff, float((stream - eager).abs().max()))
            assert torch.allclose(stream, eager, atol=1e-4, rtol=0.0)
            # the keeps H2O draws from the column mass are bitwise-identical.
            for kv in range(eager.shape[0]):
                for s in (4, 6, 8):
                    assert h2o_prefill_keep(eager[kv], s).tolist() == h2o_prefill_keep(stream[kv], s).tolist()
    assert max_diff < 1e-4  # quantified: float32 re-association only


@pytest.mark.parametrize("num_kv_heads", [1, 2])
def test_streaming_live_row_matches_eager_and_keeps_are_identical(num_kv_heads: int) -> None:
    frames = _capture(num_kv_heads)
    decode = [f for f in frames if f["phase"] == "decode"]
    assert decode, "no decode frame captured"
    max_diff = 0.0
    for frame in decode:
        for layer, grouped in enumerate(frame["grouped"]):
            eager = grouped[0, :, -1, :].float()  # (kv, keys) the current implementation's stat
            stream = grouped_live_row(
                frame["queries"][layer], frame["keys"][layer],
                frame["scaling"][layer], frame["softcap"],
            )
            assert stream.shape == eager.shape
            max_diff = max(max_diff, float((stream - eager).abs().max()))
            assert torch.allclose(stream, eager, atol=1e-4, rtol=0.0)
            for kv in range(eager.shape[0]):
                # H2O's decode argmin over the accumulator.
                assert int(eager[kv].argmin()) == int(stream[kv].argmin())
    assert max_diff < 1e-4


def test_column_mass_is_stable_across_block_sizes() -> None:
    frame = next(f for f in _capture(2) if f["phase"] == "prefill")
    layer = 0
    big = grouped_causal_column_mass(
        frame["queries"][layer], frame["keys"][layer], frame["scaling"][layer], frame["softcap"],
        block_rows=10_000,
    )
    small = grouped_causal_column_mass(
        frame["queries"][layer], frame["keys"][layer], frame["scaling"][layer], frame["softcap"],
        block_rows=3,
    )
    assert torch.allclose(big, small, atol=1e-6, rtol=0.0)


def test_softcap_path_matches_a_hand_reference() -> None:
    # The tanh soft-cap (Gemma-style attn_logit_softcapping) is applied to the pre-softmax logits;
    # check the live-row recompute against a direct hand computation on small tensors.
    torch.manual_seed(3)
    n_kv, rep, n_keys, hd = 2, 2, 5, 4
    q = torch.randn(n_kv * rep, 1, hd, dtype=torch.float32)
    k = torch.randn(1, n_kv, n_keys, hd, dtype=torch.float32)
    scaling, softcap = 0.5, 30.0
    got = grouped_live_row(q, k, scaling, softcap)
    for kv in range(n_kv):
        acc = torch.zeros(n_keys)
        for h in range(rep):
            logits = (q[kv * rep + h, 0] @ k[0, kv].transpose(0, 1)) * scaling
            logits = softcap * torch.tanh(logits / softcap)
            acc += torch.softmax(logits, dim=-1)
        assert torch.allclose(got[kv], acc, atol=1e-6)
