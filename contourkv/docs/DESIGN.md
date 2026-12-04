# Design

One allocation rule, two attachments: a reading-time press and a generation-time engine rule.
The byte check is in [VERIFICATION.md](VERIFICATION.md); results are in the paper
([arXiv:2608.25230](https://arxiv.org/abs/2608.25230), Appendix D).

## 1. The rule

A cell is one (layer, KV-head) pair; `base_s` (also $s$ or $T$) is the per-cell budget, $n$ the
number of document keys in a cell, $L$ the layer count, $H$ the KV heads per layer.

1. **Floor.** Every cell keeps `recency_floor(T, n)`: the last $w$ document positions,
   $w = \max(1, \min(32, T\,//\,2))$ capped to $\min(T, n)$. The walk never trades it away.
2. **Global rank walk.** The floors are subtracted from `base_s * L * H`; the remainder is
   granted by one walk over every not-yet-kept (cell, position), ordered by score descending,
   then cell, then position. This is the paper's threshold $\tau$ with deterministic ties.
3. **Realization.** A cache layer is rectangular, so every head in a layer is raised to the
   layer's widest head and tops up with its own next-best keys. The allocation is never reduced,
   and bytes are charged at the realized rectangle.

The capped walk (`rectangle_cap=True`) adds one rule: a grant to a cell already holding
`base_s` positions is skipped and the walk continues, so every cell ends at exactly `base_s`.
The per-layer walk (`per_layer=True`) starts every layer at its floor width, treats a grant
below the layer's rectangle as free and a grant at it as buying one rectangle increment of $H$
tokens, and stops when the rectangle total equals `base_s * L`.

**Rank.** `reconstruction` (the default of the uniform forms) is KVzip's context-reconstruction
score: the press subclasses kvpress's KVzip press, so the score is KVzip's own and only the
allocator differs. It runs a second forward pass, which the paper measured at 8.7x to 13.6x a
dense prefill on Llama-3.1-8B and Qwen2.5-7B at 4,096 and 16,384 tokens. `window` is SnapKV's
observation-window score: the last $w(T)$ prompt rows, group-summed over the GQA group,
max-pooled with kernel 7; no second pass, no tokenizer. The allocator is rank-agnostic.

**Attention sinks.** The reconstruction score keeps KVzip's attention sinks.
`KVzipPress.prepare` scores the first `n_sink = 4` context positions 1.0, the top of the score
range, and the repeat pass rescores only the positions after the chat-template prefix, so the
sinks inside that prefix (all four when the prefix is at least four tokens long) lead the rank
walk. Every cell therefore keeps them on top of its recency window, in the unenforced and the
enforced form alike, at every budget $s \ge 8$. The window score has no sinks.

## 2. The forms

| form | identifier | realization | rank | paper row |
|---|---|---|---|---|
| press | `contourkv-v1` | one rectangle shared by every layer, as wide as the widest cell | reconstruction | budget not enforced |
| capped press | `contourkv-enforced-v1` | exactly `base_s` in every layer and head | reconstruction | budget enforced (benchmark setting) |
| per-layer press | `contourkv-perlayer-v1` | one rectangle per layer, summing to `base_s * L` | window | equal-memory reallocation |
| engine rule | `contourkv-engine-v1` | one rectangle per layer, realized inside the engine | window | budget enforced (retrieval setting) |

Deploy the capped press: its realized bytes equal uniform eviction at the same budget. The
engine rule fits a host that owns the cache and meters per-layer rectangles. The uncapped press
holds far more memory than its nominal budget, so compare it only beside its measured bytes.

## 3. Two constraints of the serving stack

**One rectangle at reading time.** `transformers` builds one causal mask per model forward,
sized from layer 0, and hands it to every decoder layer. A cache ragged across layers makes that
mask mismatch every layer of a different width, which fails in SDPA as soon as the question is
prefilled. The uncapped and capped presses therefore realize one rectangle for all layers. The
per-layer forms need `contourkv.perlayer_masks.perlayer_question_masks`, which installs
decoder-layer pre-hooks inside a scope, rebuilds the bottom-right-aligned mask per layer, and
removes the hooks on exit.

**The GQA padding tax.** A physical layer is padded to its widest head, so under grouped-query
attention with 8 KV heads a grant concentrated on one head pays up to 7/8 padding.

## 4. Condition semantics

A reading-time press compresses the document cache and the question is prefilled afterwards. A
generation-time engine rule prefills the full prompt jointly and evicts at prefill end, so the
question attended the uncompressed document, and the window rows that produce the rank are the
last $w(T)$ rows of the joint prompt, which are question rows. In the paper, moving the eviction
to the document boundary costs 87.6 points of hit rate on eight Llama-3.1-8B cells, restricting
the ranking to document rows costs 88.2, and the difference, the question's attention to the
document, is +0.6 (Appendix D). A user who needs query-agnostic behaviour runs the press.

## 5. Knobs

The knobs live on `ContourKVPress`. With the defaults it is the unenforced press
(`contourkv-v1`) on the reconstruction score.

| knob | default | meaning |
|---|---|---|
| `kept_tokens_per_kv_head` | required | `base_s` |
| `rectangle_cap` | `False` | cap the walk at `base_s` per cell and force the `base_s` rectangle |
| `per_layer` | `False` | spend a realized-rectangle budget per layer; exclusive with `rectangle_cap`; ranks by the window score; declares `requires_perlayer_masks` |
| `score_source` | `None` | `"reconstruction"` or `"window"`; unset means `"reconstruction"`, or `"window"` with `per_layer`, which raises `ValueError` on `"reconstruction"` |

**Budget binding.** The press allocates by an absolute per-cell budget, while the kvpress
pipeline runs a press by `compression_ratio`. Set both, per context:
`compression_ratio = 1 - (kept_per_head + 0.5) / prompt_tokens`, which makes the pipeline's
integer truncation land exactly on the budget.
