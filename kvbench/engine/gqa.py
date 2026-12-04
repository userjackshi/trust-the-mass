"""Grouped-query vote aggregation without method-specific scoring."""

from __future__ import annotations

import torch


class GroupedQueryError(ValueError):
    """Raised when query-head votes cannot map exactly to key-value groups."""


def sum_query_head_votes(
    query_head_scores: torch.Tensor,
    *,
    num_kv_heads: int,
) -> torch.Tensor:
    """Sum every query-head vote inside its contiguous key-value group.

    The head layout matches the pinned kvpress v0.5.4 grouping in
    `kvpress/attention_patch.py` lines 67-75. This function changes only the head axis;
    query-position and key-position axes remain untouched for the attached rule.
    """
    if query_head_scores.ndim < 3:
        raise GroupedQueryError("query-head scores must have batch, head, and score axes")
    if isinstance(num_kv_heads, bool) or not isinstance(num_kv_heads, int) or num_kv_heads < 1:
        raise GroupedQueryError("num_kv_heads must be a positive integer")
    query_heads = query_head_scores.shape[1]
    if query_heads % num_kv_heads:
        raise GroupedQueryError("query-head count must be divisible by key-value-head count")
    group_width = query_heads // num_kv_heads
    grouped_shape = (
        query_head_scores.shape[0],
        num_kv_heads,
        group_width,
        *query_head_scores.shape[2:],
    )
    return query_head_scores.reshape(grouped_shape).sum(dim=2)

