from __future__ import annotations

import pytest
import torch

from kvbench.engine.gqa import GroupedQueryError, sum_query_head_votes


def test_query_head_votes_are_summed_within_each_kv_group() -> None:
    scores = torch.tensor(
        [[
            [[1.0, 2.0, 3.0]],
            [[10.0, 20.0, 30.0]],
            [[100.0, 200.0, 300.0]],
            [[1000.0, 2000.0, 3000.0]],
        ]]
    )
    grouped = sum_query_head_votes(scores, num_kv_heads=2)
    expected = torch.tensor([[[[11.0, 22.0, 33.0]], [[1100.0, 2200.0, 3300.0]]]])
    assert torch.equal(grouped, expected)
    assert not torch.equal(grouped, scores[:, (0, 2)])


def test_sabotage_nondivisible_group_width_is_rejected() -> None:
    scores = torch.ones((1, 3, 1, 4))
    with pytest.raises(GroupedQueryError, match="divisible"):
        sum_query_head_votes(scores, num_kv_heads=2)

