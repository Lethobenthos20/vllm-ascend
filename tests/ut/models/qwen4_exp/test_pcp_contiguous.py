# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.models.qwen4_exp import pcp_contiguous
from vllm_ascend.ops.recurrent_pcp import can_use_contiguous_pcp_rows


@pytest.mark.parametrize(
    ("overrides", "eligible"),
    [
        ({}, True),
        ({"num_actual_tokens": 7}, False),
        ({"num_prefills": 2}, False),
        ({"num_decodes": 1}, False),
        ({"num_spec_decodes": 1}, False),
        ({"pcp_local_idx": torch.empty(8)}, False),
    ],
)
def test_contiguous_rows_require_one_unpadded_prefill(overrides, eligible):
    fields = {
        "num_prefills": 1,
        "num_decodes": 0,
        "num_spec_decodes": 0,
        "num_actual_tokens": 8,
        "pcp_restore_idx": torch.empty(8),
        "pcp_scatter_idx": torch.empty(8),
        "pcp_local_idx": torch.empty(4),
    }
    assert can_use_contiguous_pcp_rows(SimpleNamespace(**(fields | overrides))) is eligible


@pytest.mark.parametrize(
    ("to_contiguous", "source_ranks", "dest_ranks"),
    [(True, (0, 2, 3, 1), (0, 3, 1, 2)), (False, (0, 3, 1, 2), (0, 2, 3, 1))],
)
def test_exchange_keeps_hc_tuple_aligned(monkeypatch, to_contiguous, source_ranks, dest_ranks):
    local_group = SimpleNamespace(rank_in_group=0, world_size=4, device_group=object())
    monkeypatch.setattr(pcp_contiguous, "get_head_parallel_group", lambda: local_group)
    states = [
        (torch.full((3, 5), rank, dtype=torch.bfloat16), None, torch.full((3, 1), rank, dtype=torch.float32))
        for rank in range(4)
    ]
    packed = [
        torch.cat([gate.view(torch.uint8).flatten(), hidden.view(torch.uint8).flatten()]) for hidden, _, gate in states
    ]

    def exchange(recv, send, output_split_sizes, input_split_sizes, group):
        rank = local_group.rank_in_group
        assert group is local_group.device_group
        assert input_split_sizes[dest_ranks[rank]] == sum(input_split_sizes) == send.numel()
        assert output_split_sizes[source_ranks[rank]] == sum(output_split_sizes) == recv.numel()
        torch.testing.assert_close(send, packed[rank])
        recv.copy_(packed[source_ranks[rank]])

    monkeypatch.setattr(pcp_contiguous.dist, "all_to_all_single", exchange)
    for rank in range(4):
        local_group.rank_in_group = rank
        hidden, pending, gate = pcp_contiguous._exchange_hc(states[rank], to_contiguous=to_contiguous)
        expected_hidden, _, expected_gate = states[source_ranks[rank]]
        assert pending is None and hidden.is_contiguous() and gate.is_contiguous()
        torch.testing.assert_close(hidden, expected_hidden)
        torch.testing.assert_close(gate, expected_gate)
