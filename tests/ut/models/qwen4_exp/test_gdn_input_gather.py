# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.models.qwen4_exp.model import _configure_gdn_input_gather
from vllm_ascend.ops import recurrent_pcp


@pytest.mark.parametrize("pcp_size,tp_size,local_rows", [(2, 2, 4), (2, 2, 3), (2, 4, 5), (4, 2, 1)])
def test_joint_gather_matches_two_stage_gather(monkeypatch, pcp_size, tp_size, local_rows):
    # Each PCP owner has a separate final TP shard containing padding.
    padded = local_rows + (-local_rows) % tp_size
    rows = torch.arange(pcp_size * padded * 2).reshape(pcp_size, padded, 2)
    shards = rows.flatten(0, 1).chunk(pcp_size * tp_size)
    tp_gathers = [torch.cat(shards[i : i + tp_size])[:local_rows] for i in range(0, len(shards), tp_size)]
    restore = torch.arange(pcp_size * local_rows).view(pcp_size, local_rows).T.flatten()
    mask = torch.ones_like(restore, dtype=torch.bool)
    mask[-1] = False
    metadata = SimpleNamespace(pcp_local_idx=torch.arange(local_rows), pcp_restore_idx=restore, pcp_restore_mask=mask)
    group = SimpleNamespace(all_gather=Mock(return_value=torch.cat(shards)))
    monkeypatch.setattr(recurrent_pcp, "pcp_index_mask", lambda x, idx, valid: x[idx].masked_fill(~valid[:, None], 0))

    actual = recurrent_pcp.pcp_gather_sp_tokens(shards[0], group, pcp_size, metadata)
    expected = torch.cat(tp_gathers)[restore]
    expected[-1].zero_()
    torch.testing.assert_close(actual, expected)
    group.all_gather.assert_called_once_with(shards[0], dim=0)


@pytest.mark.parametrize("disabled", [None, "pcp", "tp", "hc", "moe", "graph", "ubatching", "lora"])
def test_only_move_decoder_collectives_when_moe_stays_sharded(disabled):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1 if disabled == "pcp" else 2,
            tensor_parallel_size=1 if disabled == "tp" else 2,
            use_ubatching=disabled == "ubatching",
        ),
        model_config=SimpleNamespace(enforce_eager=disabled != "graph"),
        lora_config=object() if disabled == "lora" else None,
    )
    layer = SimpleNamespace(
        linear_attn=SimpleNamespace(),
        use_hc_sequence_parallel=disabled != "hc",
        use_sequence_parallel=disabled != "moe",
    )
    _configure_gdn_input_gather(layer, config)
    assert getattr(layer.linear_attn, "gather_sp_rows_over_pcp", False) == (disabled is None)
    assert layer.use_hc_sequence_parallel == (disabled not in (None, "hc"))
    assert layer.use_sequence_parallel == (disabled != "moe")
