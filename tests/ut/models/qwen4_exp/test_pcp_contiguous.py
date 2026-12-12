# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import gdn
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
        ({"pcp_restore_idx": None}, False),
        ({"pcp_scatter_idx": None}, False),
        ({"pcp_scatter_idx": torch.empty(12)}, False),
        ({"pcp_local_idx": None}, False),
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
    "enabled, num_prefills, local_rows, fused",
    [(True, 1, 4, True), (False, 1, 4, False), (True, 2, 4, False), (True, 1, 5, False)],
)
def test_packed_gdn_preserves_pcp_ownership(monkeypatch, enabled, num_prefills, local_rows, fused):
    # A, D, B, C in rank order. The inverse permutation differs from the forward one.
    scatter = torch.tensor([0, 1, 6, 7, 2, 3, 4, 5])
    restore = scatter.argsort()
    logical = torch.arange(8 * 8, dtype=torch.float32).reshape(8, 8)
    physical = logical[scatter]
    metadata = SimpleNamespace(
        num_prefills=num_prefills,
        num_decodes=0,
        num_spec_decodes=0,
        num_actual_tokens=8,
        pcp_local_idx=scatter[:4],
        pcp_restore_idx=restore,
        pcp_scatter_idx=scatter,
        pcp_scatter_mask=torch.ones_like(scatter, dtype=torch.bool),
    )
    group = SimpleNamespace(world_size=2, all_gather=Mock(return_value=physical))
    regular_gather = Mock(return_value=logical)
    out_proj = Mock(pcp_group=group, can_reduce_scatter_rows=Mock(return_value=True))
    out_proj.side_effect = lambda x, input_is_scatter_ordered: (x.chunk(4)[1], None)
    layer = SimpleNamespace(
        prefix="gdn",
        fuse_pcp_restore=enabled,
        gqa_interleaved_layout=False,
        num_v_heads=4,
        tp_size=4,
        head_v_dim=2,
        key_dim=8,
        value_dim=8,
        in_proj_qkvz=lambda x: (x, None),
        in_proj_ba=lambda x: (x[:, :2], None),
        out_proj=out_proj,
    )
    context = SimpleNamespace(attn_metadata={"gdn": metadata}, no_compile_layers={"gdn": layer})
    monkeypatch.setattr(gdn, "get_forward_context", lambda: context)
    # Run the projections serially on CPU, without NPU streams.
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    monkeypatch.setattr(torch.ops.vllm, "pcp_gather_tokens", regular_gather)
    monkeypatch.setattr(
        torch.ops.vllm,
        "qwen_gdn_packed_attention_core_norm_scatter_with_output",
        gdn.qwen_gdn_packed_attention_core_norm_scatter_with_output,
    )

    def prepare(qkvz, ba, width, heads, dim, *, core_attn_out, restore_idx):
        assert restore_idx is (restore if fused else None)
        rows = restore_idx if fused else slice(None)
        return qkvz[rows, :width], qkvz[:, width:].view(8, heads, dim), ba[rows, :1], ba[rows, 1:], core_attn_out

    def core(qkv, b, a, out, *, z, norm_scatter_out, norm_scatter_idx, norm_scatter_mask, z_in_scatter_order):
        assert torch.equal(qkv, logical[:, :6])
        assert torch.equal(torch.cat([b, a], dim=1), logical[:, :2])
        assert norm_scatter_idx is scatter and norm_scatter_mask is metadata.pcp_scatter_mask
        assert z_in_scatter_order is fused
        gates = z if z_in_scatter_order else z[scatter]
        norm_scatter_out.copy_(qkv.cumsum(0)[scatter, :2].view_as(out) + gates)

    monkeypatch.setattr(gdn, "fused_gdn_prepare", prepare)
    layer._forward_core = core
    result = gdn.AscendGatedDeltaNetAttention.forward(layer, physical[:local_rows])
    expected = (logical.cumsum(0)[:, :2] + logical[:, 6:])[scatter]
    assert torch.equal(result, expected.chunk(4)[1])
    assert out_proj.call_args.kwargs == {"input_is_scatter_ordered": True}
    assert group.all_gather.call_count == int(fused)
    assert regular_gather.call_count == int(not fused)
