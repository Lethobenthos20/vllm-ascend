# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import ForwardContext, override_forward_context

from vllm_ascend.attention import gdn
from vllm_ascend.attention.gdn_attn_builder import AscendGDNPCPMetadataBuilder
from vllm_ascend.ops import head_parallel


def _metadata(restore, *, pcp=2, tp=2, local_rows=4, dummy=False, **overrides):
    builder = object.__new__(AscendGDNPCPMetadataBuilder)
    builder.pcp_size = pcp
    builder.pcp_rank = 0
    builder.head_parallel_size = pcp * tp
    capacity = local_rows * pcp + builder.head_parallel_size
    builder._pcp_logical_idx = torch.arange(capacity)
    for name in ("restore", "scatter", "local"):
        setattr(builder, f"_pcp_{name}_idx", torch.empty(capacity, dtype=torch.long))
        setattr(builder, f"_pcp_{name}_mask", torch.empty(capacity, dtype=torch.bool))
    restore = torch.tensor(restore, dtype=torch.long)
    physical, logical = restore.sort()
    context = SimpleNamespace(
        global_batch=SimpleNamespace(num_tokens=len(restore), num_reqs=overrides.get("num_prefills", 1)),
        local_num_tokens=local_rows,
        hidden_restore_idx=restore,
        local_token_indices=None if dummy else logical[physical < local_rows],
    )
    fields = dict(num_prefills=1, num_decodes=0, num_spec_decodes=0, num_actual_tokens=len(restore))
    return builder._attach_pcp(SimpleNamespace(**(fields | overrides)), context)


@pytest.mark.parametrize(
    "pcp,tp,reduce_results,ubatching,expected",
    [
        (2, 2, False, False, True),
        (2, 4, False, False, True),
        (4, 2, False, False, True),
        (2, 1, True, False, True),
        (2, 4, True, False, False),
        (2, 2, False, True, False),
    ],
)
def test_shard_gdn_enables_pcp_restore_by_default(monkeypatch, pcp, tp, reduce_results, ubatching, expected):
    from vllm.model_executor.layers.mamba import mamba_mixer2

    parallel = SimpleNamespace(
        prefill_context_parallel_size=pcp,
        tensor_parallel_size=tp,
        use_ubatching=ubatching,
    )
    layer = SimpleNamespace(
        prefix="gdn",
        hidden_size=16,
        key_dim=8,
        value_dim=16,
        conv_kernel_size=4,
        num_v_heads=8,
        quant_config=None,
        dt_bias=torch.zeros(8),
        A_log=torch.zeros(8),
        out_proj=SimpleNamespace(reduce_results=reduce_results),
    )

    def fake_linear(*args, **kwargs):
        return SimpleNamespace(weight=SimpleNamespace(data=torch.empty(1, 1)), reduce_results=reduce_results)

    monkeypatch.setattr(head_parallel, "get_head_parallel_size", lambda _: tp * pcp)
    monkeypatch.setattr(head_parallel, "get_head_parallel_rank", lambda: 0)
    for name in ("HeadParallelColumnLinear", "HeadParallelMergedColumnLinear", "HeadParallelRowLinear"):
        monkeypatch.setattr(head_parallel, name, fake_linear)
    monkeypatch.setattr(mamba_mixer2, "mamba_v2_sharded_weight_loader", lambda *args: Mock())
    monkeypatch.setattr(gdn, "initialize_packed_conv_weight", Mock())

    gdn.shard_gdn_heads_over_pcp(layer, parallel)
    assert layer.fuse_pcp_restore is expected


@pytest.mark.parametrize(
    "restore,kwargs,expected",
    [
        ([0, 1, 4, 5, 6, 7, 2], {}, True),
        ([0, 1, 4, 5, 6, 7, 2], {"tp": 4, "num_prefills": 2}, True),
        ([0, 2, 4, 6, 7], {"pcp": 4, "local_rows": 2}, True),
        ([0, 1, 3, 4, 5], {"local_rows": 3}, False),
        ([0, 1], {"dummy": True}, False),
        ([], {}, False),
        ([0, 1], {"num_actual_tokens": 1}, False),
        ([0, 1], {"num_prefills": 0}, False),
        ([0, 1], {"num_decodes": 1}, False),
        ([0, 1], {"num_spec_decodes": 1}, False),
    ],
)
def test_prefill_layout(restore, kwargs, expected):
    assert _metadata(restore, **kwargs).pcp_can_fuse_restore is expected


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({}, True),
        ({"num_prefills": 2}, False),
        ({"num_decodes": 1}, False),
        ({"num_spec_decodes": 1}, False),
        ({"dummy": True}, False),
        ({"tp": 4}, False),
        ({"pcp": 4, "local_rows": 960}, False),
        ({"local_rows": 1922}, False),
    ],
)
def test_full_pcp_chunks(overrides, expected):
    rows = torch.arange(3840).view(4, -1)[[0, 2, 3, 1]].flatten()
    kwargs = {"local_rows": 1920, **overrides}
    assert _metadata(rows.tolist(), **kwargs).pcp_has_full_chunks is expected


@pytest.mark.parametrize(
    "enabled,num_prefills,local_rows,graph,compiling,lora,fused",
    [
        (True, 1, 4, False, False, False, True),
        (True, 2, 4, False, False, False, True),
        (False, 1, 4, False, False, False, False),
        (True, 1, 5, False, False, False, False),
        (True, 1, 4, True, False, False, False),
        (True, 1, 4, False, True, False, False),
        (True, 1, 4, False, False, True, False),
    ],
)
def test_packed_gdn_preserves_pcp_ownership(
    monkeypatch, enabled, num_prefills, local_rows, graph, compiling, lora, fused
):
    # Rank 0 has a hole before the last live gate on rank 1.
    mapping = [0, 1, 4, 5, 6, 7, 2] if num_prefills == 1 else [0, 4, 5, 1, 2, 6, 7]
    metadata = _metadata(mapping, num_prefills=num_prefills)
    scatter = metadata.pcp_scatter_idx
    mask = metadata.pcp_scatter_mask
    lengths = [7] if num_prefills == 1 else [4, 3]
    logical = torch.arange(8 * 8, dtype=torch.float32).reshape(8, 8)
    logical[-1].zero_()
    physical = logical[scatter].masked_fill(~mask[:, None], float("nan"))
    group = SimpleNamespace(world_size=2, all_gather=Mock(return_value=physical))
    regular_gather = Mock(return_value=logical)
    out_proj = Mock(pcp_group=group, can_reduce_scatter_rows=Mock(return_value=True))
    out_proj.side_effect = lambda x, input_is_scatter_ordered: (x, None)

    class _Proj:
        def __call__(self, x):
            return x, None

    qkvz_proj = _Proj()
    if lora:
        qkvz_proj.base_layer = torch.nn.Identity()

    layer = SimpleNamespace(
        prefix="gdn",
        fuse_pcp_restore=enabled,
        gqa_interleaved_layout=False,
        num_v_heads=4,
        tp_size=4,
        head_v_dim=2,
        key_dim=8,
        value_dim=8,
        in_proj_qkvz=qkvz_proj,
        in_proj_ba=Mock(side_effect=lambda x: (x[:, :2], None)),
        out_proj=out_proj,
    )
    context = ForwardContext(
        no_compile_layers={"gdn": layer},
        attn_metadata={"gdn": metadata},
        slot_mapping={},
        cudagraph_runtime_mode=CUDAGraphMode.FULL if graph else CUDAGraphMode.NONE,
    )
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
    monkeypatch.setattr(gdn, "_gdn_ba_stream", Mock())
    monkeypatch.setattr(gdn, "npu_stream_switch", lambda _: nullcontext())
    monkeypatch.setattr(torch.npu, "current_stream", Mock())
    monkeypatch.setattr(torch.Tensor, "record_stream", Mock())
    monkeypatch.setattr(torch.ops.vllm, "pcp_gather_tokens", regular_gather)
    monkeypatch.setattr(gdn, "restore_gdn_input", lambda x, idx, live: x[idx].masked_fill(~live[:, None], 0))
    monkeypatch.setattr(
        torch.ops.vllm,
        "qwen_gdn_packed_attention_core_norm_scatter_with_output",
        gdn.qwen_gdn_packed_attention_core_norm_scatter_with_output,
    )

    def prepare(qkvz, ba, width, heads, dim, *, core_attn_out, tile_prefill):
        assert tile_prefill is fused
        assert torch.equal(qkvz, logical)
        return qkvz[:, :width], qkvz[:, width:].view(8, heads, dim), ba[:, :1], ba[:, 1:], core_attn_out

    def core(qkv, b, a, out, *, z, norm_scatter_out, norm_scatter_idx, norm_scatter_mask, tile_prefill):
        assert tile_prefill is fused
        assert torch.equal(qkv[:7], logical[:7, :6])
        assert torch.equal(torch.cat([b, a], dim=1)[:7], logical[:7, :2])
        assert norm_scatter_idx is scatter and norm_scatter_mask is metadata.pcp_scatter_mask
        gates = z[scatter]
        recurrent = torch.cat([req.cumsum(0) for req in qkv[:7].split(lengths)])
        norm_scatter_out.copy_((recurrent[scatter, :2].view_as(out) + gates).masked_fill(~mask[:, None, None], 0))

    monkeypatch.setattr(gdn, "fused_gdn_prepare", prepare)
    layer._forward_core = core
    with override_forward_context(context):
        result = gdn.AscendGatedDeltaNetAttention.forward(layer, physical[:local_rows])
    # Matching post-projection rows alone would miss row-dependent BF16 rounding.
    assert torch.equal(layer.in_proj_ba.call_args.args[0], logical)
    expected = logical[:, :2].cumsum(0)
    if num_prefills == 2:
        expected[4:] -= expected[3]
    expected = (expected + logical[:, 6:])[scatter]
    assert torch.equal(result, expected.masked_fill(~mask[:, None], 0))
    assert out_proj.call_args.kwargs == {"input_is_scatter_ordered": True}
    assert group.all_gather.call_count == int(fused)
    assert regular_gather.call_count == int(not fused)


@pytest.mark.parametrize("fallback", [None, "bias", "quantized", "gather", "unsupported"])
def test_pcp_direct_projection_chooses_both_branches(monkeypatch, fallback):
    metadata = _metadata([0, 1, 4, 5, 6, 7, 2, 3])
    physical = torch.arange(64, dtype=torch.bfloat16).reshape(8, 8)
    logical = physical[metadata.pcp_restore_idx]
    group = SimpleNamespace(world_size=2, all_gather=Mock(return_value=physical))
    out_proj = Mock(pcp_group=group, can_reduce_scatter_rows=Mock(return_value=True))
    out_proj.side_effect = lambda x, input_is_scatter_ordered: (x, None)

    def projection(width):
        proj = Mock(weight=torch.empty(width, 8), bias=None, gather_output=False)
        proj.quant_method = Mock(spec=gdn.UnquantizedLinearMethod)
        proj.side_effect = lambda x: (x[:, :width], None)
        return proj

    qkvz, ba = projection(8), projection(2)
    if fallback == "bias":
        ba.bias = torch.ones(2)
    if fallback == "quantized":
        qkvz.quant_method = object()
    if fallback == "gather":
        qkvz.gather_output = True
    layer = SimpleNamespace(
        prefix="gdn",
        fuse_pcp_restore=True,
        gqa_interleaved_layout=False,
        num_v_heads=4,
        tp_size=4,
        head_v_dim=2,
        in_proj_qkvz=qkvz,
        in_proj_ba=ba,
        out_proj=out_proj,
    )
    context = ForwardContext(
        no_compile_layers={"gdn": layer},
        attn_metadata={"gdn": metadata},
        slot_mapping={},
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )

    def direct(x, weight, idx, *, split_qkvz=False):
        assert x is physical and idx is metadata.pcp_restore_idx
        if split_qkvz:
            assert weight is qkvz.weight
            return x[idx, :6], x[idx, 6:].view(-1, 1, 2)
        assert weight is ba.weight
        return x[idx, : weight.shape[0]]

    def check_core(q, b, out, scattered, *args):
        if fallback:
            assert args[-1] is None
            assert torch.equal(q, logical)
        else:
            assert torch.equal(q, logical[:, :6])
            assert torch.equal(args[-1], logical[:, 6:].view(-1, 1, 2))
        assert torch.equal(b, logical[:, :2])
        scattered.zero_()

    fused = Mock(side_effect=direct)
    restore = Mock(return_value=logical)
    monkeypatch.setattr(gdn, "_gdn_ba_stream", Mock())
    monkeypatch.setattr(gdn, "npu_stream_switch", lambda _: nullcontext())
    monkeypatch.setattr(torch.npu, "current_stream", Mock())
    monkeypatch.setattr(torch.Tensor, "record_stream", Mock())
    monkeypatch.setattr(gdn, "restore_gdn_input", restore)
    monkeypatch.setattr(gdn, "supports_gdn_pcp_projection", Mock(return_value=fallback != "unsupported"))
    monkeypatch.setattr(gdn, "gdn_pcp_projection", fused)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_scatter_with_output", check_core)
    with override_forward_context(context):
        gdn.AscendGatedDeltaNetAttention.forward(layer, physical[:4])
    group.all_gather.assert_called_once()
    if fallback:
        restore.assert_called_once()
        fused.assert_not_called()
        assert qkvz.call_args.args[0] is ba.call_args.args[0] is logical
    else:
        restore.assert_not_called()
        assert fused.call_count == 2
        ba.assert_not_called()
        qkvz.assert_not_called()


@pytest.mark.parametrize("local_rows", [1, 3, 5])
def test_unaligned_decode_skips_combined_scatter(monkeypatch, local_rows):
    """Unaligned decode rows (restore_idx != scatter_idx) must not use combined ReduceScatter."""
    total = local_rows * 2
    metadata = _metadata(
        list(range(total)),
        pcp=2,
        tp=2,
        local_rows=local_rows,
        num_prefills=0,
        num_decodes=total,
    )
    assert metadata.pcp_restore_idx.numel() == total
    assert metadata.pcp_scatter_idx.numel() > total

    logical = torch.arange(total * 8, dtype=torch.float32).reshape(total, 8)
    group = SimpleNamespace(world_size=2, all_gather=Mock())
    out_proj = Mock(pcp_group=group, can_reduce_scatter_rows=Mock(return_value=True))
    out_proj.side_effect = lambda x, **kwargs: (x, None)
    layer = SimpleNamespace(
        prefix="gdn",
        fuse_pcp_restore=True,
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
    context = ForwardContext(
        no_compile_layers={"gdn": layer},
        attn_metadata={"gdn": metadata},
        slot_mapping={},
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )
    monkeypatch.setattr(gdn, "_gdn_ba_stream", Mock())
    monkeypatch.setattr(gdn, "npu_stream_switch", lambda _: nullcontext())
    monkeypatch.setattr(torch.npu, "current_stream", Mock())
    monkeypatch.setattr(torch.Tensor, "record_stream", Mock())
    monkeypatch.setattr(torch.ops.vllm, "pcp_gather_tokens", Mock(return_value=logical))
    monkeypatch.setattr(
        torch.ops.vllm,
        "qwen_gdn_packed_attention_core_norm_scatter_with_output",
        Mock(side_effect=AssertionError("combined scatter must not run when scatter_idx has TP tail padding")),
    )
    monkeypatch.setattr(
        torch.ops.vllm,
        "qwen_gdn_packed_attention_core_norm_with_output",
        lambda qkvz, ba, out, prefix, is_prefill: out.copy_(qkvz[:, :2].view_as(out)),
    )
    scatter_tokens = Mock(side_effect=lambda x, pcp_size, prefix: x[:local_rows])
    monkeypatch.setattr(torch.ops.vllm, "pcp_scatter_tokens", scatter_tokens)

    with override_forward_context(context):
        result = gdn.AscendGatedDeltaNetAttention.forward(layer, logical[:local_rows])

    assert out_proj.call_args.kwargs == {}
    scatter_tokens.assert_called_once()
    assert torch.equal(result, logical[:local_rows, :2])
