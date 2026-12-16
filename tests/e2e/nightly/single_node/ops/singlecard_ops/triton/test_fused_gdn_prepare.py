# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.ops.triton.fused_gdn_gating import fused_gdn_gating_patch
from vllm_ascend.ops.triton.mamba.state_index import gather_ssm_states
from vllm_ascend.ops.triton.qwen4_exp.fused_gdn_prepare import (
    fused_gdn_prepare,
    gdn_layer_norm_scatter_npu,
    gdn_pcp_projection,
    restore_gdn_input,
    supports_gdn_pcp_projection,
    try_gdn_pcp_gate_state,
)
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type


@pytest.mark.parametrize("chunks", [(0, 2, 3, 1), (3, 1, 0, 2)])
def test_gdn_pcp_projection(chunks):
    if get_ascend_device_type() != AscendDeviceType.A3:
        pytest.skip("Direct BF16 PCP projection is only enabled on A3")
    torch.manual_seed(2026)
    x = torch.randn(3840, 2048, device="npu", dtype=torch.bfloat16)
    indices = torch.arange(3840).view(4, -1)[list(chunks)].flatten().npu()
    qkvz = torch.randn(3072, 2048, device="npu", dtype=x.dtype)
    ba = torch.randn(16, 2048, device="npu", dtype=x.dtype)
    assert supports_gdn_pcp_projection(x, qkvz, ba, indices)
    logical = x.index_select(0, indices)
    for weight in (qkvz, ba):
        actual = gdn_pcp_projection(x, weight, indices)
        reference = torch.nn.functional.linear(logical, weight)
        assert torch.equal(actual.view(torch.int16), reference.view(torch.int16))
    qkv, z = gdn_pcp_projection(x, qkvz, indices, split_qkvz=True)
    assert qkv.is_contiguous() and z.is_contiguous()
    assert qkv.untyped_storage().data_ptr() == z.untyped_storage().data_ptr()
    packed = torch.cat((qkv, z.flatten(1)), dim=-1)
    assert torch.equal(packed.view(torch.int16), torch.nn.functional.linear(logical, qkvz).view(torch.int16))


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("live", [True, False])
def test_gdn_pcp_gate_state(state_dtype, live):
    if get_ascend_device_type() != AscendDeviceType.A3:
        pytest.skip("Direct PCP gate/state is only enabled on A3")
    init_device_properties_triton()
    torch.manual_seed(2026)
    log_alpha = torch.randn(8, device="npu")
    bias = torch.randn(8, device="npu", dtype=state_dtype)
    ba = torch.randn((3840, 16), device="npu", dtype=torch.bfloat16)
    ba[0, 8:] = 21
    b, a = ba.chunk(2, dim=-1)
    state = torch.randn((3, 9, 128, 128), device="npu", dtype=state_dtype)[:, :8]
    idx = torch.tensor([2 if live else -1], dtype=torch.int32, device="npu")
    valid = torch.tensor([live], device="npu")
    result = try_gdn_pcp_gate_state(log_alpha, a, b, bias, state, idx, valid)
    assert result is not None
    expected = (
        *fused_gdn_gating_patch(log_alpha, a.contiguous(), b.contiguous(), bias),
        gather_ssm_states(state, idx, valid),
    )
    for actual, ref in zip(result, expected, strict=True):
        assert actual.shape == ref.shape and actual.dtype == ref.dtype
        assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))
    assert try_gdn_pcp_gate_state(log_alpha, a[:640], b[:640], bias, state, idx, valid) is None
    assert try_gdn_pcp_gate_state(log_alpha, a, b, bias, state, idx.repeat(2), valid.repeat(2)) is None
    assert try_gdn_pcp_gate_state(log_alpha, a, b, bias, state.transpose(-1, -2), idx, valid) is None
    assert try_gdn_pcp_gate_state(log_alpha, a.contiguous(), b.contiguous(), bias, state, idx, valid) is None


def test_gdn_pcp_projection_constraints():
    x = torch.empty(3840, 2048, device="npu", dtype=torch.bfloat16)
    indices = torch.arange(3840, device="npu")
    qkvz = x[:3072]
    ba = x[:16]
    for rows in (384, 640):
        assert not supports_gdn_pcp_projection(x[:rows], qkvz, ba, indices[:rows])
    assert not supports_gdn_pcp_projection(x, ba, qkvz, indices)
    assert not supports_gdn_pcp_projection(x, qkvz, ba, indices, num_v_heads=4)
    assert not supports_gdn_pcp_projection(x, qkvz, ba, indices, head_v_dim=64)
    assert not supports_gdn_pcp_projection(x, qkvz, ba.half(), indices)
    assert not supports_gdn_pcp_projection(x, qkvz, ba, indices.int())
    assert not supports_gdn_pcp_projection(x, qkvz, ba.t().contiguous().t(), indices)
    with pytest.raises(ValueError, match="3840"):
        gdn_pcp_projection(x[:640], qkvz, indices[:640])
    with pytest.raises(ValueError, match="QKVZ"):
        gdn_pcp_projection(x, ba, indices, split_qkvz=True)


@pytest.mark.parametrize("num_tokens", [0, 1, 4, 16, 31, 32, 33, 128, 307, 3584])
@pytest.mark.parametrize("qkv_width,num_v_heads", [(5120, 24), (10240, 48)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fused_gdn_prepare(num_tokens: int, dtype: torch.dtype, qkv_width: int, num_v_heads: int):
    torch.manual_seed(0)
    device = "npu"
    head_v_dim = 128
    z_width = num_v_heads * head_v_dim

    mixed_qkvz = torch.randn(
        (num_tokens, qkv_width + z_width),
        dtype=dtype,
        device=device,
    )
    mixed_ba = torch.randn(
        (num_tokens, 2 * num_v_heads),
        dtype=dtype,
        device=device,
    )

    mixed_qkv, z, b, a, core_attn_out = fused_gdn_prepare(
        mixed_qkvz,
        mixed_ba,
        qkv_width,
        num_v_heads,
        head_v_dim,
    )

    torch.testing.assert_close(mixed_qkv, mixed_qkvz[:, :qkv_width], rtol=0, atol=0)
    torch.testing.assert_close(z, mixed_qkvz[:, qkv_width:].reshape_as(z), rtol=0, atol=0)
    torch.testing.assert_close(b, mixed_ba[:, :num_v_heads], rtol=0, atol=0)
    torch.testing.assert_close(a, mixed_ba[:, num_v_heads:], rtol=0, atol=0)
    torch.testing.assert_close(core_attn_out, torch.zeros_like(core_attn_out), rtol=0, atol=0)

    assert mixed_qkv.is_contiguous()
    assert b.is_contiguous()
    assert a.is_contiguous()
    assert core_attn_out.is_contiguous()
    if num_tokens > 0:
        assert z.untyped_storage().data_ptr() == mixed_qkvz.untyped_storage().data_ptr()
        assert z.storage_offset() == qkv_width
        if num_tokens > 1:
            assert z.stride(0) == mixed_qkvz.stride(0)

    supplied_core_attn_out = torch.full_like(core_attn_out, float("nan"))
    *_, reused_core_attn_out = fused_gdn_prepare(
        mixed_qkvz,
        mixed_ba,
        qkv_width,
        num_v_heads,
        head_v_dim,
        core_attn_out=supplied_core_attn_out,
    )
    assert reused_core_attn_out.data_ptr() == supplied_core_attn_out.data_ptr()
    torch.testing.assert_close(reused_core_attn_out, torch.zeros_like(reused_core_attn_out), rtol=0, atol=0)


@pytest.mark.parametrize(
    "physical,live",
    [(127, 125), (128, 128), (257, 251), (768, 768), (1152, 1152), (1372, 1361), (3840, 3840), (4096, 4095)],
)
def test_pcp_gdn_logical_order(physical, live):
    torch.manual_seed(2026)
    order = torch.randperm(physical, device="npu")[:live]
    indices = torch.zeros(physical, device="npu", dtype=torch.long)
    indices[:live] = order
    valid = torch.arange(physical, device="npu") < live
    hidden = torch.randn(physical, 2048, device="npu", dtype=torch.bfloat16)
    restored = restore_gdn_input(hidden, indices, valid)
    torch.testing.assert_close(restored[:live], hidden.index_select(0, order), atol=0, rtol=0)
    torch.testing.assert_close(restored[live:], torch.zeros_like(restored[live:]), atol=0, rtol=0)

    scatter = torch.zeros_like(indices)
    mask = torch.zeros_like(valid)
    scatter[order] = torch.arange(live, device="npu")
    mask[order] = True
    x = torch.randn(live, 8, 128, device="npu", dtype=hidden.dtype)
    packed = torch.randn(physical, 3072, device="npu", dtype=hidden.dtype)
    ba = torch.randn(physical, 16, device="npu", dtype=hidden.dtype)
    qkv, z, b, a, core = fused_gdn_prepare(packed, ba, 2048, 8, 128, tile_prefill=True)
    assert torch.equal(qkv, packed[:, :2048])
    assert torch.equal(b, ba[:, :8])
    assert torch.equal(a, ba[:, 8:])
    assert torch.equal(core, torch.zeros_like(core))
    assert z.untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()
    z = z[:live]
    weight = torch.randn(128, device="npu", dtype=x.dtype)
    args = (x, z, weight, 1e-6, scatter, mask)
    expected = gdn_layer_norm_scatter_npu(
        x, packed[:live, 2048:].view_as(z), weight, 1e-6, scatter, mask, activation="sigmoid"
    )
    out = torch.full_like(expected, float("nan"))
    actual = gdn_layer_norm_scatter_npu(*args, activation="sigmoid", tile_prefill=True, out=out)
    assert actual.data_ptr() == out.data_ptr()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
