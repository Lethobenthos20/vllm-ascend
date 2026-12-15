# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp.fused_gdn_prepare import fused_gdn_prepare, gdn_layer_norm_scatter_npu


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
    "tokens,width,heads,ba_dtype",
    [
        (4, 2560, 12, torch.float32),
        (36, 5120, 24, torch.float32),
        (4096, 2560, 12, torch.float32),
        (4096, 1280, 6, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
def test_pcp_restore_and_norm_scatter(tokens, width, heads, ba_dtype, activation):
    torch.manual_seed(7)
    device = "npu"
    dim = 128
    dtype = torch.bfloat16
    chunks = torch.arange(tokens).chunk(4)
    scatter = torch.cat([chunks[i] for i in (0, 3, 1, 2)])
    restore = scatter.argsort().to(device)
    scatter = scatter.to(device)
    valid = torch.ones(tokens, device=device, dtype=torch.bool)
    packed = torch.randn(tokens, width + heads * dim, device=device, dtype=dtype)
    ba = torch.randn(tokens, 2 * heads, device=device, dtype=ba_dtype)
    # Compare against explicit restoration before splitting. Z must keep its
    # packed stride and alias the original, rank-ordered projection.
    # BA is projected on the restored hidden states in both paths.
    ref = fused_gdn_prepare(packed[restore], ba, width, heads, dim)
    got = fused_gdn_prepare(packed, ba, width, heads, dim, restore_idx=restore)
    for i in (0, 2, 3, 4):
        torch.testing.assert_close(got[i], ref[i], atol=0, rtol=0)
    assert got[1].untyped_storage().data_ptr() == packed.untyped_storage().data_ptr()
    torch.testing.assert_close(got[1][restore], ref[1], atol=0, rtol=0)

    x = torch.randn(tokens, heads, dim, device=device, dtype=dtype)
    weight = torch.randn(dim, device=device, dtype=dtype)
    expected = gdn_layer_norm_scatter_npu(x, ref[1], weight, 1e-6, scatter, valid, activation=activation)
    actual = gdn_layer_norm_scatter_npu(
        x, got[1], weight, 1e-6, scatter, valid, activation=activation, z_in_scatter_order=True
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("width,heads", [(1280, 6), (2560, 12), (5120, 24)])
def test_pcp_restore_with_inter_rank_padding(width, heads):
    # Two PCP ranks of 20 rows each. The first rank has two holes, so the
    # last two live physical gates lie beyond the logical prefix.
    rows, dim = 40, 128
    logical_to_physical = torch.tensor([*range(10), *range(20, 40), *range(10, 18)])
    live = logical_to_physical.numel()
    restore = torch.zeros(rows, dtype=torch.long)
    restore[:live] = logical_to_physical
    scatter = torch.zeros_like(restore)
    scatter[logical_to_physical] = torch.arange(live)
    valid = torch.zeros(rows, dtype=torch.bool)
    valid[logical_to_physical] = True
    restore, scatter, valid = (t.to("npu") for t in (restore, scatter, valid))
    packed = torch.randn(rows, width + heads * dim, device="npu", dtype=torch.bfloat16)
    ba = torch.randn(rows, 2 * heads, device="npu", dtype=packed.dtype)
    packed[18:20].fill_(float("nan"))
    ba[live:].fill_(float("nan"))
    ref = fused_gdn_prepare(packed[restore[:live]], ba[:live], width, heads, dim)
    got = fused_gdn_prepare(packed, ba, width, heads, dim, restore_idx=restore)
    for i in (0, 2, 3):
        torch.testing.assert_close(got[i][:live], ref[i], atol=0, rtol=0)
    x = torch.randn_like(ref[1])
    weight = torch.randn(dim, device="npu", dtype=x.dtype)
    expected = gdn_layer_norm_scatter_npu(x, ref[1], weight, 1e-6, scatter, valid)
    actual = gdn_layer_norm_scatter_npu(x, got[1], weight, 1e-6, scatter, valid, z_in_scatter_order=True)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(actual[18:20], torch.zeros_like(actual[18:20]), atol=0, rtol=0)
