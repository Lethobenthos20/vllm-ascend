# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch_npu
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.recurrent_pcp import pcp_index_mask
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

_TILE_ROWS = 8
_MIN_TILE_TOKENS = 128
_INPUT_WIDTH = 2048
_PROJECTION_ROWS = 3840
_QKVZ_WIDTH = 3072
_BA_WIDTH = 16
_QKVZ_TILE = (240, 128, 256)
_BA_TILE = (64, 16, 512)
_QKV_WIDTH = 2048
_LOCAL_HEADS = 8
_HEAD_DIM = 128
_GATE_ROWS = 64
_STATE_TILE_SIZE = 1024
_SOFTPLUS_THRESHOLD = 20.0
_ACTIVATION_SWISH = 0
_ACTIVATION_SIGMOID = 1


def _activation_id(activation: str) -> int:
    if activation in ("swish", "silu"):
        return _ACTIVATION_SWISH
    if activation == "sigmoid":
        return _ACTIVATION_SIGMOID
    raise ValueError(f"Unsupported activation: {activation}")


@triton.jit
def fused_gdn_projection_prepare_kernel(
    mixed_qkv,
    b,
    a,
    core_attn_out,
    mixed_qkvz,
    mixed_ba,
    QKVZ_ROW_STRIDE: tl.constexpr,
    BA_ROW_STRIDE: tl.constexpr,
    QKV_WIDTH: tl.constexpr,
    BA_WIDTH: tl.constexpr,
    CORE_WIDTH: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Materialize packed GDN projections and initialize the result buffer."""
    row = tl.program_id(0)
    block = tl.program_id(1)
    offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)

    qkv_mask = offsets < QKV_WIDTH
    qkv = tl.load(mixed_qkvz + row * QKVZ_ROW_STRIDE + offsets, mask=qkv_mask)
    tl.store(mixed_qkv + row * QKV_WIDTH + offsets, qkv, mask=qkv_mask)

    core_mask = offsets < CORE_WIDTH
    tl.store(core_attn_out + row * CORE_WIDTH + offsets, 0.0, mask=core_mask)

    ba_offsets = tl.arange(0, BLOCK_SIZE)
    ba_mask = (block == 0) & (ba_offsets < BA_WIDTH)
    b_data = tl.load(mixed_ba + row * BA_ROW_STRIDE + ba_offsets, mask=ba_mask)
    a_data = tl.load(mixed_ba + row * BA_ROW_STRIDE + BA_WIDTH + ba_offsets, mask=ba_mask)
    tl.store(b + row * BA_WIDTH + ba_offsets, b_data, mask=ba_mask)
    tl.store(a + row * BA_WIDTH + ba_offsets, a_data, mask=ba_mask)


@triton.jit(do_not_specialize=["num_tokens"])
def _fused_gdn_projection_prepare_rows_kernel(
    qkv,
    b,
    a,
    core,
    packed,
    ba,
    num_tokens,
    PACK_STRIDE: tl.constexpr,
    BA_STRIDE: tl.constexpr,
    QKV_WIDTH: tl.constexpr,
    V_HEADS: tl.constexpr,
    CORE_WIDTH: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    feature = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    valid_row = row[:, None] < num_tokens
    qkv_mask = valid_row & (feature[None, :] < QKV_WIDTH)
    values = tl.load(packed + row[:, None] * PACK_STRIDE + feature[None, :], qkv_mask, 0)
    tl.store(qkv + row[:, None] * QKV_WIDTH + feature[None, :], values, qkv_mask)
    # Initialize all rows, including padding, just as the original kernel does.
    tl.store(core + row[:, None] * CORE_WIDTH + feature[None, :], 0.0, valid_row & (feature[None, :] < CORE_WIDTH))
    head = tl.arange(0, triton.next_power_of_2(V_HEADS))
    ba_mask = valid_row & (head[None, :] < V_HEADS) & (tl.program_id(1) == 0)
    b_values = tl.load(ba + row[:, None] * BA_STRIDE + head[None, :], ba_mask, 0)
    a_values = tl.load(ba + row[:, None] * BA_STRIDE + V_HEADS + head[None, :], ba_mask, 0)
    tl.store(b + row[:, None] * V_HEADS + head[None, :], b_values, ba_mask)
    tl.store(a + row[:, None] * V_HEADS + head[None, :], a_values, ba_mask)


def fused_gdn_prepare(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    qkv_width: int,
    num_v_heads: int,
    head_v_dim: int,
    core_attn_out: torch.Tensor | None = None,
    *,
    tile_prefill: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split packed QKVZ/BA projections and zero the padded GDN output.

    QKV, B, and A are materialized because their consumers require dense rows.
    On eligible PCP prefills, tile_prefill also groups eight logical rows
    per program for the smaller head shard. Z remains a view over the packed projection. The output buffer is fully
    initialized so graph-padding rows remain deterministic when the GDN core
    only writes ``num_actual_tokens`` rows.
    """
    if mixed_qkvz.ndim != 2 or mixed_ba.ndim != 2:
        raise ValueError("GDN projections must be rank-2 tensors")
    if mixed_qkvz.shape[0] != mixed_ba.shape[0]:
        raise ValueError("QKVZ and BA projections must have the same token count")
    if mixed_ba.shape[1] != 2 * num_v_heads:
        raise ValueError("BA projection width must be twice the local V-head count")
    if mixed_qkvz.shape[1] != qkv_width + num_v_heads * head_v_dim:
        raise ValueError("QKVZ projection width is inconsistent with the GDN dimensions")

    num_tokens = mixed_qkvz.shape[0]
    mixed_qkv = torch.empty(
        (num_tokens, qkv_width),
        dtype=mixed_qkvz.dtype,
        device=mixed_qkvz.device,
    )
    b = torch.empty(
        (num_tokens, num_v_heads),
        dtype=mixed_ba.dtype,
        device=mixed_ba.device,
    )
    a = torch.empty_like(b)
    expected_core_shape = (num_tokens, num_v_heads, head_v_dim)
    if core_attn_out is None:
        core_attn_out = torch.empty(
            expected_core_shape,
            dtype=mixed_qkvz.dtype,
            device=mixed_qkvz.device,
        )
    elif (
        core_attn_out.shape != expected_core_shape
        or core_attn_out.dtype != mixed_qkvz.dtype
        or core_attn_out.device != mixed_qkvz.device
        or not core_attn_out.is_contiguous()
    ):
        raise ValueError("core_attn_out must be contiguous and match the expected shape, dtype, and device")

    if num_tokens > 0:
        use_pcp_tiles = (
            tile_prefill
            and num_tokens >= _MIN_TILE_TOKENS
            and (qkv_width, num_v_heads, head_v_dim) == (_QKV_WIDTH, _LOCAL_HEADS, _HEAD_DIM)
            and mixed_qkvz.dtype == mixed_ba.dtype == torch.bfloat16
            and get_ascend_device_type() == AscendDeviceType.A3
        )
        if use_pcp_tiles or (
            num_tokens >= 32 and (qkv_width, num_v_heads) in ((5120, 24), (10240, 48)) and head_v_dim == _HEAD_DIM
        ):
            _fused_gdn_projection_prepare_rows_kernel[
                (triton.cdiv(num_tokens, _TILE_ROWS), triton.cdiv(qkv_width, 1024))
            ](
                mixed_qkv,
                b,
                a,
                core_attn_out,
                mixed_qkvz,
                mixed_ba,
                num_tokens,
                mixed_qkvz.stride(0),
                mixed_ba.stride(0),
                qkv_width,
                num_v_heads,
                num_v_heads * head_v_dim,
                _TILE_ROWS,
                1024,
            )
            z = mixed_qkvz[:, qkv_width:].reshape(num_tokens, num_v_heads, head_v_dim)
            return mixed_qkv, z, b, a, core_attn_out
        block_size = 1024
        core_width = num_v_heads * head_v_dim
        grid = (num_tokens, triton.cdiv(max(qkv_width, core_width), block_size))
        fused_gdn_projection_prepare_kernel[grid](
            mixed_qkv,
            b,
            a,
            core_attn_out,
            mixed_qkvz,
            mixed_ba,
            mixed_qkvz.stride(0),
            mixed_ba.stride(0),
            qkv_width,
            num_v_heads,
            core_width,
            BLOCK_SIZE=block_size,
        )

    z = mixed_qkvz[:, qkv_width:].reshape(num_tokens, num_v_heads, head_v_dim)
    return mixed_qkv, z, b, a, core_attn_out


@triton.jit(
    do_not_specialize=[
        "stride_x_token",
        "stride_x_head",
        "stride_z_token",
        "stride_z_head",
        "stride_y_token",
        "stride_y_head",
        "output_tokens",
        "eps",
    ]
)
def _gdn_layer_norm_scatter_kernel(
    X,
    Y,
    W,
    Z,
    indices,
    valid,
    stride_x_token,
    stride_x_head,
    stride_z_token,
    stride_z_head,
    stride_y_token,
    stride_y_head,
    output_tokens,
    eps,
    HEADS: tl.constexpr,
    N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ACTIVATION: tl.constexpr,
):
    """Apply gated RMSNorm while writing PCP scatter-ordered token rows."""
    dst_token = tl.program_id(0)
    head = tl.arange(0, BLOCK_H)
    cols = tl.arange(0, BLOCK_N)
    token_in_range = dst_token < output_tokens
    token_valid = tl.load(valid + dst_token, mask=token_in_range, other=0).to(tl.int1)
    src_token = tl.load(indices + dst_token, mask=token_in_range, other=0)
    value_mask = token_valid & (head[:, None] < HEADS) & (cols[None, :] < N)

    x_ptrs = X + src_token[:, None] * stride_x_token + head[:, None] * stride_x_head + cols[None, :]
    z_ptrs = Z + src_token[:, None] * stride_z_token + head[:, None] * stride_z_head + cols[None, :]
    x = tl.load(x_ptrs, mask=value_mask, other=0.0).to(tl.float32)
    z = tl.load(z_ptrs, mask=value_mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=cols < N, other=0.0).to(tl.float32)

    xbar = tl.where(cols[None, :] < N, x, 0.0)
    rstd = 1.0 / tl.sqrt(tl.sum(xbar * xbar, axis=1) / N + eps)
    y = x * rstd[:, None] * w[None, :]
    # Keep the comparison literal inside JIT code. Newer Triton rejects
    # ordinary Python globals even when the launch argument is constexpr.
    if ACTIVATION == 0:
        y *= z * tl.sigmoid(z)
    else:
        y *= tl.sigmoid(z)
    y = tl.where(token_valid, y, 0.0)

    y_ptrs = Y + dst_token[:, None] * stride_y_token + head[:, None] * stride_y_head + cols[None, :]
    tl.store(y_ptrs, y, mask=token_in_range & (head[:, None] < HEADS) & (cols[None, :] < N))


@triton.jit(do_not_specialize=["num_rows"])
def _restore_gdn_rows(x_ptr, idx_ptr, valid_ptr, out_ptr, num_rows, WIDTH: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    live = tl.load(valid_ptr + rows, mask=rows < num_rows, other=0).to(tl.int1)
    src = tl.load(idx_ptr + rows, mask=rows < num_rows, other=0)
    cols = tl.arange(0, WIDTH)
    values = tl.load(x_ptr + src[:, None] * WIDTH + cols[None, :], mask=live[:, None], other=0.0)
    tl.store(out_ptr + rows[:, None] * WIDTH + cols[None, :], values, mask=(rows < num_rows)[:, None])


def supports_gdn_pcp_projection(
    x: torch.Tensor,
    qkvz_weight: torch.Tensor,
    ba_weight: torch.Tensor,
    indices: torch.Tensor,
    *,
    num_v_heads: int = _LOCAL_HEADS,
    head_v_dim: int = _HEAD_DIM,
) -> bool:
    """Check storage and shapes after the caller establishes the full PCP2 chunk layout."""
    return (
        x.shape == (_PROJECTION_ROWS, _INPUT_WIDTH)
        and (num_v_heads, head_v_dim) == (_LOCAL_HEADS, _HEAD_DIM)
        and qkvz_weight.shape == (_QKVZ_WIDTH, _INPUT_WIDTH)
        and ba_weight.shape == (_BA_WIDTH, _INPUT_WIDTH)
        and indices.shape == (_PROJECTION_ROWS,)
        and x.device.type == "npu"
        and x.device == qkvz_weight.device == ba_weight.device == indices.device
        and x.dtype == qkvz_weight.dtype == ba_weight.dtype == torch.bfloat16
        and indices.dtype == torch.long
        and x.is_contiguous()
        and qkvz_weight.is_contiguous()
        and ba_weight.is_contiguous()
        and indices.is_contiguous()
        and get_ascend_device_type() == AscendDeviceType.A3
        # torch_npu may report a logically contiguous weight with private NZ storage.
        and all(int(torch_npu.get_npu_format(t)) in (0, 2) for t in (x, qkvz_weight, ba_weight))
    )


@triton.jit
def _gdn_pcp_projection(
    x,
    weight,
    indices,
    out,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    QKV_WIDTH: tl.constexpr,
    ROWS: tl.constexpr,
):
    row = tl.program_id(0) * BM
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    # Only X is rank-major. Each tile fits within a single contiguous PCP
    # chunk, so its first logical row determines the whole input address.
    first = tl.load(indices + row).to(tl.int32)
    src = first + tl.arange(0, BM)
    dst = row + tl.arange(0, BM)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for j in range(0, K // BK):
        k = j * BK + tl.arange(0, BK)
        lhs = tl.load(x + src[:, None] * K + k[None, :])
        rhs = tl.load(weight + col[:, None] * K + k[None, :])
        acc = tl.dot(lhs, tl.trans(rhs), acc)
    if QKV_WIDTH:
        # BN divides QKV_WIDTH. Each tile writes just one of the two
        # contiguous views, so only the row stride and base offset change.
        is_qkv = tl.program_id(1) * BN < QKV_WIDTH
        stride = tl.where(is_qkv, QKV_WIDTH, N - QKV_WIDTH)
        base = tl.where(is_qkv, 0, ROWS * QKV_WIDTH - QKV_WIDTH)
        tl.store(out + base + dst[:, None] * stride + col[None, :], acc.to(tl.bfloat16))
    else:
        tl.store(out + dst[:, None] * N + col[None, :], acc.to(tl.bfloat16))


def gdn_pcp_projection(
    x: torch.Tensor, weight: torch.Tensor, indices: torch.Tensor, *, split_qkvz: bool = False
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Project four unpadded contiguous PCP2 chunks in logical order, without a restored copy.

    The caller must check supports_gdn_pcp_projection for both branches. Indices
    map each 960-row logical chunk to consecutive physical rows in the gather.
    With split_qkvz, return contiguous QKV and Z views over a single allocation.
    """
    if (
        x.shape != (_PROJECTION_ROWS, _INPUT_WIDTH)
        or weight.shape not in ((_QKVZ_WIDTH, _INPUT_WIDTH), (_BA_WIDTH, _INPUT_WIDTH))
        or indices.shape != (_PROJECTION_ROWS,)
    ):
        raise ValueError("Expected a full 3840-row PCP2 prefill and a GDN QKVZ or BA projection")
    width = weight.shape[0]
    if split_qkvz and width != _QKVZ_WIDTH:
        raise ValueError("Separate QKV and Z outputs require a QKVZ projection")
    bm, bn, bk = _QKVZ_TILE if width == _QKVZ_WIDTH else _BA_TILE
    out = x.new_empty((_PROJECTION_ROWS, width))
    _gdn_pcp_projection[(_PROJECTION_ROWS // bm, width // bn)](
        x, weight, indices, out, width, _INPUT_WIDTH, bm, bn, bk, _QKV_WIDTH if split_qkvz else 0, _PROJECTION_ROWS
    )
    if split_qkvz:
        split = _PROJECTION_ROWS * _QKV_WIDTH
        flat = out.view(-1)
        return flat[:split].view(_PROJECTION_ROWS, _QKV_WIDTH), flat[split:].view(
            _PROJECTION_ROWS, _LOCAL_HEADS, _HEAD_DIM
        )
    return out


@triton.jit
def _gdn_pcp_gate_state(
    log_alpha,
    a,
    b,
    bias,
    state,
    indices,
    has_state,
    g,
    beta,
    initial,
    state_stride: tl.int64,
    ROW_STRIDE: tl.constexpr,
    GATE_BLOCKS: tl.constexpr,
    ROWS: tl.constexpr,
    HEADS: tl.constexpr,
    STATE_TILE: tl.constexpr,
    THRESHOLD: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < GATE_BLOCKS:
        row = pid * ROWS + tl.arange(0, ROWS)
        head = tl.arange(0, HEADS)
        src = row[:, None] * ROW_STRIDE + head[None, :]
        dst = row[:, None] * HEADS + head[None, :]
        log_val = tl.load(log_alpha + head)
        av = tl.load(a + src)
        bv = tl.load(b + src)
        delta = tl.load(bias + head)
        # Match fused_gdn_gating_patch with unit beta and BTH outputs.
        x = av.to(tl.float32) + delta.to(tl.float32)[None, :]
        softplus = tl.where(x <= THRESHOLD, tl.log(1 + tl.exp(x)), x)
        tl.store(g + dst, -tl.exp(log_val.to(tl.float32)) * softplus)
        tl.store(beta + dst, tl.sigmoid(bv.to(tl.float32)).to(tl.bfloat16))
    else:
        offsets = (pid - GATE_BLOCKS) * STATE_TILE + tl.arange(0, STATE_TILE)
        valid = tl.load(has_state).to(tl.int1)
        pos = tl.load(indices, mask=valid, other=0).to(tl.int64)
        values = tl.load(state + pos * state_stride + offsets, mask=valid, other=0.0)
        tl.store(initial + offsets, values)


def try_gdn_pcp_gate_state(
    log_alpha: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor,
    state: torch.Tensor,
    indices: torch.Tensor,
    has_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Compute gates and gather one initial state for A3 PCP prefill, or request fallback.

    Only accepts BA views from the full direct projection. The caller selects
    single-request FLA prefill with sigmoid beta and no checkpoints.
    """
    if not (
        a.shape == b.shape == (_PROJECTION_ROWS, _LOCAL_HEADS)
        and a.stride() == b.stride() == (_BA_WIDTH, 1)
        and a.dtype == b.dtype == torch.bfloat16
        and a.device.type == "npu"
        and get_ascend_device_type() == AscendDeviceType.A3
        and bias is not None
        and log_alpha.numel() == bias.numel() == _LOCAL_HEADS
        and log_alpha.is_contiguous()
        and bias.is_contiguous()
        and log_alpha.dtype == torch.float32
        and bias.dtype in (torch.bfloat16, torch.float32)
        and indices.shape == has_state.shape == (1,)
        and indices.dtype in (torch.int32, torch.int64)
        and has_state.dtype == torch.bool
        and state.shape[1:] == (_LOCAL_HEADS, _HEAD_DIM, _HEAD_DIM)
        and state.shape[0] > 0
        and state[0].is_contiguous()
        and state.stride(0) >= _LOCAL_HEADS * _HEAD_DIM * _HEAD_DIM
        and state.dtype in (torch.bfloat16, torch.float32)
        and a.device
        == b.device
        == state.device
        == indices.device
        == has_state.device
        == log_alpha.device
        == bias.device
    ):
        return None
    g = torch.empty((1, *a.shape), dtype=torch.float32, device=a.device)
    beta = b.new_empty(g.shape)
    initial = state.new_empty((1, *state.shape[1:]))
    gate_blocks = _PROJECTION_ROWS // _GATE_ROWS
    state_blocks = initial.numel() // _STATE_TILE_SIZE
    _gdn_pcp_gate_state[(gate_blocks + state_blocks,)](
        log_alpha,
        a,
        b,
        bias,
        state,
        indices,
        has_state,
        g,
        beta,
        initial,
        state.stride(0),
        _BA_WIDTH,
        gate_blocks,
        _GATE_ROWS,
        _LOCAL_HEADS,
        _STATE_TILE_SIZE,
        _SOFTPLUS_THRESHOLD,
    )
    return g, beta, initial


def restore_gdn_input(x: torch.Tensor, indices: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Restore gathered PCP rows before both projections and zero invalid destinations."""
    n = indices.numel()
    if (
        n < _MIN_TILE_TOKENS
        or x.shape != (n, _INPUT_WIDTH)
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or indices.shape != (n,)
        or valid.shape != indices.shape
        or get_ascend_device_type() != AscendDeviceType.A3
    ):
        return pcp_index_mask(x, indices, valid)
    out = torch.empty_like(x)
    _restore_gdn_rows[(triton.cdiv(n, _TILE_ROWS),)](x, indices, valid, out, n, _INPUT_WIDTH, _TILE_ROWS)
    return out


@triton.jit(do_not_specialize=["num_rows"])
def _gdn_prefill_norm_scatter(
    x_ptr,
    z_ptr,
    weight_ptr,
    idx_ptr,
    valid_ptr,
    out_ptr,
    num_rows,
    eps,
    Z_STRIDE: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    live = tl.load(valid_ptr + rows, mask=rows < num_rows, other=0).to(tl.int1)
    src = tl.load(idx_ptr + rows, mask=rows < num_rows, other=0)
    cols = tl.arange(0, HEADS * DIM)
    x = tl.load(x_ptr + src[:, None] * (HEADS * DIM) + cols[None, :], mask=live[:, None], other=0.0).to(tl.float32)
    z = tl.load(z_ptr + src[:, None] * Z_STRIDE + cols[None, :], mask=live[:, None], other=0.0).to(tl.float32)
    weight = tl.load(weight_ptr + tl.arange(0, DIM)).to(tl.float32)
    # Keep each reduction within one head even when the tile spans multiple tokens.
    values = tl.reshape(x, (ROWS * HEADS, DIM))
    rstd = 1.0 / tl.sqrt(tl.sum(values * values, axis=1) / DIM + eps)
    y = tl.reshape(values * rstd[:, None] * weight[None, :], (ROWS, HEADS * DIM))
    y = tl.where(live[:, None], y * tl.sigmoid(z), 0.0)
    tl.store(out_ptr + rows[:, None] * (HEADS * DIM) + cols[None, :], y, mask=(rows < num_rows)[:, None])


def gdn_layer_norm_scatter_npu(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    indices: torch.Tensor,
    valid: torch.Tensor,
    *,
    activation: str = "swish",
    out: torch.Tensor | None = None,
    tile_prefill: bool = False,
) -> torch.Tensor:
    """Fused GDN gated RMSNorm and logical-to-PCP row permutation."""
    if x.ndim != 3 or z.ndim != 3:
        raise ValueError("GDN norm-scatter expects [tokens, heads, dim] inputs")
    if x.shape[1:] != z.shape[1:]:
        raise ValueError("GDN norm-scatter input and gate head shapes must match")
    if indices.ndim != 1 or valid.ndim != 1 or indices.shape != valid.shape:
        raise ValueError("GDN norm-scatter metadata must be equal-length vectors")
    if x.stride(-1) != 1 or z.stride(-1) != 1:
        raise ValueError("GDN norm-scatter feature dimensions must be contiguous")
    if weight.shape != (x.shape[-1],) or weight.stride(-1) != 1:
        raise ValueError("GDN norm-scatter weight must match the head dimension")
    output_shape = (indices.numel(), x.shape[1], x.shape[2])
    if out is None:
        out = torch.empty(output_shape, dtype=x.dtype, device=x.device)
    elif out.shape != output_shape or out.dtype != x.dtype or out.device != x.device or not out.is_contiguous():
        raise ValueError("GDN norm-scatter output must be contiguous and match the physical scatter shape")
    if out.numel() == 0:
        return out

    if (
        tile_prefill
        and indices.numel() >= _MIN_TILE_TOKENS
        and activation == "sigmoid"
        and x.dtype == z.dtype == torch.bfloat16
        and x.shape[1:] == (_LOCAL_HEADS, _HEAD_DIM)
        and x.is_contiguous()
        and z.stride(1) == _HEAD_DIM
        and get_ascend_device_type() == AscendDeviceType.A3
    ):
        n = indices.numel()
        _gdn_prefill_norm_scatter[(triton.cdiv(n, _TILE_ROWS),)](
            x, z, weight, indices, valid, out, n, eps, z.stride(0), _LOCAL_HEADS, _HEAD_DIM, _TILE_ROWS
        )
        return out

    grid = (indices.numel(),)
    _gdn_layer_norm_scatter_kernel[grid](
        x,
        out,
        weight,
        z,
        indices,
        valid,
        x.stride(0),
        x.stride(1),
        z.stride(0),
        z.stride(1),
        out.stride(0),
        out.stride(1),
        indices.numel(),
        eps,
        HEADS=x.shape[1],
        N=x.shape[2],
        BLOCK_H=triton.next_power_of_2(x.shape[1]),
        BLOCK_N=triton.next_power_of_2(x.shape[-1]),
        ACTIVATION=_activation_id(activation),
    )
    return out
