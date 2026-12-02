# SPDX-License-Identifier: Apache-2.0
"""Metadata-only eligibility; never launch then catch an error to fall back."""

import math

import torch

MAX_TOKENS = 8192
MAX_SEQUENCES = 128
HEAD_DIM = 128


def is_supported(q, k, v, g, beta, initial_state, scale, meta, *, is_a3, eager, post_norm=False, z=None, weight=None):
    if not is_a3 or not eager:
        return False, "requires_A3_eager"
    if q.device.type != "npu" or any(t.device != q.device for t in [k, v, g, beta, initial_state]):
        return False, "device"
    if any(t.dtype != torch.bfloat16 for t in [q, k, v, beta]) or g.dtype != torch.float32:
        return False, "input_dtype"
    if meta is None:
        return False, "metadata"
    cu = getattr(meta, "cu_seqlens_host", None)
    if not isinstance(cu, (tuple, list)) or len(cu) < 2:
        return False, "host_boundaries"
    if cu[0] != 0 or any(a > b for a, b in zip(cu, cu[1:])):
        return False, "invalid_boundaries"
    sequences, tokens = len(cu) - 1, int(cu[-1])
    if tokens > MAX_TOKENS or sequences > MAX_SEQUENCES:
        return False, "capacity"
    if not isinstance(scale, (int, float)) or not math.isclose(scale, HEAD_DIM**-0.5, rel_tol=1e-7):
        return False, "scale"
    key_heads = q.shape[-2]
    value_heads = v.shape[-2]
    if key_heads < 1 or value_heads != 3 * key_heads:
        return False, "head_relation"
    for tensor, heads, dimension in [
        (q, key_heads, HEAD_DIM),
        (k, key_heads, HEAD_DIM),
        (v, value_heads, HEAD_DIM),
        (g, value_heads, None),
        (beta, value_heads, None),
    ]:
        shape = tuple(tensor.shape)
        rank = 3 if dimension else 2
        if len(shape) == rank + 1 and shape[0] == 1:
            shape = shape[1:]
        expected = (tokens, heads, dimension) if dimension else (tokens, heads)
        if shape != expected:
            return False, "heads_or_shape"
        strides = tuple(tensor.stride())[-rank:]
        span = 1 + sum((n - 1) * stride for n, stride in zip(shape, strides))
        if any(stride <= 0 or stride >= 2**31 for stride in strides):
            return False, "stride"
        if dimension and strides[-1] != 1:
            return False, "last_stride"
        if tokens and not 0 < span < 2**31:
            return False, "span"
    if (
        initial_state.dtype not in (torch.float32, torch.bfloat16)
        or not initial_state.is_contiguous()
        or tuple(initial_state.shape) != (sequences, value_heads, HEAD_DIM, HEAD_DIM)
    ):
        return False, "state_contract"
    if post_norm:
        if z is None or weight is None or z.device != q.device or weight.device != q.device:
            return False, "norm_inputs"
        if z.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
            return False, "norm_dtype"
        shape = tuple(z.shape)
        if len(shape) == 4 and shape[0] == 1:
            shape = shape[1:]
        if shape != (tokens, value_heads, HEAD_DIM) or tuple(weight.shape) != (HEAD_DIM,) or not weight.is_contiguous():
            return False, "norm_shape"
    return True, "supported"
