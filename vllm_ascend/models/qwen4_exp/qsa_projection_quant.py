# SPDX-License-Identifier: Apache-2.0

"""Call-local sharing of compatible INT8 or MXFP8 QSA activation quantization."""

import torch

from vllm_ascend.ops.linear import AscendQKVParallelLinear, AscendReplicatedLinear
from vllm_ascend.ops.linear_op import CustomReplicatedOp
from vllm_ascend.quantization.method_adapters import AscendLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import AscendW8A8DynamicLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DynamicLinearMethod
from vllm_ascend.quantization.prepared_linear_input import PreparedLinearInput


def can_reuse_qsa_dynamic_quant(main, side) -> bool:
    # These wrappers pass the activation through to the quantization
    # scheme without partitioning, gathering, or changing streams.
    if (
        type(main) is not AscendQKVParallelLinear
        or type(side) is not AscendReplicatedLinear
        or main.custom_op is not None
        or (side.custom_op is not None and type(side.custom_op) is not CustomReplicatedOp)
        or main.gather_output
        or not main.return_bias
        or not side.return_bias
        or main.bias is not None
        or side.bias is not None
    ):
        return False
    adapters = (main.quant_method, side.quant_method)
    if any(type(adapter) is not AscendLinearMethod for adapter in adapters):
        return False
    schemes = tuple(adapter.quant_method for adapter in adapters)
    if all(type(scheme) is AscendW8A8DynamicLinearMethod for scheme in schemes):
        return all(scheme.act_quant_type == torch.int8 for scheme in schemes)
    if not all(type(scheme) is AscendW8A8MXFP8DynamicLinearMethod for scheme in schemes):
        return False
    # A padded input or a different microscale algorithm would quantize a
    # different activation. Never reuse those packets across projections.
    if any(tuple(vars(layer).get("mxfp8_tp_padding", (0, 0))) != (0, 0) for layer in (main, side)):
        return False
    return (
        schemes[0].group_size == schemes[1].group_size
        and schemes[0].dynamic_mx_quant_scale_alg == schemes[1].dynamic_mx_quant_scale_alg
    )


def can_fuse_qsa_qkv_indexer_projection(main, side) -> bool:
    """Keep PR17's widened weight layout limited to its validated INT8 ABI.

    MXFP8 may reuse an activation packet but retains separate projections;
    sharing activation quantization does not prove stacked weight compatibility.
    """
    return (
        can_reuse_qsa_dynamic_quant(main, side)
        and type(main.quant_method.quant_method) is AscendW8A8DynamicLinearMethod
    )


def can_share_qsa_quant_input(hidden_states: torch.Tensor) -> bool:
    return (
        hidden_states.ndim == 2
        and hidden_states.numel() > 0
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.is_contiguous()
    )


def can_fuse_qsa_separate_projection_prepare(main, side) -> bool:
    """Keep the validated INT8 packed path; fuse MXFP post-projection work."""
    return (
        can_reuse_qsa_dynamic_quant(main, side)
        and type(main.quant_method.quant_method) is AscendW8A8MXFP8DynamicLinearMethod
    )


def prepare_qsa_dynamic_quant(main: AscendQKVParallelLinear, hidden_states: torch.Tensor) -> PreparedLinearInput:
    scheme = main.quant_method.quant_method
    prepared = scheme.prepare_input_for_overlap(main, hidden_states)
    assert prepared is not None
    return prepared


def qsa_dynamic_quant_prefix(prepared: PreparedLinearInput, rows: int) -> PreparedLinearInput:
    assert prepared.scale is not None
    return PreparedLinearInput(prepared.quantized[:rows], prepared.scale[:rows], prepared.output_dtype)
