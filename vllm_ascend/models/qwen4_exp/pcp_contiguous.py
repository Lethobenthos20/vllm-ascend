# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Change token ownership at the boundaries of consecutive Qwen4Exp GDN layers."""

import torch
import torch.distributed as dist
from vllm.forward_context import get_forward_context

from vllm_ascend.ops.head_parallel import get_head_parallel_group
from vllm_ascend.ops.recurrent_pcp import can_use_contiguous_pcp_rows

# One balanced request uses four chunks. DualChunkSwap and then TP SP assign
# [A, D, B, C] in (PCP, TP) rank order. The two permutations describe where each
# rank sends its shard to switch between this order and [A, B, C, D].
_TO_CONTIGUOUS = (0, 3, 1, 2)
_TO_DUAL_CHUNK = (0, 2, 3, 1)
_HC_KWARGS = ("hidden_states", "prev_block_output", "prev_injection")


def _exchange_hc(state, *, to_contiguous: bool):
    group = get_head_parallel_group()
    rank = group.rank_in_group
    send_ranks, recv_ranks = (_TO_CONTIGUOUS, _TO_DUAL_CHUNK) if to_contiguous else (_TO_DUAL_CHUNK, _TO_CONTIGUOUS)
    # Ordering by element size keeps each byte slice aligned for its dtype view.
    fields = sorted(
        (index for index, value in enumerate(state) if value is not None),
        key=lambda index: state[index].element_size(),
        reverse=True,
    )
    # Use a flat byte view to send the pending HC tuple together, preserving
    # the dtype of each field and keeping the resulting tensor views contiguous.
    buffers = [state[index].contiguous().view(torch.uint8).flatten() for index in fields]
    send = torch.cat(buffers) if len(buffers) > 1 else buffers[0]
    recv = torch.empty_like(send)
    send_splits = [0] * group.world_size
    recv_splits = [0] * group.world_size
    send_splits[send_ranks[rank]] = send.numel()
    recv_splits[recv_ranks[rank]] = recv.numel()
    dist.all_to_all_single(
        recv,
        send,
        output_split_sizes=recv_splits,
        input_split_sizes=send_splits,
        group=group.device_group,
    )
    result = [None] * len(state)
    for index, chunk in zip(fields, recv.split([buf.numel() for buf in buffers]), strict=True):
        result[index] = chunk.view(state[index].dtype).view(state[index].shape)
    return tuple(result)


def _uses_contiguous_rows(layer):
    metadata = (get_forward_context().attn_metadata or {}).get(layer.linear_attn.prefix)
    return can_use_contiguous_pcp_rows(metadata)


def _enter_contiguous_rows(layer, args, kwargs):
    if _uses_contiguous_rows(layer):
        state = tuple(kwargs[key] for key in _HC_KWARGS)
        kwargs.update(zip(_HC_KWARGS, _exchange_hc(state, to_contiguous=True), strict=True))
        return args, kwargs
    return None


def _leave_contiguous_rows(layer, args, output):
    if _uses_contiguous_rows(layer):
        return _exchange_hc(output, to_contiguous=False)
    return None


def configure_contiguous_pcp_rows(layers, deepstack_layers: int) -> None:
    """Install boundary hooks only on eligible GDN runs on this PP stage."""
    run = []
    for layer in [*layers, None]:
        if (
            layer is not None
            and hasattr(layer, "linear_attn")
            and layer.ple is None
            and layer.layer_idx >= deepstack_layers
            and layer.use_hc_sequence_parallel
            and layer.use_sequence_parallel
        ):
            run.append(layer)
            continue

        if len(run) >= 3:
            for recurrent_layer in run:
                recurrent_layer.linear_attn.use_contiguous_pcp_rows = True
            run[0].register_forward_pre_hook(_enter_contiguous_rows, with_kwargs=True)
            run[-1].register_forward_hook(_leave_contiguous_rows)
        run.clear()
