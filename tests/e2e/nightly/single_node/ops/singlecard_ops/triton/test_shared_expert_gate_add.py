# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from vllm_ascend.ops.triton.qwen4_exp.moe_gate_add import shared_expert_gate_add, shared_expert_gate_add_shard


@pytest.mark.parametrize("rows,width", [(0, 2560), (1, 128), (32, 2560), (1792, 2560), (2048, 2560), (7, 129)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_shared_expert_gate_add(rows, width, dtype):
    # Unequal row strides catch accidental assumptions about packed inputs.
    shared = torch.randn(rows, width + 16, device="npu", dtype=dtype)[:, :width]
    routed = torch.randn(rows, width + 32, device="npu", dtype=dtype)[:, :width]
    gate = torch.randn(rows, 3, device="npu", dtype=dtype)[:, 1:2]
    expected = torch.sigmoid(gate) * shared + routed
    actual = shared_expert_gate_add(shared, gate, routed)
    tolerance = 1e-5 if dtype == torch.float32 else 2e-3 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize(
    "tp_size,rows,width", [(2, 1, 128), (4, 1, 128), (2, 7, 2560), (4, 127, 2560), (2, 128, 2560), (4, 128, 10240)]
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@torch.inference_mode()
def test_shared_expert_gate_add_shard_before_gather(tp_size, rows, width, dtype):
    local_rows = (rows + tp_size - 1) // tp_size
    shared = torch.randn(local_rows * tp_size, width + 16, device="npu", dtype=dtype)[:, :width]
    routed = torch.randn(rows, width + 32, device="npu", dtype=dtype)[:, :width]
    gate = torch.randn(local_rows * tp_size, 3, device="npu", dtype=dtype)[:, 1:2]
    shards = []
    for rank in range(tp_size):
        offset = rank * local_rows
        shards.append(
            shared_expert_gate_add_shard(
                shared[offset : offset + local_rows], gate[offset : offset + local_rows], routed, offset
            )
        )
    actual = torch.cat(shards)[:rows]
    expected = torch.sigmoid(gate[:rows]) * shared[:rows] + routed
    tolerance = 1e-5 if dtype == torch.float32 else 2e-3 if dtype == torch.float16 else 2e-2
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
