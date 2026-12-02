# Shared expert gate and add

Computes `sigmoid(gate) * shared + routed` in one kernel. The sigmoid and
product are rounded to their original tensor dtype before the next operation,
preserving the eager intermediate rounding. FP contraction is disabled.

Inputs are same-device, same-dtype FP16/BF16/FP32 tensors. Shared and routed
have shape `[tokens, hidden]` with contiguous features; their token strides
may differ. Gate has shape `[tokens, 1]`, including strided views. Output is
a newly allocated contiguous tensor. Inputs are not mutated.

The intended caller is Qwen shared-expert finalization after all required
reductions and output transforms. Gate application must not move across a
reduction unless the token ownership and reduction semantics permit it.
The MoE runner integrates this path for sequence-parallel tokens with
replicated shared-expert weights, unit routed scaling, no routed output
transform or hidden padding, and no superkernel. The shared stream waits for
the routed tensor before reading it. Other layouts retain their existing
gate, communication and addition order. Model validation and NPU performance
validation are pending.

The grid partitions tokens and 1024-element feature tiles. The hidden size
and strides are runtime scalar arguments. Dtype and compiler scalar alignment
classes can create specializations. No warmup registration is added yet.

Correctness reference and test:
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_shared_expert_gate_add.py`.

Run on NPU with `pytest -q` and the test path above. No performance result
is claimed until matched single-operator and model profiling is collected.


## Replicated shared-expert token shards

`shared_expert_gate_add_shard(shared, gate, routed, routed_row_offset)` accepts
complete shared-expert values for a contiguous token shard and the complete,
already-reduced routed tensor. The output shard is gathered with the existing
TP all-gather; padding rows are trimmed by the original finalizer. Routed loads
past the live row count are masked. This interface never accepts TP-partial
shared weights or unreduced routed outputs.

The runner enables this path only for `SHARED_EXPERT_DATA_PARALLEL_ONLY`.
MC2, ALLTOALL and FUSED_MC2 already reduce routed output. ALLGATHER without SP
moves the original routed TP reduction inside the opaque forward entry, before
joining token shards. The outer graph skips a second reduction. Fusion policy
is static across communication modes, avoiding a graph specialization that
could accidentally omit shared output when a later step changes mode. Routed transforms, scaling and hidden
padding retain the existing fusion guards. Existing SP+SEDP and TP1 paths are
unchanged. Stream readiness is joined only after gate projection, before the
first routed tensor read.

`routed_rows` and `routed_row_offset` are runtime scalar arguments marked
`do_not_specialize`; they do not introduce a new Triton variant per batch or TP
rank. The existing row/feature tile selection and dtype specializations remain.

Tests: `test_shared_expert_gate_add_shard_before_gather` covers TP2/TP4 token
partitioning, odd row counts, masked final shards, independent row strides,
BF16/FP32 and 128/2560/10240 features. CPU runner tests cover every communication
mode, reduction guard and rejected weight-sharded layouts. Operator timing and
end-to-end profiling evidence are recorded separately in the experiment report.


### A5 rollout boundary

Only A5 enables the new replicated-token-shard runner policy. A2/A3 keep their
previous runner decision, and the original non-shard kernels and public wrapper
remain byte-for-byte as before this experiment. Dedicated `_shard_` kernels
serve the A5 path; they do not alter existing SP/TP1 generated kernels. CPU tests
cover A2/A3/A5 policy decisions across all communication modes. A5 numerical
coverage includes FP16, BF16 and FP32; A2/A3 hardware is not claimed as tested.
