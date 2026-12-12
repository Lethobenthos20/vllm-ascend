# Fused GDN projection preparation

`fused_gdn_prepare` prepares the non-interleaved Qwen GDN projections in one
Triton kernel. It materializes the packed QKVZ prefix as dense QKV, splits the
packed BA projection into dense B and A tensors, and initializes the complete
GDN output buffer to zero. Z remains a view over the QKVZ projection.

Keeping the output initialization in the fused kernel preserves deterministic
padding rows during graph replay: the GDN core writes only
`num_actual_tokens`, while the following normalization consumes the full graph
buffer.

The operator is a bit-exact data-movement operation. Tests cover empty, decode,
and larger token counts with FP16 and BF16 inputs.

## PCP row order

For a single aligned Qwen4Exp prefill, the two token-wise projections can
consume rank-ordered rows from AllGather. The optional `restore_idx` argument
maps logical rows to packed rows. It must be a contiguous, unpadded permutation
of the token axis on the projection device, stored as int32 or int64.
Both preparation kernels read QKV, B and A at `restore_idx[t]` and write
logical row `t`. The causal convolution and recurrence see request order.

Z aliases the packed projection and keeps its physical row order. For
physical output row `p`, the paired `gdn_layer_norm_scatter_npu` call with
`z_in_scatter_order=True` reads `x[scatter_idx[p]]` and `z[p]`.
The inverse maps satisfy `restore_idx[scatter_idx[p]] == p`. Without
`restore_idx`, both inputs to normalization use logical rows. The output
layout and the ReduceScatter destinations are identical in either case.

## Validation

The operator test compares both preparation tiles and both gate activations
with explicit restoration, including an incomplete final tile. On Ascend run

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_gdn_prepare.py
```
