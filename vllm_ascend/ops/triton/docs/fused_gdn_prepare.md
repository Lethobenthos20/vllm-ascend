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

For an eligible Qwen4Exp prefill batch, QKVZ consumes rank-ordered rows
from AllGather. The existing BA stream restores the same input to request
order before projecting B and A. This lets the restore overlap with QKVZ.
Moving a token to a different row of the narrow BF16 BA matrix multiply
can change its rounded result, even if the output row is moved back.

The optional `restore_idx` argument
maps logical rows to packed rows. It is a contiguous int32 or int64 vector
on the projection device with one entry per gathered row. Its live prefix
maps all requests to their physical rows. The metadata builder fills the
unused suffix with index zero, and the GDN core slices QKV, B and A to
`num_actual_tokens` before convolution.
Both preparation kernels read QKV at `restore_idx[t]` and BA at `t` to
write logical row `t`. The causal convolution and recurrence see request order.

Z aliases the packed projection and keeps its physical row order. For
physical output row `p`, the paired `gdn_layer_norm_scatter_npu` call with
`z_in_scatter_order=True` reads `x[scatter_idx[p]]` and `z[p]`.
For valid rows, `restore_idx[scatter_idx[p]] == p`. A PCP rank may have
padding before another rank's live rows, so Z must retain the full gathered
extent. The scatter mask zeros invalid rows. When ReduceScatter requires
extra TP padding beyond this extent, GDN uses the original gather and
restore path. Without `restore_idx`, both normalization inputs use logical
rows. The output layout and ReduceScatter destinations are identical in
either case.

## Validation

The operator test compares both preparation tiles and both gate activations
with explicit restoration, including an incomplete final tile and gaps
between PCP ranks. On Ascend run

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_gdn_prepare.py
```
