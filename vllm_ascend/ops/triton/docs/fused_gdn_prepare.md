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

On eligible Qwen4Exp PCP prefill batches, `in_proj_qkvz` consumes rank-ordered
AllGather rows while the BA stream restores `in_proj_ba`'s input to request
order. Passing `restore_idx` to `fused_gdn_prepare` restores QKV during
unpacking while keeping `Z` in rank order; the paired
`gdn_layer_norm_scatter_npu(..., z_in_scatter_order=True)` reads `x[scatter_idx[p]]`
and `z[p]` and zeros invalid rows via the scatter mask. When `restore_idx` is
`None`, both kernels use logical row order.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_gdn_prepare.py
```
