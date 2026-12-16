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

## Direct PCP projection

### Description

For a single unpadded Qwen4Exp prefill, `gdn_pcp_projection` computes
`linear(gathered[indices], weight)` directly in logical row order. Both QKVZ
and BA read the same rank-major AllGather output. Neither branch writes an
intermediate restored input. At 3840 rows this avoids materializing 15 MiB
per GDN layer and rank.

### Parameters

| Parameter | Direction | Meaning | Type | Layout |
| --- | --- | --- | --- | --- |
| `x` | Input | Gathered hidden states | BF16 | Dense [3840, 2048] |
| `weight` | Input | QKVZ or BA weight | BF16 | Dense [3072, 2048] or [16, 2048] |
| `indices` | Input | Logical to physical row mapping | int64 | Contiguous [3840] |
| `split_qkvz` | Input | Separate QKV and Z outputs for the QKVZ projection, default false | bool | Scalar |
| Return value | Output | Fresh logical projection | BF16 | Dense [3840, 3072] or [3840, 16], or a pair of contiguous views [3840, 2048] and [3840, 8, 128] |

### Constraints

The direct path requires Ascend A3, PCP2, TP2, eager execution and dense
unquantized projections without bias, output gathering or LoRA. The metadata
builder checks the unpadded single-request layout. PCP partitions this
request into four contiguous chunks of 960 rows. Each logical chunk must
map to consecutive physical rows. The kernel reads the real start index
of each tile on device. It does not accept arbitrary row permutations.
The caller checks both projections together before launching either.

Other row counts, including the 640 and 384 row tails, retain explicit
restoration and native projections. A3 PCP2 × TP2 workers warm the ATB
cache operation directly to avoid leaving FP32 atomic accumulation enabled
after an accumulating GEMM. The projection assumes ordinary overwrite stores.

### Origin and differences

This model-specific Triton kernel replaces the indexed copy and two native
linear calls on the eligible layout. The QKVZ tile is 240 × 128 × 256 and
the BA tile is 64 × 16 × 512 (M × N × K). Both M dimensions divide the
chunk length. Accumulation uses FP32, with a single BF16 conversion at
writeback. Each production projection uses one fixed specialization. Index values are
runtime data. With eager execution the first call can incur JIT compilation.

With `split_qkvz=True`, each 128-column tile writes entirely into QKV or
Z. The views share one allocation and occupy disjoint regions. The
norm-scatter path consumes both directly, avoiding a 15 MiB QKV copy.
The unused scratch output is left uninitialized on this unpadded path.
The packed and graph paths still initialize their padding.

### Gates and initial state

`try_gdn_pcp_gate_state(log_alpha, a, b, bias, state, indices, has_state)`
serves the same unpadded A3 prefill path with the FLA backend using
sigmoid beta. A and B are BF16 [3840, 8] views with row stride 16.
The eight-element log scale is FP32. Bias and state are BF16 or FP32.
The cache contains dense [8, 128, 128] rows with optional padding between
rows. One int32 or int64 index selects the initial state. A false boolean
flag returns a zero state without reading the index or cache.

The kernel assigns distinct programs to gating and state reads. It returns
fresh [1, 3840, 8] FP32 gates and BF16 beta, and a [1, 8, 128, 128]
initial state in the cache dtype. It never mutates inputs. Unsupported
layouts return `None` for the original gating and gather path. State
values and indices are runtime data. Distinct dtypes can cause additional
JIT compilation. `test_gdn_pcp_gate_state` checks both state dtypes,
padded cache strides, valid and absent states, and fallback layouts.

### Test cases

`test_gdn_pcp_projection` compares BF16 bits against indexed input followed
by native linear. The dispatch tests check that both projections use the
same path, including fallback for unsupported weights and batch layouts.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_fused_gdn_prepare.py
pytest -q tests/ut/models/qwen4_exp/test_pcp_contiguous.py tests/ut/worker/test_worker_v1.py
```

## Tiled PCP prefill

On A3, eligible BF16 prefill batches with at least 128 physical rows use
eight-row tiles for unpacking and normalization. When a separate input
restore is needed, `restore_gdn_input` takes contiguous gathered rows of width
2048, logical-to-physical indices and a validity mask. It returns a new
tensor in logical order with zero padding. Both projections use the same
restored rows so their GEMM row numbers are preserved. With
`tile_prefill=True`, `fused_gdn_prepare` also uses the existing eight-row
unpack kernel for a QKV width of 2048 and eight 128-wide value heads.
Z stays in logical order, so slicing its live prefix is safe even when the
physical PCP layout contains gaps.

`gdn_layer_norm_scatter_npu` accepts `tile_prefill=True` for the inverse
permutation with sigmoid gating, eight contiguous heads and a head dimension
of 128. Z may be a view with a larger token stride. Each RMS reduction stays
within one head. Invalid destinations are zeroed, including the final partial
tile. The optional contiguous output buffer is overwritten. Other layouts
use the existing kernels. Token counts are runtime arguments.

`test_pcp_gdn_logical_order` checks restoration against indexed rows and
compares the gated output bit for bit with the single-row implementation.
