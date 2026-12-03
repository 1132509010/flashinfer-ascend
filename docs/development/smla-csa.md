# SMLA CSA

`flashinfer.smla_csa` implements compressed sparse MLA with a right-aligned
128-token original-KV window and explicit per-query CMP lengths. This
operator supports BF16 BSND or TND inputs on Ascend910B and Ascend950, with
B=1–20 and Q=KV=16384 per sequence,
64 query heads, one KV head, 512 dimensions per head, and separate 64-dimensional
RoPE. The CMP index capacity is 2048. The call returns `(out, lse)`.

BSND stores batch and sequence as separate dimensions. TND concatenates the
equal-length sequences along the leading token dimension. Each 16384-token segment
has its own causal position and local CMP index space. FlashInfer selects the
CANN backend on Ascend910B and the CATLASS DSL backend on Ascend950.

Pass the original INT32 CMP indices and INT32 lengths on the same device as
the Q and KV tensors. No separate preparation or metadata call is required.
The caller supplies valid causal indices in each active
prefix. Repeated indices remain active entries. The launch infers layout and
batch from the tensor shapes. Optional contiguous FP32 `sinks[64]` contribute
one logit per query head to the softmax denominator. With
`return_softmax_lse=True`, FP32 LSE is `[B, 1, 16384, 64]` for BSND or
`[1, B * 16384, 64]` for TND. The default LSE is an empty FP32 tensor.

```python
out, lse = flashinfer.smla_csa(
    q, ori_kv, cmp_kv, cmp_sparse_indices, cmp_topk_length,
    q_rope, ori_kv_rope, cmp_kv_rope,
    sinks=sinks, return_softmax_lse=True,
)
```

Build the optional Ascend950 single-operator wheel with
`python tools/build_smla_csa_wheel.py --output-dir dist`. Install it alongside
a FlashInfer installation from this repository and the matching CATLASS DSL
runtime. The single-operator wheel exposes `from flashinfer_smla_csa import smla_csa`
with the same tensor arguments. The backend compiles on the target device during
the first call and uses FlashInfer's CATLASS DSL launcher.
