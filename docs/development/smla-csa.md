# SMLA CSA with CATLASS DSL

`flashinfer.smla_csa` implements compressed sparse MLA with a right-aligned
128-token original-KV window and explicit per-query CMP lengths. This
implementation targets Ascend950 with BF16 BSND inputs and fixed B=1, Q=KV=16384,
64 query heads, one KV head, 512 dimensions per head, and separate 64-dimensional
RoPE. The CMP index capacity is 2048. The call returns the attention output.

Pass the original INT32 CMP indices and INT32 lengths on the same device as
the Q and KV tensors. The caller supplies valid causal indices in each active
prefix. Repeated indices remain active entries. The launch takes layout and
shape information from the tensors and uses no caller-prepared schedule.

```python
out = flashinfer.smla_csa(
    q, ori_kv, cmp_kv, cmp_sparse_indices, cmp_topk_length,
    q_rope, ori_kv_rope, cmp_kv_rope,
    backend="catlass_dsl",
)
```

Build the single-operator wheel with
`python tools/build_smla_csa_wheel.py --output-dir dist`. Install it alongside
a FlashInfer installation from this repository and the matching CATLASS DSL
runtime. The single-operator wheel exposes `from flashinfer_smla_csa import smla_csa`
with the same tensor arguments. The backend compiles on the target device during
the first call and uses FlashInfer's CATLASS DSL launcher.
