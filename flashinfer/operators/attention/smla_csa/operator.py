"""Compressed sparse MLA with a local original-KV window."""

import math

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec


OP = "attention.smla_csa"
SEQ_LEN = 16384
TOKEN_SHAPES = ((64, 512), (1, 512), (1, 512), (1, 2048),
                (1,), (64, 64), (1, 64), (1, 64))
INPUTS = (
    "q", "ori_kv", "cmp_kv", "cmp_sparse_indices", "cmp_topk_length",
    "q_rope", "ori_kv_rope", "cmp_kv_rope",
)
INPUT_DTYPES = ("bfloat16",) * 3 + ("int32",) * 2 + ("bfloat16",) * 3
DTYPE_SIGNATURES = tuple(INPUT_DTYPES + (sink, "bfloat16", "float32")
                         for sink in ("none", "float32"))


def infer(arguments, layouts):
    inputs = tuple(arguments[name] for name in INPUTS)
    q = inputs[0]
    if q.ndim == 4:
        batch, rows = q.shape[:2]
        if rows != SEQ_LEN:
            raise ValueError("BSND requires 16384 tokens per sequence")
        prefix = (batch, rows)
    elif q.ndim == 3:
        batch, remainder = divmod(q.shape[0], SEQ_LEN)
        if remainder:
            raise ValueError("TND requires concatenated sequences of 16384 tokens")
        prefix = (q.shape[0],)
    else:
        raise ValueError("SMLA CSA requires BSND or TND query layout")
    if not 1 <= batch <= 20:
        raise ValueError("SMLA CSA requires batch size in [1, 20]")
    for name, tensor, dimensions, dtype in zip(INPUTS, inputs, TOKEN_SHAPES, INPUT_DTYPES):
        shape = prefix + dimensions
        if tuple(tensor.shape) != shape or str(tensor.dtype).removeprefix("torch.") != dtype:
            raise ValueError(f"{name} requires contiguous {dtype} with shape {shape}")
        if tensor.device != q.device or not tensor.is_contiguous():
            raise ValueError(f"{name} requires contiguous storage on the query device")
    if layouts is not None and any(layout != "ND" for layout in layouts.values()):
        raise ValueError("SMLA CSA requires contiguous ND storage")
    sinks = arguments["sinks"]
    if sinks is not None and (
        tuple(sinks.shape) != (64,) or str(sinks.dtype).removeprefix("torch.") != "float32"
        or sinks.device != q.device or not sinks.is_contiguous()
    ):
        raise ValueError("sinks requires contiguous float32 [64] on the query device")
    mode, ratio, scale = (arguments[name] for name in ("cmp_mask_mode", "cmp_ratio", "softmax_scale"))
    if mode != 3 or ratio != 1:
        raise ValueError("SMLA CSA requires cmp_mask_mode=3 and cmp_ratio=1")
    if not math.isfinite(scale) or abs(scale) > 3.4028234663852886e38:
        raise ValueError("softmax_scale must be finite and representable as float32")
    want_lse = arguments["return_softmax_lse"]
    lse_shape = ((batch, 1, SEQ_LEN, 64) if q.ndim == 4 else (1, q.shape[0], 64)) if want_lse else (0,)
    return Invocation(
        (*inputs, sinks),
        (OutputSpec(tuple(q.shape), "bfloat16", q.device), OutputSpec(lse_shape, "float32", q.device)),
        {"softmax_scale": scale, "return_softmax_lse": want_lse},
        InferenceSpec(compute_dtype="bfloat16", accumulator_dtype="float32", causal=True,
                      auxiliary_outputs=("softmax_lse",) if want_lse else ()),
    )


OPERATOR = OperatorDefinition(
    name="smla_csa", domain="attention", op=OP,
    schema=(
        "(Tensor q, Tensor ori_kv, Tensor cmp_kv, Tensor cmp_sparse_indices, Tensor cmp_topk_length, "
        "Tensor q_rope, Tensor ori_kv_rope, Tensor cmp_kv_rope, *, int cmp_mask_mode=3, "
        "int cmp_ratio=1, float softmax_scale=0.041666666666666664, "
        "Tensor? sinks=None, bool return_softmax_lse=False) -> (Tensor, Tensor)"
    ),
    output_names=("attention_out", "softmax_lse"), infer=infer,
    description="16K-per-sequence BF16 BSND/TND compressed sparse MLA with optional sinks and LSE.",
)
