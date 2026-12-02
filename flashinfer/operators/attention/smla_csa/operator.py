"""Single-sequence compressed sparse MLA with a local original-KV window."""

import math

from flashinfer.operators import Invocation, OperatorDefinition, OutputSpec
from flashinfer.runtime import InferenceSpec


OP = "attention.smla_csa"
SHAPES = (
    ("B", "S", "H", "D"),
    ("B", "S", "G", "D"),
    ("B", "S", "G", "D"),
    ("B", "S", "G", "K"),
    ("B", "S", "G"),
    ("B", "S", "H", "R"),
    ("B", "S", "G", "R"),
    ("B", "S", "G", "R"),
    ("B", "S", "H", "D"),
)
INPUTS = (
    "q", "ori_kv", "cmp_kv", "cmp_sparse_indices", "cmp_topk_length",
    "q_rope", "ori_kv_rope", "cmp_kv_rope",
)
DIMS = dict(B=1, S=16384, H=64, G=1, D=512, K=2048, R=64)
DTYPES = ("bfloat16",) * 3 + ("int32",) * 2 + ("bfloat16",) * 4


def infer(arguments, layouts):
    inputs = tuple(arguments[name] for name in INPUTS)
    q = inputs[0]
    for name, tensor, dimensions, dtype in zip(INPUTS, inputs, SHAPES, DTYPES):
        shape = tuple(DIMS[dim] for dim in dimensions)
        if tuple(tensor.shape) != shape or str(tensor.dtype).removeprefix("torch.") != dtype:
            raise ValueError(f"{name} requires contiguous {dtype} with shape {shape}")
        if tensor.device != q.device or not tensor.is_contiguous():
            raise ValueError(f"{name} requires contiguous storage on the query device")
    if layouts is not None and any(layout != "ND" for layout in layouts.values()):
        raise ValueError("SMLA CSA requires contiguous ND storage")
    mode, ratio, scale = (arguments[name] for name in ("cmp_mask_mode", "cmp_ratio", "softmax_scale"))
    if mode != 3 or ratio != 1:
        raise ValueError("SMLA CSA requires cmp_mask_mode=3 and cmp_ratio=1")
    if not math.isfinite(scale) or abs(scale) > 3.4028234663852886e38:
        raise ValueError("softmax_scale must be finite and representable as float32")
    return Invocation(
        inputs, (OutputSpec(tuple(q.shape), "bfloat16", q.device),),
        {"softmax_scale": scale},
        InferenceSpec(compute_dtype="bfloat16", accumulator_dtype="float32", causal=True),
    )


OPERATOR = OperatorDefinition(
    name="smla_csa", domain="attention", op=OP,
    schema=(
        "(Tensor q, Tensor ori_kv, Tensor cmp_kv, Tensor cmp_sparse_indices, Tensor cmp_topk_length, "
        "Tensor q_rope, Tensor ori_kv_rope, Tensor cmp_kv_rope, *, int cmp_mask_mode=3, "
        "int cmp_ratio=1, float softmax_scale=0.041666666666666664) -> Tensor"
    ),
    output_names=("attention_out",), tensor_shapes=SHAPES, infer=infer,
    description="16K BF16 BSND compressed sparse MLA with a 128-token ORI window and separate RoPE.",
)
