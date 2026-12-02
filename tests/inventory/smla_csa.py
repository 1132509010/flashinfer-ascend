"""Reviewed limits of the Ascend950 CSA implementation."""

from flashinfer.runtime import CapabilityCase, CapabilitySpec, InferenceSpec, InputSignature
from tests.inventory import ReviewedKernel, shape_ranges


SHAPES = (
    ("B", "S", "H", "D"), ("B", "S", "G", "D"), ("B", "S", "G", "D"),
    ("B", "S", "G", "K"), ("B", "S", "G"), ("B", "S", "H", "R"),
    ("B", "S", "G", "R"), ("B", "S", "G", "R"), ("B", "S", "H", "D"),
)
DIMS = dict(B=1, S=16384, H=64, G=1, D=512, K=2048, R=64)
KERNELS = (
    ReviewedKernel(
        "catlass_dsl/attention/smla_csa/Ascend950",
        CapabilitySpec(
            op="attention.smla_csa",
            dtypes=("bfloat16", "int32"),
            soc_models=("Ascend950",),
            physical_layouts=("ND",),
            specializations=(("tensor_contract", ("supported",)),),
            shape_ranges=shape_ranges(SHAPES, {dim: (size, size) for dim, size in DIMS.items()}),
            cases=(CapabilityCase(
                name="bf16_causal", compute_dtypes=("bfloat16",),
                accumulator_dtypes=("float32",), causal_values=(True,),
            ),),
        ),
        backend="catlass_dsl",
        source=("catlass_dsl", "Ascend950"),
        smoke_signature=InputSignature(
            "attention.smla_csa",
            dtypes=("bfloat16",) * 3 + ("int32",) * 2 + ("bfloat16",) * 4,
            shapes=tuple(tuple(DIMS[dim] for dim in dims) for dims in SHAPES),
            physical_layouts=("ND",) * 9,
            specializations=(("tensor_contract", "supported"),),
            inference=InferenceSpec(compute_dtype="bfloat16", accumulator_dtype="float32", causal=True),
        ),
    ),
)
