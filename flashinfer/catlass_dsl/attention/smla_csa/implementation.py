"""Ascend950 CSA using the CATLASS DSL compiler."""

from flashinfer.operators.attention.smla_csa.operator import DIMS, DTYPES, OPERATOR
from flashinfer.operators.author_api import CatlassDslImplementation, DimRange, PythonKernel, Support
from flashinfer.runtime import KernelConstraints

from .runner import run


IMPLEMENTATION = CatlassDslImplementation(
    operator=OPERATOR,
    kernel_id="catlass_dsl/attention/smla_csa/Ascend950",
    target_soc="Ascend950",
    support=Support(
        dimensions={name: DimRange(value, value) for name, value in DIMS.items()},
        dtypes=("bfloat16", "int32"),
        soc_models=("Ascend950",),
        physical_layouts=("ND",),
        specializations=(("tensor_contract", ("supported",)),),
        contiguous=True,
    ),
    constraints=KernelConstraints(dtype_signatures=(DTYPES,)),
    source=PythonKernel(language="catlass_dsl"),
    runner=run,
)
