"""Execute the two-stage CSA schedule on the caller's NPU device."""

from flashinfer import config


def run(q, ori_kv, cmp_kv, cmp_sparse_indices, cmp_topk_length,
        q_rope, ori_kv_rope, cmp_kv_rope, out, *, softmax_scale):
    import torch

    if config.jit_disabled():
        raise RuntimeError("CATLASS DSL requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
    try:
        from ._csa import run_rope_16k_topk
    except ModuleNotFoundError as error:
        if error.name != "catlass":
            raise
        raise RuntimeError("SMLA CSA requires the ascend-catlass-dsl runtime") from error

    with torch.npu.device(q.device):
        ropes = tuple(t.view(-1, t.shape[-2], 64) for t in (q_rope, ori_kv_rope, cmp_kv_rope))
        rows = q.shape[1]
        offsets = torch.tensor(((0, 0, 0), (rows, rows, rows)), device=q.device, dtype=torch.int32)
        run_rope_16k_topk(
            q, ori_kv, cmp_kv, ropes, cmp_sparse_indices.view(rows, 2048), offsets,
            cmp_topk_length.view(rows), softmax_scale, out,
        )
