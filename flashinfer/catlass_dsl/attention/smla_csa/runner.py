"""Execute the two-stage CSA schedule on the caller's NPU device."""

from flashinfer import config


def run(q, ori_kv, cmp_kv, cmp_sparse_indices, cmp_topk_length,
        q_rope, ori_kv_rope, cmp_kv_rope, sinks, *tail, softmax_scale, return_softmax_lse):
    import torch

    *boundaries, out, lse = tail
    if config.jit_disabled():
        raise RuntimeError("CATLASS DSL requires JIT (FLASHINFER_NPU_JIT_DISABLE=1)")
    try:
        from ._csa import build_schedule, run_rope_16k_topk, run_rope_varlen
    except ModuleNotFoundError as error:
        if error.name != "catlass":
            raise
        raise RuntimeError("SMLA CSA requires the ascend-catlass-dsl runtime") from error

    with torch.npu.device(q.device):
        if boundaries:
            run_rope_varlen(
                q, ori_kv, cmp_kv, (q_rope, ori_kv_rope, cmp_kv_rope),
                cmp_sparse_indices, boundaries, cmp_topk_length, sinks,
                softmax_scale, out, lse if return_softmax_lse else None,
            )
            return
        rows = 16384
        q = q.view(-1, rows, 64, 512)
        ori_kv, cmp_kv = (t.view(-1, rows, 1, 512) for t in (ori_kv, cmp_kv))
        ropes = tuple(t.view(-1, rows, t.shape[-2], 64) for t in (q_rope, ori_kv_rope, cmp_kv_rope))
        indices = cmp_sparse_indices.view(-1, rows, 2048)
        lengths = cmp_topk_length.view(-1, rows)
        out = out.view_as(q)
        stats = lse.view(-1, rows, 64) if return_softmax_lse else None
        offsets = torch.tensor(((0, 0, 0), (rows, rows, rows)), device=q.device, dtype=torch.int32)
        schedules = build_schedule(q.device)
        for batch in range(q.shape[0]):
            run_rope_16k_topk(
                q[batch], ori_kv[batch], cmp_kv[batch], tuple(t[batch] for t in ropes),
                indices[batch], offsets, lengths[batch], sinks, softmax_scale, out[batch],
                None if stats is None else stats[batch], schedules,
            )
