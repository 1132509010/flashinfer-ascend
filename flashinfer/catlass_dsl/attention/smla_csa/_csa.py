from bisect import bisect_left
from functools import lru_cache
from itertools import accumulate

import torch

from .kernels import SPARSE_MODE_RAW_CSA_CAUSAL_TOPK, _native_sparse_launch


def build_schedule(device):
    cores = torch.npu.get_device_properties(device).cube_core_num
    edge = 2048
    tail = 16384 - edge
    prefix_schedule = _causal_tile_schedule(edge, cores)
    suffix_bounds = tuple(i * tail // cores for i in range(cores + 1))
    return (
        (0, edge, torch.tensor(prefix_schedule[0], dtype=torch.int32, device=device), prefix_schedule[1]),
        (edge, 16384, torch.tensor(suffix_bounds, dtype=torch.int32, device=device),
         ((tail + cores - 1) // cores) * 17),
    )


def run_rope_16k_topk(q, ori, cmp, ropes, indices, offsets, lengths,
                      sinks, scale, output, lse, schedules):
    for start, stop, bounds, ticks in schedules:
        _native_sparse_launch(
            q[start:stop], ori, ropes[0][start:stop], ropes[1],
            indices[start:stop], offsets, None, None, lengths[start:stop], None, sinks,
            scale, lse is not None, "TND", "TND", SPARSE_MODE_RAW_CSA_CAUSAL_TOPK,
            core_schedule=(bounds, ticks), linear_window=True,
            cmp_key=cmp, cmp_rope=ropes[2], output=output[start:stop],
            compact_rope_prefix=start == 0,
            lse_output=None if lse is None else lse[start:stop],
        )


def run_rope_varlen(q, ori, cmp, ropes, indices, boundaries, lengths, sinks, scale, output, lse):
    # The raw CSA kernel reads the three cumulative boundaries as columns,
    # resolves each query's sequence, and addresses CMP indices relative to it.
    offsets = torch.stack(boundaries, dim=1)
    _, maximum, total = _native_sparse_launch(
        q, ori, ropes[0], ropes[1], indices, offsets, None, None, lengths, None, sinks,
        scale, lse is not None, "TND", "TND", SPARSE_MODE_RAW_CSA_CAUSAL_TOPK,
        cmp_key=cmp, cmp_rope=ropes[2], output=output,
    )
    if lse is not None:
        lse.copy_(total.log_().add_(maximum))


@lru_cache(maxsize=8)
def _causal_tile_schedule(rows, cores):
    # Shape-only upper bound. Negative sentinels or explicit shorter lengths
    # can reduce the work of a Query, so this also covers those requests.
    prefix_work = list(accumulate(
        (min(i, 128) + min(i, 2048) + 127) // 128 for i in range(1, rows + 1)
    ))
    targets = ((i * prefix_work[-1] + cores - 1) // cores for i in range(1, cores))
    bounds = (0, *(bisect_left(prefix_work, target) + 1 for target in targets), rows)
    prefix_work.insert(0, 0)
    return bounds, max(prefix_work[r] - prefix_work[l] for l, r in zip(bounds, bounds[1:]))
