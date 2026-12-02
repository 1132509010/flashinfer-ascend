"""Independent FP32 checks for the public CSA API on Ascend950."""

import pytest
import torch


def check(call, device):
    import torch_npu

    n = 16384
    torch.manual_seed(271)
    def nd(tensor):
        return torch_npu.npu_format_cast(tensor, 2)

    def data(heads, width):
        return nd(torch.empty((1, n, heads, width), device=device, dtype=torch.bfloat16).uniform_(-0.5, 0.5))

    q, ori, cmp = (data(h, 512) for h in (64, 1, 1))
    qr, kr, cr = (data(h, 64) for h in (64, 1, 1))
    columns = torch.arange(2048, dtype=torch.int32)
    indices = columns.expand(n, -1).clone()
    lengths = torch.arange(1, n + 1, dtype=torch.int32).clamp_max(2048)
    indices[3, :4] = torch.tensor([2, 0, 1, 1], dtype=torch.int32)
    lengths[2048] = 129
    indices[2048, 0] = 2000
    out = call(q, ori, cmp, nd(indices.view(1, n, 1, 2048).to(device)),
               nd(lengths.view(1, n, 1).to(device)), qr, kr, cr)
    for row in (0, 3, 127, 128, 2047, 2048, 2049, 8192, n - 1):
        start = max(0, row - 127)
        idx = indices[row, :int(lengths[row])].long().to(device)
        v = torch.cat((ori[0, start:row+1, 0], cmp[0, idx, 0])).cpu().float()
        vr = torch.cat((kr[0, start:row+1, 0], cr[0, idx, 0])).cpu().float()
        score = q[0, row].cpu().float() @ v.T + qr[0, row].cpu().float() @ vr.T
        expected = (score / 24).softmax(-1) @ v
        torch.testing.assert_close(out[0, row].cpu().float(), expected, atol=0.015, rtol=0.02)


@pytest.mark.real_compile
@pytest.mark.requires_soc("Ascend950")
def test_smla_csa_catlass_dsl():
    import flashinfer

    check(lambda *args: flashinfer.smla_csa(*args, backend="catlass_dsl"), "npu")
