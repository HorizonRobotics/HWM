import torch
from torch import nn
import triton
import triton.language as tl
from fla.ops.gated_delta_rule import chunk_gated_delta_rule


@triton.jit
def _row_norm(x, gate, scale, out, rows, width: tl.constexpr, eps: tl.constexpr,
              block: tl.constexpr, gated: tl.constexpr):
    row = tl.program_id(0) * 32 + tl.arange(0, 32)
    col = tl.arange(0, block)
    idx = row[:, None] * width + col[None, :]
    valid = (row[:, None] < rows) & (col[None, :] < width)
    a = tl.load(x + idx, mask=valid, other=0).to(tl.float32)
    squares = tl.sum(a * a, axis=1)
    if gated:
        squares = squares / width
    inv = 1.0 / tl.sqrt(squares + eps)
    result = a * inv[:, None]
    if gated:
        z = tl.load(gate + idx, mask=valid, other=0).to(tl.float32)
        w = tl.load(scale + col, mask=col < width, other=0).to(tl.float32)
        result = result * w[None, :] * z * tl.sigmoid(z)
    tl.store(out + idx, result, mask=valid)


def _normalize(x, eps, gate=None, weight=None):
    x = x.contiguous()
    out = torch.empty_like(x)
    width = x.shape[-1]
    rows = x.numel() // width
    _row_norm[(triton.cdiv(rows, 32),)](x, gate, weight, out, rows, width, eps,
                                       triton.next_power_of_2(width), gate is not None, num_warps=4)
    return out


class GatedRMSNorm(nn.Module):
    def __init__(self, weight, eps):
        super().__init__()
        self.weight = weight
        self.eps = eps

    def forward(self, x, gate):
        return _normalize(x, self.eps, gate.contiguous(), self.weight)


def qwen_chunk_attention(q, k, v, *, use_qk_l2norm_in_kernel=False, **kwargs):
    if use_qk_l2norm_in_kernel:
        q, k = _normalize(q, 1e-6), _normalize(k, 1e-6)
    return chunk_gated_delta_rule(q, k, v, use_qk_l2norm_in_kernel=False, **kwargs)
