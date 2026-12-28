"""GPU kernels for the 2,048-wide BF16 Qwen4 routed expert projections."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gather(
    G,
    U,
    D,
    I,
    O,
    DOWN: tl.constexpr,
    WIDTH: tl.constexpr,
    H: tl.constexpr,
    B: tl.constexpr,
    C: tl.constexpr,
):
    r = tl.program_id(0)
    i = tl.program_id(1) * B + tl.arange(0, B)
    h = tl.program_id(2) * C + tl.arange(0, C)
    source = tl.load(I + r * WIDTH + i)
    ok = source[:, None] >= 0
    loc = source[:, None] * H + h[None, :]
    if DOWN:
        y = tl.load(D + loc, ok, 0.0)
        tl.store(O + r * WIDTH * H + h[:, None] * WIDTH + i[None, :], tl.trans(y))
    else:
        a = tl.load(G + loc, ok, 0.0)
        b = tl.load(U + loc, ok, 0.0)
        pos = r * 2 * WIDTH * H + i[:, None] * H + h[None, :]
        tl.store(O + pos, a)
        tl.store(O + pos + WIDTH * H, b)


def gather(g, u, d, ids, down, scratch=None):
    n, width = ids.shape
    hidden = g.size(1)
    if width % 32 or hidden % 128 or not ids.is_contiguous() or n > 256:
        raise ValueError("incompatible packed batch")
    with torch.cuda.device(g.device):
        shape = (n, hidden, width) if down else (n, 2 * width, hidden)
        elements = n * hidden * width * (1 if down else 2)
        if scratch is None or scratch.numel() < elements:
            out = g.new_empty(shape)
        else:
            out = scratch[:elements].view(shape)
        _gather[(n, width // 32, hidden // 128)](
            g, u, d, ids, out, down, width, hidden, 32, 128
        )
        return out


@triton.jit
def _gate(
    X, G, U, R, P, Y, K: tl.constexpr, H: tl.constexpr, N: tl.constexpr, B: tl.constexpr
):
    # Each block consumes one token and a contiguous tile of kept channels.
    r = tl.program_id(1)
    expert = tl.load(R + r).to(tl.int32)
    lo = tl.load(P + expert)
    hi = tl.load(P + expert + 1)
    j = tl.program_id(0) * B + tl.arange(0, B)
    if lo + tl.program_id(0) * B < hi:
        h = tl.arange(0, H)
        x = tl.load(X + (r // K) * H + h)
        idx = (lo + j[:, None]) * H + h[None, :]
        ok = (lo + j[:, None]) < hi
        a = tl.load(G + idx, ok, 0.0)
        b = tl.load(U + idx, ok, 0.0)
        gx = tl.sum(a.to(tl.float32) * x[None, :].to(tl.float32), axis=1)
        ux = tl.sum(b.to(tl.float32) * x[None, :].to(tl.float32), axis=1)
        tl.store(Y + r * 2 * N + j, gx, lo + j < hi)
        tl.store(Y + r * 2 * N + N + j, ux, lo + j < hi)


@triton.jit
def _down(
    Z, D, R, P, Y, H: tl.constexpr, N: tl.constexpr, B: tl.constexpr, C: tl.constexpr
):
    r = tl.program_id(1)
    expert = tl.load(R + r).to(tl.int32)
    lo = tl.load(P + expert)
    count = tl.load(P + expert + 1) - lo
    h = tl.program_id(0) * C + tl.arange(0, C)
    acc = tl.full((B, C), 0, tl.float32)
    for base in range(0, count, B):
        j = base + tl.arange(0, B)
        z = tl.load(Z + r * N + j, j < count, 0.0)
        d = tl.load(D + (lo + j[:, None]) * H + h[None, :], j[:, None] < count, 0.0)
        acc += z.to(tl.float32)[:, None] * d.to(tl.float32)
    tl.store(Y + r * H + h, tl.sum(acc, axis=0))


def direct(x, routes, offsets, g, u, d, width):
    n = routes.numel()
    h = x.shape[1]
    if h != 2048 or width != 512 or not routes.is_contiguous():
        raise ValueError("expected contiguous Qwen4 routes")
    with torch.cuda.device(x.device):
        # Unused lanes cannot contribute to the second projection.
        y = x.new_zeros((n, 2 * width))
        _gate[(width // 8, n)](
            x.contiguous(),
            g,
            u,
            routes,
            offsets,
            y,
            routes.shape[1],
            h,
            width,
            8,
            num_warps=4,
        )
        a, b = y.chunk(2, dim=-1)
        z = torch.nn.functional.silu(a) * b
        result = x.new_empty((n, h))
        _down[(h // 128, n)](
            z.contiguous(), d, routes, offsets, result, h, width, 32, 128
        )
        return result
