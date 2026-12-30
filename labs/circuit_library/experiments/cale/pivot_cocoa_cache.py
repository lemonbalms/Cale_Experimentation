"""Hold a switched projection as BF16 plus a packed, per-coordinate residue."""

import torch
from torch.nn import functional as F

from experiments.cale.causal_stats import check


def spacing(base):
    # One BF16 bin around the rounded value. The bin below a power of
    # two is narrower. Unused codes there do not require a side table.
    _, e = torch.frexp(base.float().abs())
    # CUDA ldexp can differ from an exact power of two by an ulp.
    # Construct the binary64 exponent directly to keep BF16 ties exact.
    shift = torch.where(base == 0, -133, (e - 8).clamp_min(-133))
    return ((shift.long() + 1023) << 52).view(torch.float64)


def encode(x, bits):
    check(
        x.dtype == torch.float32
        and bits in (2, 4, 8)
        and x.shape[-1] % (8 // bits) == 0,
        "format",
    )
    base = x.bfloat16()
    check(torch.isfinite(base).all(), "finite BF16 source")
    residual = (x.double() - base.double()) / spacing(base)
    check((residual.abs() <= 0.5).all(), "residue range")
    codes = torch.floor((residual + 0.5) * (1 << bits)).clamp_max((1 << bits) - 1).int()
    count = 8 // bits
    shifts = torch.arange(count, device=x.device, dtype=torch.int32) * bits
    packed = (codes.unflatten(-1, (-1, count)) << shifts).sum(-1).byte()
    return base, packed


def decode(base, packed, bits):
    check(
        bits in (2, 4, 8)
        and base.dtype == torch.bfloat16
        and packed.dtype == torch.uint8
        and packed.shape[:-1] == base.shape[:-1]
        and packed.shape[-1] * 8 == base.shape[-1] * bits,
        "record",
    )
    shifts = torch.arange(8 // bits, device=base.device, dtype=torch.int32) * bits
    codes = ((packed.int().unsqueeze(-1) >> shifts) & ((1 << bits) - 1)).flatten(-2)
    centers = (codes.double() + 0.5) / (1 << bits) - 0.5
    # A zero projection remains exactly zero.
    return base.double() + torch.where(base == 0, 0.0, centers * spacing(base))


def formats(switched, matrix):
    # FP32 is a separate computation, not an FP64 result converted afterward.
    if switched.is_cuda:
        check(torch.get_float32_matmul_precision() == "highest", "TF32 disabled")
    fp = F.linear(switched.float(), matrix.float())
    yield "bf16", fp.bfloat16().double()
    for bits in (2, 4, 8):
        base, packed = encode(fp, bits)
        decoded = decode(base, packed, bits)
        check(
            torch.all((decoded - fp.double()).abs() <= spacing(base) / (2 << bits)),
            "packed reconstruction",
        )
        yield f"r{bits}", decoded
    yield "fp32", fp.double()
    yield "fp64", F.linear(switched.double(), matrix.double())
