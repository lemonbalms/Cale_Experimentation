"""Replay nested sources and demonstrate which KV group the two heads read."""

from functools import partial

import torch

from experiments.cale import pivot_littoral as p
from experiments.cale import pivot_littoral_verify as verify
from experiments.cale import pivot_strait_gpu as prior
from experiments.cale.causal_stats import check


def bits(x):
    check(x.dtype == torch.bfloat16, "BF16 comparison")
    return x.view(torch.int16)


def differences(x, y, width):
    check(
        x.shape == y.shape and x.ndim == 3 and x.shape[1] == 64 and x.size(2) >= width,
        "layout",
    )
    a, b = bits(x), bits(y)
    check(a[:, :23].equal(b[:, :23]), "early change")
    changed = (a[:, :, :width] != b[:, :, :width]).any(-1)
    return [changed[z::2].sum(0).tolist() for z in (0, 1)]


def splice_checks(x, y):
    n = 0
    for a, b in [(x, y), (y, x)]:
        for suffix in ("", "no_"):
            u = prior.splice(a, b, suffix + "active", p)
            v = prior.splice(a, b, suffix + "rest", p.last)
            check(bits(u).equal(bits(v)), "34 and 57 must agree")
            n += 1
    return n


def verify_group(att, src, other):
    # The first eight heads should ignore the second block of KV coordinates.
    # Use independent K, V and joint probes at the original Q and gate.
    native = prior.attn.replay(att, src, other, 0)
    ix = prior.base.columns(list(p.HEADS)).to(native.device)
    n = 0
    for mask in (4, 8, 12):
        swapped = prior.attn.replay(att, src, other, mask)
        for first in (True, False):
            donor = {"q": other["q"]}
            for key in ("k", "v"):
                a, b = src[key], other[key]
                check(a.size(-1) == b.size(-1) == 512, "two KV groups")
                lo, hi = (b, a) if first else (a, b)
                donor[key] = torch.cat([lo[:, :, :256], hi[:, :, 256:]], dim=-1)
            actual = prior.attn.replay(att, src, donor, mask)
            expected = swapped if first else native
            check(
                bits(actual.index_select(1, ix)).equal(
                    bits(expected.index_select(1, ix))
                ),
                "KV mismatch",
            )
            n += 1
    return n


def inspect(att, pair, snapshots):
    a, b = snapshots
    changed = {"x": differences(pair[0]["input"]["x"], pair[1]["input"]["x"], 8192)}
    identical = 0
    for key in ("k", "v"):
        changed[key] = differences(a[key], b[key], 256)
        identical += splice_checks(a[key], b[key])
    verify.changes(changed)
    n = verify_group(att, a, b) + verify_group(att, b, a)
    return {"changed": changed, "groupChecks": n, "identicalSplices": identical}


def replay_pair(layer, pair, operators, head, job):
    prior.replay_pair(
        layer,
        pair,
        operators,
        head,
        job,
        design=p,
        inspect_pair=partial(inspect, layer.self_attn),
    )


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    prior.shared.run(
        **vars(prior.shared.port.cli.cli().parse_args()),
        design=p,
        inputs=verify.INPUTS,
        tokens=verify.TOKENS,
        replay_pair=replay_pair,
    )
