"""Rebuild four writes at the final position and compare a live cross in layer 35."""

import gc
from functools import partial
from types import SimpleNamespace

import torch

from experiments.cale import pivot_arrival as p
from experiments.cale import pivot_entrysplit_gpu as entry
from experiments.cale import pivot_ledger_gpu as ledger
from experiments.cale import pivot_writebridge_gpu as w
from experiments.cale.causal_stats import check


def replay(start, own, other, mask):
    check(0 <= mask < 16 and len(own) == len(other) == 4, "four writes")
    x = start
    for j, (left, right) in enumerate(zip(own, other, strict=True)):
        check(
            left.shape == right.shape == x.shape
            and left.dtype == right.dtype == x.dtype,
            "operand",
        )
        x = x + (right if mask & (1 << j) else left)
    return x


def cross(x, h):
    check(
        x.shape == h.shape and x.shape[1] == 64 and x[:, :61].equal(h[:, :61]),
        "independent 35 prefix",
    )
    z = x.clone()
    z[:, 63] = h[:, 63]
    return z


def observe(layer, b, i, t, sources, outputs):
    # Each capture is compared against a separate unhooked forward pass.
    data = t.setdefault("arrival", {})
    for arm, x in sources.items():
        y, record = ledger.take(layer, b, x, False)
        check(y.equal(outputs[arm]), "natural plus both writes")
        if i == 34:
            check(
                x[:, 63].equal(sources[w.partner[arm]][:, 63]), "fixed initial residual"
            )
            data[arm] = [record["start"].cpu()]
        else:
            base, a, m = (z.cuda() for z in data[arm])
            check((base + a + m).equal(record["start"]), "inherited residual")
        data[arm].extend([record[k].cpu() for k in ("attention", "mlp")])
    if i == 34:
        return
    check(i == 35, "only two layers")
    carry = {}
    for arm, x in sources.items():
        donor = sources[w.partner[arm]]
        z = cross(x, donor)
        check(cross(z, x).equal(x), "live undo")
        y = w.st.forward(layer, b, z)
        check(y[:, :63].equal(outputs[arm][:, :63]), "live scope")
        carry[arm] = y[:, 63].cpu().clone()
    t["carry"] = carry
    for lo, hi in p.PAIRS.values():
        x, *a = (z.cuda() for z in data[lo])
        h, *d = (z.cuda() for z in data[hi])
        check(x.equal(h), "shared start")
        for m in range(16):
            out = replay(x, a, d, m)
            check(out.equal(replay(h, d, a, 15 ^ m)), "opposite writes")
            if m in (0, 15):
                check(out.equal(outputs[lo if not m else hi][:, 63]), "exit closure")


def initial(a, donor, mode, edges, t, *, arm):
    if mode not in p.PARTS and mode not in ("rot11", "carry", "prefix"):
        return entry.initial(a, donor, mode, edges, t)
    tail = a[:, 62:].clone()
    peer = w.partner[arm]
    if mode in p.PARTS:
        data = t["arrival"]
        x, *own = (z.cuda() for z in data[arm])
        other = [z.cuda() for z in data[peer][1:]]
        last = replay(x, own, other, p.PARTS[mode])
        if mode in ("w0", "w15"):
            check(last.equal((a if mode == "w0" else donor)[:, 63]), "entry 36 replay")
    elif mode == "rot11":
        last, norm = w.refgpu.g.rotate(a[:, 63], donor[:, 63])
        t["norms"].append(norm.tolist())
    else:
        # Complementary cross uses the other 61/62 and the original last position.
        last = t["carry"][arm if mode == "carry" else peer].cuda()
    tail[:, 1] = last
    check(tail[:, 0].equal(a[:, 62]) and tuple(edges) == p.DIRECT, "two direct routes")
    return tail


def plan(c):
    check(c in range(p.COHORTS), "cohort")
    return SimpleNamespace(
        **(
            vars(p)
            | {
                "Panel": partial(p.Panel, cohort=c),
                "encode": partial(p.encode, cohort=c),
            }
        )
    )


def main():
    parser = w.port.cli.cli()
    parser.add_argument("--cohort", type=int, choices=range(p.COHORTS))
    args = vars(parser.parse_args())
    only = args.pop("cohort")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    for c in range(p.COHORTS) if only is None else [only]:
        print("cohort", c, flush=True)
        w.run(
            **args,
            p=plan(c),
            initial=initial,
            observe=observe,
            cohort=c,
            number=821,
            tag="arrival",
        )
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
