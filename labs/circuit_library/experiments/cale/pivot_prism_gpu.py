"""Native head swaps and verification on the paired 386 grid."""

import json
from contextlib import contextmanager

import torch

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_duet_gpu as duet
from experiments.cale import pivot_ferry_gpu as ferry
from experiments.cale import pivot_gpu as base
from experiments.cale import pivot_native_gpu as cli
from experiments.cale import pivot_port_gpu as port
from experiments.cale import pivot_prism as p
from experiments.cale import pivot_tally_gpu as tally
from experiments.cale.causal_stats import check


class Prefix(torch.nn.Module):
    """Reuse prefix experts only after checking all three operands bit for bit."""

    def __init__(self, grid):
        super().__init__()
        self.grid = grid
        self.key = None
        self.checked = False

    def forward(self, x, idx, w):
        args = [a.unflatten(0, (64, 64)) for a in (x, idx, w)]
        last = tally.fixed(self.grid.ex, *(a[:, -1].contiguous() for a in args))
        if self.key is None:
            self.key = [z[:, :-1].clone() for z in args]
            self.out = self.grid(x, idx, w).unflatten(0, (64, 64)).clone()
            check(last.equal(self.out[:, -1]), "clean packing")
        else:
            check(
                all(a[:, :-1].equal(k) for a, k in zip(args, self.key, strict=True)),
                "expert operands",
            )
        out = self.out.clone()
        out[:, -1] = last
        if not self.checked and not last.equal(self.out[:, -1]):
            check(out.flatten(0, 1).equal(self.grid(x, idx, w)), "changed packing")
            self.checked = True
        return out.flatten(0, 1)


@contextmanager
def cached(layer):
    original = layer.mlp.experts
    block = Prefix(original)
    layer.mlp.experts = block
    try:
        yield
        check(block.checked, "no changed route to verify")
    finally:
        layer.mlp.experts = original


def patch(x, arm):
    if arm == "clean":
        return x
    ids = p.HEADS if arm in ("all", "undo") else (int(arm[1:]),)
    out = ferry.swap(x, ids)
    if arm == "undo":
        out = ferry.swap(out, ids)
        check(out.equal(x), "head restoration")
    return out


def measures(ref, values):
    peer = torch.arange(64, device=ref.device) ^ 1
    # Match the stored FP32 moments of ferry.local in the 386 reference.
    d = ref[peer].float() - ref.float()
    e = values.float() - ref.float()
    return torch.stack([d.square(), d * e, e.square()], -1).tolist()


def factors(c, v):
    cols = (v["gate"][:, 241], v["up"][:, 241], c["input"][:, 241])
    check((cols[0] * cols[1]).equal(cols[2]), "original product")
    return torch.stack(cols, dim=1)


def compare(layer, lm, head, i, t):
    if i < 38:
        port.step(layer, lm, head, i, t)
        return
    b, rb = t["b"]
    h = t["states"]["clean"]
    rolled = st.forward(layer, rb, t["roll"])
    t["roll"] = rolled.cpu()
    rows = {}
    reference = clean = None
    with cached(layer):
        for arm in p.ARMS:
            if i == 38:
                op = layer.linear_attn.out_proj

                def hook(_, args, k=arm):
                    return (patch(args[0], k),)

                with op.register_forward_pre_hook(hook):
                    y = st.forward(layer, b, h)
                rows[arm] = y[:, -1].cpu()
            else:
                x = h.clone()
                x[:, -1] = t["tails"][arm]
                y, cache, parts = duet.collect(layer, b, x)
                actual = factors(cache, parts)
                if arm == "clean":
                    reference = actual
                native = base.output(lm, head, y, b)
                rows[arm] = {"scores": native, "response": measures(reference, actual)}
            if arm == "clean":
                clean = y
                check(y.roll(17, 0).equal(rolled), "rotation")
                if i == 39:
                    scores = base.output(lm, head, rolled, rb)
                    check(
                        all(v[-17:] + v[:-17] == scores[k] for k, v in native.items()),
                        "score rotation",
                    )
            check(y[:, :-1].equal(clean[:, :-1]), "prefix")
            if arm == "undo":
                check(y.equal(clean), "undo")
    if i == 38:
        t["states"] = {"clean": clean.cpu()}
        t["tails"] = rows
    else:
        t["out"] = rows


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"prism-{job}.json"
    check(
        dest.name == "pivot-388"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-prism-inputs.json") == p.spec(),
        "plan",
    )
    refpath = p.ROOT / f"pivot-386/port-{job}.json"
    prior = preflight.read(refpath)
    out = port.compute(packed, source, job, compare)
    check(all(out[k] == v for k, v in prior.items() if k != "rows"), "same workers")
    for row, ref in zip(out["rows"], prior["rows"], strict=True):
        check(
            row["clean"] == row["undo"]
            and row["clean"]["scores"] == ref["scores"]["clean"]
            and row["all"]["scores"] == ref["scores"]["value"],
            "natural references",
        )
        check(
            [x[0] for x in row["all"]["response"]] == ref["movement"]["value"],
            "gate replay",
        )
    out["survey"] = p.spec()
    out["baseline"] = port.capture.file_hash(refpath)
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(cli.cli().parse_args()))
