"""Run paired cue/letter interventions and re-score two states under vocabulary edits."""

from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import pivot_beacon_gpu as b
from experiments.cale import pivot_parallax as p
from experiments.cale.causal_stats import check

iris = b.w
spine = iris.w
s = iris.s
base = s.base


class PrefixFold(base.fold.Fold):
    """Reuse only the shared prefix before token 40, never the intervened item."""

    def forward(self, x, idx, w):
        args = (x, idx, w)
        check(len(x) == 4096 and idx.shape == w.shape == (4096, 8), "grid")
        order = torch.arange(4096, device=x.device).reshape(64, 64)
        unique = torch.cat([order[0, :40], order[:, 40:].flatten()])
        back = torch.cat(
            [
                order[:1, :40].expand(64, -1),
                torch.arange(40, 1576, device=x.device).view(64, 24),
            ],
            1,
        ).flatten()
        if self.calls:
            unique = unique.flip(0)
            back = len(unique) - 1 - back
        self.calls += 1
        compact = [v.index_select(0, unique) for v in args]
        if not all(
            v.equal(c.index_select(0, back)) for v, c in zip(args, compact, strict=True)
        ):
            self.fallback += 1
            return self.grid(*args)
        chunks = [torch.cat((v, v[:24])).view(25, 64, -1) for v in compact]
        fixed = base.fold.tally.fixed
        y = torch.cat(
            [fixed(self.grid.ex, *(v[j] for v in chunks)) for j in range(25)]
        ).index_select(0, back)
        if self.audit:
            check(self.grid(*args).equal(y), "whole batch")
            self.reference += 64
        else:
            i = (self.calls * 19) % 64
            sl = slice(64 * i, 64 * (i + 1))
            check(
                fixed(self.grid.ex, *(v[sl].contiguous() for v in args)).equal(y[sl]),
                "reference",
            )
            self.reference += 1
        return y


def axis(vector):
    x = vector.reshape(4, -1).clone()
    x[1::2] = 0
    return b.unit(x.flatten())


def edits(x, cue, u):
    peer = s.peer(x)
    arms = {p.NATIVE: x, p.FULL: peer, "instruction": cue}
    turns = {}
    for donor, front, rest in ((peer, "core", "rest"), (cue, "signal", "remainder")):
        step = ((donor.double() - x.double()) @ u)[:, None] * u
        arms[front] = (x.double() + step).to(x.dtype)
        arms[rest] = (donor.double() - step).to(x.dtype)
    check(s.peer(arms["core"]).equal(arms["rest"]), "peer inversion")
    for key in p.CONTROLS:
        source, target = {
            "back": (peer, arms["rest"]),
            "return": (cue, arms["remainder"]),
        }.get(key, (x, arms.get(key)))
        rotated, turns[key] = s.rotate(source, target)
        arms.update({key + "." + sign: v for sign, v in rotated.items()})
    return {k: arms[k] for k in p.ARMS}, {
        "turns": turns,
        "coefficient": (x.double() @ u).tolist(),
    }


def readout(head, z, clean, u, path):
    check(head.bias is None and head.weight.dtype == torch.bfloat16, "readout type")
    ids = torch.tensor([33, 35], device=head.weight.device)
    digest = iris.m.g.edit.digest
    rows = head.weight.index_select(0, ids)
    check(digest(rows) == p.prior.HEAD, "checkpoint")
    if not path.exists():
        save_file({"bd": rows.cpu()}, str(path))
    saved = load_file(str(path))["bd"].to(rows.device)
    check(saved.equal(rows) and digest(saved) == p.prior.HEAD, "reader backup")
    versions, geometry = b.variants(rows, u.to(rows.device))
    versions.update(original=rows, restore=saved)
    data = {}
    try:
        for key, state in zip(p.STATES, (p.NATIVE, "core.7"), strict=True):
            data[key] = {}
            for mode in p.READERS:
                weight = versions[mode]
                head.weight.index_copy_(0, ids, weight)
                check(head.weight.index_select(0, ids).equal(weight), "installed")
                y = head(z[state][:, None]).squeeze(1).float()
                check(y.shape[1] > 100000 and torch.isfinite(y).all(), "vocabulary")
                scores = y.index_select(1, ids)
                if mode in ("original", "restore"):
                    values, top = y.topk(2)
                    check(
                        {
                            "letters": y[:, 32:58].tolist(),
                            "top": top.tolist(),
                            "values": values.tolist(),
                        }
                        == clean[state],
                        "restore state",
                    )
                y.index_fill_(1, ids, -torch.inf)
                if mode == "original":
                    reference = y
                    gap, index = y.max(1)
                    data[key]["other"] = [index.tolist(), gap.tolist()]
                else:
                    check(y.equal(reference), "all other vocabulary logits")
                data[key][mode] = scores.tolist()
    finally:
        head.weight.index_copy_(0, ids, saved)
    check(digest(head.weight.index_select(0, ids)) == p.prior.HEAD, "restored rows")
    return {"reader": data, "geometry": geometry, "restored": p.prior.HEAD}


def run(dest, packed, source, folder, job):
    path = folder / f"original-bd-{job}.safetensors"
    check(not path.exists(), "fresh private folder")
    d = torch.tensor(iris.r.data()["BD"], dtype=torch.float64)
    u = axis(d)
    predicted = b.predicted(d)
    weights = None

    def operate(layer, slots):
        original = [t["states"]["clean"][:, -1].clone() for t in slots]

        def build(x, ids, i):
            check(x.cpu().equal(original[i]), "cue pairing")
            return edits(x, original[i ^ 1].to(x.device), u.to(x.device))

        for i, t in enumerate(slots):
            spine.early(layer, t, i, p, build)

    def late(layer, lm, head, t):
        nonlocal weights
        mixer = lm.hyper_connection_mixer
        if weights is None:
            weights = iris.m.parameters(mixer)[0]
        states = iris.frozen(layer, lm, t)
        z = iris.corners(mixer, states, weights)
        used = (p.NATIVE, *(k + ".7" for k in p.SOURCES))
        scores = {k: iris.m.score(head, z[k]) for k in used}
        native = []

        def capture(_, args):
            native.append(args[0][:, 0].clone())

        with head.register_forward_pre_hook(capture):
            spine.late_native(layer, lm, head, t)
        record = t["out"]
        check(
            native[-1].equal(z[p.NATIVE])
            and scores[p.NATIVE] == record["scores"][p.NATIVE],
            "native readout",
        )
        record["held"] = scores
        record.update(readout(head, z, scores, predicted, path))

    with (
        patch.object(spine.p, "SOURCES", p.SOURCES),
        patch.object(base, "encode", p.encode),
        patch.object(base.fold, "Fold", PrefixFold),
        patch.object(spine.prior, "late", late),
    ):
        base.execute(p, dest, packed, source, job, "parallax", 421, "lattice", operate)


if __name__ == "__main__":
    run(**vars(iris.g.cli.cli().parse_args()))
