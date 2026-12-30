"""Equalize displacement magnitudes and edit two fixed BF16 rows in memory."""

from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import pivot_lyra as p
from experiments.cale import pivot_parallax_gpu as g
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def edits(x, other, u):
    peer = g.s.peer(x)
    delta = (peer.double() - x.double()) @ u
    partner = (g.s.peer(other).double() - other.double()) @ u
    step = delta[:, None] * u
    swap = delta.sign() * partner.abs()
    arms = {
        p.NATIVE: x,
        p.FULL: peer,
        "core": (x.double() + step).to(x.dtype),
        "rest": (peer.double() - step).to(x.dtype),
        "match": (x.double() + swap[:, None] * u).to(x.dtype),
    }
    check(g.s.peer(arms["core"]).equal(arms["rest"]), "peer")
    turns = {}
    for key in p.CONTROLS:
        start, end = (peer, arms["rest"]) if key == "back" else (x, arms[key])
        v, turns[key] = g.s.rotate(start, end)
        arms.update({key + "." + k: y for k, y in v.items()})
    return arms, {
        "turns": turns,
        "step": delta.tolist(),
        "match": swap.tolist(),
        "coefficient": (x.double() @ u).tolist(),
    }


def load_axes(root):
    path = root / "pivot-agate.json"
    fitted = preflight.read(path)
    check(
        fitted["spec"] == p.source.spec()
        and tuple(fitted["vectors"]) == p.AXES
        and fitted["rank"] == 32,
        "frozen axes",
    )
    batches = []
    for j in range(3):
        name = f"pivot-423/agate-{j}.json"
        check(
            g.base.g.port.capture.file_hash(root / name) == fitted["hashes"][name],
            "423 source",
        )
        batches.append(
            torch.tensor(
                [v["clean"] for v in preflight.read(root / name)["rows"]],
                dtype=torch.float64,
            )
        )
    return (
        fitted,
        (sum(batches) / 96).reshape(32, 2048),
        g.base.g.port.capture.file_hash(path),
    )


def variants(rows, fitted, means):
    x = rows.cpu().double()
    check(
        abs(
            float(
                (x[0] - x[1])
                @ torch.tensor(
                    fitted["vectors"]["original_axis"][0], dtype=torch.float64
                )
                / 2
            )
            - fitted["radius"]
        )
        < 1e-10,
        "radius",
    )
    edits = {"original": rows}
    stats = {}
    for key in p.TREATMENTS:
        name, multiple = key.split(".")
        radius = int(multiple) * fitted["radius"]
        v, r = torch.tensor(fitted["vectors"][name], dtype=torch.float64)
        changes = []
        for suffix, direction in zip(p.SUFFIXES, (v, r, -r), strict=True):
            step = radius * direction
            w = (x + torch.stack((-step, step))).to(rows.dtype)
            edits[key + suffix] = w.to(rows.device)
            changes.append(w.double() - x)
        a = torch.stack(changes)
        flat = a.flatten(1)
        stats[key] = {
            "gram": (flat @ flat.T).tolist(),
            "radius": radius,
            "leak": (a @ means.T).abs().amax((1, 2)).tolist(),
            "row_norms": a.norm(dim=2).tolist(),
            "digests": [g.iris.m.g.edit.digest(edits[key + s]) for s in p.SUFFIXES],
        }
    return edits, stats


class Readout:
    def __init__(self, head, path, fitted, means, signature):
        self.digest = g.iris.m.g.edit.digest
        self.ids = torch.tensor([33, 35], device=head.weight.device)
        rows = head.weight.index_select(0, self.ids)
        check(
            rows.dtype == torch.bfloat16
            and head.bias is None
            and self.digest(rows) == p.ref.prior.HEAD
            and not path.exists(),
            "original",
        )
        save_file({"bd": rows.cpu()}, str(path))
        self.path = path
        self.signature = signature
        self.edits, self.stats = variants(rows, fitted, means)

    def measure(self, head, states, baseline):
        saved = load_file(str(self.path))["bd"].to(head.weight.device)
        check(
            self.digest(saved) == p.ref.prior.HEAD
            and saved.equal(head.weight.index_select(0, self.ids)),
            "saved rows",
        )
        edits = {**self.edits, "restore": saved}
        check(tuple(edits) == p.READERS, "arm set")
        out = {}
        try:
            for key in p.STATES:
                out[key] = {}
                for mode, weight in edits.items():
                    head.weight.index_copy_(0, self.ids, weight)
                    check(
                        head.weight.index_select(0, self.ids).equal(weight), "installed"
                    )
                    y = head(states[key][:, None]).squeeze(1).float()
                    check(y.shape[1] > 100000 and torch.isfinite(y).all(), "vocabulary")
                    if mode in ("original", "restore"):
                        val, top = y.topk(2)
                        check(
                            {
                                "letters": y[:, 32:58].tolist(),
                                "top": top.tolist(),
                                "values": val.tolist(),
                            }
                            == baseline[key],
                            "restoration",
                        )
                    bd = y.index_select(1, self.ids).tolist()
                    y.index_fill_(1, self.ids, -torch.inf)
                    if mode == "original":
                        ref = y
                        vals, ids = y.max(1)
                        out[key]["other"] = [ids.tolist(), vals.tolist()]
                    else:
                        check(ref.equal(y), "other vocabulary")
                    out[key][mode] = bd
        finally:
            head.weight.index_copy_(0, self.ids, saved)
        check(
            self.digest(head.weight.index_select(0, self.ids)) == p.ref.prior.HEAD,
            "restored",
        )
        return {
            "reader": out,
            "fit": self.signature,
            "restored": p.ref.prior.HEAD,
            "geometry": self.stats,
        }


def run(dest, packed, source, folder, job):
    path = folder / f"original-bd-{job}.safetensors"
    check(not path.exists(), "fresh backup")
    fitted, means, signature = load_axes(p.ROOT)
    axis = g.axis(torch.tensor(g.iris.r.data()["BD"], dtype=torch.float64))
    reader = None

    def operate(layer, slots):
        originals = [t["states"]["clean"][:, -1].clone() for t in slots]

        def build(x, ids, i):
            check(x.cpu().equal(originals[i]), "original")
            return edits(x, originals[p.partner(i)].to(x.device), axis.to(x.device))

        for i, t in enumerate(slots):
            g.spine.early(layer, t, i, p, build)

    def late(layer, lm, head, t):
        nonlocal reader
        if reader is None:
            g.iris.m.parameters(lm.hyper_connection_mixer)
            reader = Readout(head, path, fitted, means, signature)
        h = g.iris.frozen(layer, lm, t)
        z = {k: lm.hyper_connection_mixer(x[:, None])[:, 0] for k, x in h.items()}
        held = {
            k if k == p.NATIVE else k + ".7": g.iris.m.score(head, x)
            for k, x in z.items()
        }
        native = []

        def capture(_, args):
            native.append(args[0][:, 0].clone())

        with head.register_forward_pre_hook(capture):
            g.spine.late_native(layer, lm, head, t)
        record = t["out"]
        check(
            len(native) == len(p.ARMS) + 2
            and native[0].equal(z[p.NATIVE])
            and native[-1].equal(z[p.NATIVE])
            and tuple(record["scores"]) == p.ARMS
            and held[p.NATIVE] == record["scores"][p.NATIVE],
            "replay",
        )
        record["held"] = held
        states = {
            "clean": z[p.NATIVE],
            "held": z["core"],
            "live": native[1 + p.ARMS.index("core")],
        }
        baseline = {
            "clean": held[p.NATIVE],
            "held": held["core.7"],
            "live": record["scores"]["core"],
        }
        record.update(reader.measure(head, states, baseline))

    with (
        patch.object(g.iris.p, "SOURCES", p.SOURCES),
        patch.object(g.spine.p, "SOURCES", p.SOURCES),
        patch.object(g.base, "encode", p.ref.encode),
        patch.object(g.base.fold, "Fold", g.PrefixFold),
        patch.object(g.spine.prior, "late", late),
    ):
        g.base.execute(p, dest, packed, source, job, "lyra", 424, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
