"""Cross a fixed residual edit with own, foreign and combined vocabulary rows."""

from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import pivot_flint as p
from experiments.cale import pivot_parallax_gpu as g
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def residual(x, u):
    peer = g.s.peer(x)
    step = (((peer.double() - x.double()) @ u)[:, None]) * u
    a = {
        p.NATIVE: x,
        p.FULL: peer,
        "core": (x.double() + step).to(x.dtype),
        "rest": (peer.double() - step).to(x.dtype),
    }
    check(g.s.peer(a["core"]).equal(a["rest"]), "residual complement")
    turns = {}
    for k in p.CONTROLS:
        begin, end = (peer, a["rest"]) if k == "back" else (x, a[k])
        other, turns[k] = g.s.rotate(begin, end)
        a.update({k + "." + side: v for side, v in other.items()})
    return a, {"turns": turns}


def load_fit(root):
    name = root / "pivot-cedar.json"
    check(g.base.g.port.capture.file_hash(name) == p.CALIBRATION, "frozen calibration")
    result = preflight.read(name)
    check(
        tuple(result["directions"]) == tuple(p.fit.METHODS)
        and result["radius"] == p.fit.RADIUS
        and result["rank"] == 48,
        "calibration",
    )
    return result


def variants(original, fit, centers):
    check(original.shape == (6, 2048) and centers.shape == (48, 2048), "inputs")
    x = original.cpu().double()
    versions = {}
    stats = {}
    for mode in p.MODES:
        key, m = mode.split(".")
        dose = p.fit.RADIUS * int(m)
        v = fit["directions"][key]
        axis, control = (
            torch.tensor(v[k], dtype=torch.float64) for k in ("axes", "controls")
        )
        edits = []
        for suffix, d in zip(p.SUFFIXES, (axis, control, -control), strict=True):
            z = (x + dose * torch.stack((-d, d), 1).reshape(6, 2048)).to(original.dtype)
            edits.append(z.double() - x)
            versions[mode + suffix] = z.to(original.device)
        delta = torch.stack(edits)
        pairs = delta.view(3, 3, -1).transpose(0, 1)
        stats[mode] = {
            "gram": (pairs @ pairs.transpose(1, 2)).tolist(),
            "lengths": delta.norm(dim=2).tolist(),
            "leak": (delta @ centers.T).abs().amax(2).tolist(),
            "digests": [g.iris.m.g.edit.digest(versions[mode + s]) for s in p.SUFFIXES],
        }
    return versions, stats


def centers(root, fit):
    import base64

    import numpy as np

    rows = []
    for j in range(3):
        name = f"pivot-426/cedar-{j}.json"
        check(
            g.base.g.port.capture.file_hash(root / name) == fit["hashes"][name],
            "fit input",
        )
        job = preflight.read(root / name)
        batch = []
        for i, r in enumerate(job["rows"]):
            arr = np.frombuffer(
                base64.b64decode(r["clean"], validate=True), "<i2"
            ).copy()
            y = torch.from_numpy(arr).view(torch.bfloat16).double().reshape(64, 2048)
            sign = torch.tensor(p.fit.signs(i, j))
            batch.extend([y[sign == b].sum(0) for b in (1, -1)])
        rows.append(torch.stack(batch))
    return sum(rows) / 96


def outside(y, ids):
    y.index_fill_(1, ids, -torch.inf)
    return y


class Readout:
    def __init__(self, head, path, fit, mu):
        self.ids = torch.tensor(p.IDS, device=head.weight.device)
        self.path = path
        self.digest = g.iris.m.g.edit.digest
        rows = head.weight.index_select(0, self.ids)
        self.identity = fit["head"]
        check(
            not path.exists()
            and head.bias is None
            and rows.dtype == torch.bfloat16
            and self.digest(rows) == self.identity,
            "vocabulary rows",
        )
        save_file({"original": rows.cpu()}, str(path))
        self.variants, self.stats = variants(rows, fit, mu)

    def run(self, head, z, expected, panel):
        ids = self.ids
        saved = load_file(str(self.path))["original"].to(ids.device)
        check(
            self.digest(saved) == self.identity
            and saved.equal(head.weight.index_select(0, ids)),
            "backup",
        )
        own = (torch.arange(6, device=ids.device) // 2 == panel)[None, :]
        results = {}

        def project(weight):
            head.weight.index_copy_(0, ids, weight)
            check(head.weight.index_select(0, ids).equal(weight), "weight write")
            y = head(z[:, None]).squeeze(1).float()
            check(y.shape[1] > 100000 and torch.isfinite(y).all(), "vocabulary")
            return y

        try:
            y = project(saved)
            values, top = y.topk(2)
            check(
                {
                    "letters": y[:, 32:58].tolist(),
                    "top": top.tolist(),
                    "values": values.tolist(),
                }
                == expected,
                "unchanged scores",
            )
            base = y.index_select(1, ids)
            ref = outside(y, ids)
            values, top = ref.topk(2)
            results["other"] = {"values": values.tolist(), "top": top.tolist()}
            for key, weight in self.variants.items():
                y = project(weight)
                joint = y.index_select(1, ids)
                check(outside(y, ids).equal(ref), "outside rows")
                for mask in (own, ~own):
                    y = project(torch.where(mask.T, weight, saved))
                    check(
                        torch.where(mask, joint, base).equal(y.index_select(1, ids))
                        and outside(y, ids).equal(ref),
                        "isolated vs joint",
                    )
                results[key] = joint.tolist()
        finally:
            head.weight.index_copy_(0, ids, saved)
        check(self.digest(head.weight.index_select(0, ids)) == self.identity, "undo")
        y = project(saved)
        check(
            y.index_select(1, ids).equal(base) and outside(y, ids).equal(ref),
            "restored vocabulary",
        )
        return results


def run(dest, packed, source, folder, job):
    fit = load_fit(p.ROOT)
    means = centers(p.ROOT, fit)
    vectors = g.iris.r.data()
    reader = None

    def operate(layer, slots):
        def build(x, ids, i):
            u = g.axis(
                torch.tensor(
                    vectors[p.PANELS[i // 8]], device=x.device, dtype=torch.float64
                )
            )
            return residual(x, u)

        for i, t in enumerate(slots):
            g.spine.early(layer, t, i, p, build)
            t["panel"] = i // 8

    def late(layer, lm, head, t):
        nonlocal reader
        if reader is None:
            reader = Readout(head, folder / f"rows-{job}.safetensors", fit, means)
        states = g.iris.frozen(layer, lm, t)
        held = {
            k: lm.hyper_connection_mixer(x[:, None])[:, 0] for k, x in states.items()
        }
        native = []

        def capture(_, args):
            native.append(args[0][:, 0].clone())

        with head.register_forward_pre_hook(capture):
            g.spine.late_native(layer, lm, head, t)
        check(
            len(native) == len(p.ARMS) + 2
            and native[0].equal(native[-1])
            and native[0].equal(held[p.NATIVE]),
            "native readout",
        )
        out = t["out"]
        out["scores"].update(
            {k + ".7": g.iris.m.score(head, held[k]) for k in p.SOURCES}
        )
        data = {}
        for state, z, arm in zip(
            p.STATES,
            (native[0], native[1 + p.ARMS.index("core")], held["core"]),
            (p.NATIVE, "core", "core.7"),
            strict=True,
        ):
            data[state] = reader.run(head, z, out["scores"][arm], t["panel"])
        out.update(reader=data, geometry=reader.stats, restored=reader.identity)

    with (
        patch.object(g.spine.p, "SOURCES", p.SOURCES),
        patch.object(g.iris.p, "SOURCES", p.SOURCES),
        patch.object(g.base.fold, "Fold", g.PrefixFold),
        patch.object(g.spine.prior, "late", late),
    ):
        g.base.execute(p, dest, packed, source, job, "flint", 427, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
