"""Verify old scores before retaining BF16 activations from synthetic prompts."""

import base64
import hashlib
from unittest.mock import patch

import torch

from experiments.cale import pivot_cedar as p
from experiments.cale import pivot_parallax_gpu as g
from experiments.cale import preflight
from experiments.cale.causal_stats import check


def encode(z):
    check(
        z.shape == (64, 2048) and z.dtype == torch.bfloat16 and torch.isfinite(z).all(),
        "clean inputs",
    )
    data = z.contiguous().view(torch.int16).cpu().numpy().astype("<i2").tobytes()
    return base64.b64encode(data).decode("ascii"), hashlib.sha256(data).hexdigest()


def step(x, u):
    y = g.s.peer(x)
    inc = (((y.double() - x.double()) @ u)[:, None]) * u
    return {p.NATIVE: x, p.FULL: y, "core": (x.double() + inc).to(x.dtype)}, {}


def run(dest, packed, source, folder, job):
    refs = []
    for idx, (n, key, ref) in enumerate(
        ((418, "ribbon", p.r), (419, "iris", p.archive))
    ):
        path = p.ROOT / f"pivot-{n}/{key}-{job}.json"
        check(g.base.g.port.capture.file_hash(path) == p.HASHES[idx][job], "archive")
        val = preflight.read(path)
        check(val["spec"] == ref.spec(), "plan")
        refs.append(val)
    vectors = g.iris.r.data()

    def prompts(tok, j, rows):
        seq = original(tok, j, rows)
        check(
            p.lab_plan.digest(seq) == refs[0]["tokens"] == refs[1]["tokens"], "tokens"
        )
        return seq

    original = g.base.encode

    def operate(layer, slots):
        def build(x, ids, i):
            v = vectors[p.PANELS[i // 8]]
            return step(
                x, g.axis(torch.tensor(v, device=x.device, dtype=torch.float64))
            )

        for i, t in enumerate(slots):
            g.spine.early(layer, t, i, p, build)
            t["calibration"] = i

    def late(layer, lm, head, t):
        i = t.pop("calibration")
        held = g.iris.frozen(layer, lm, t)
        z = lm.hyper_connection_mixer(held["core"][:, None])[:, 0]
        native = []

        def capture(_, args):
            native.append(args[0][:, 0].clone())

        with head.register_forward_pre_hook(capture):
            g.spine.late_native(layer, lm, head, t)
        a, b = (rec["rows"][i]["scores"] for rec in refs)
        check(
            len(native) == 5
            and native[0].equal(native[-1])
            and native[0].equal(
                lm.hyper_connection_mixer(held[p.NATIVE][:, None])[:, 0]
            ),
            "native replay",
        )
        check(
            t["out"]["scores"] == {k: a[k] for k in p.ARMS}
            and g.iris.m.score(head, z) == b["core.7"]
            and g.iris.m.score(head, native[3]) == a["core"],
            "exact replay",
        )
        clean, digest = encode(native[0])
        signs = torch.tensor(p.signs(i, job), device=z.device, dtype=torch.float64)
        sums = (
            {
                k: (signs @ x.double()).tolist()
                for k, x in (("live", native[3]), ("held", z))
            }
            if i % 2
            else {}
        )
        t["out"] = {
            "clean": clean,
            "digest": digest,
            "sums": sums,
            "head": g.iris.m.g.edit.digest(head.weight[list(p.IDS)]),
        }

    with (
        patch.object(g.spine.p, "SOURCES", ("core",)),
        patch.object(g.iris.p, "SOURCES", ("core",)),
        patch.object(g.base, "encode", prompts),
        patch.object(g.base.fold, "Fold", g.PrefixFold),
        patch.object(g.spine.prior, "late", late),
    ):
        g.base.execute(p, dest, packed, source, job, "cedar", 426, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
