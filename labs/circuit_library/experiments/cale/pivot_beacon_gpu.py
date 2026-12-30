"""In-memory readout edits. Keep a separate local-only restoration artifact."""

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import pivot_beacon as p
from experiments.cale import pivot_iris_gpu as w
from experiments.cale.causal_stats import check


def unit(v):
    return v / v.norm()


def predicted(vector):
    x = vector.reshape(4, 2048)
    return unit(unit(x[0]) + unit(x[2]))


def variants(rows, u):
    x = rows.double()
    delta = (x[0] - x[1]) / 2
    c = delta @ u
    d = c * u
    z = d.reshape(-1, 2)
    r = torch.stack((z[:, 1], -z[:, 0]), 1).flatten()
    check(d.norm() > 0 and abs(u.norm() - 1) < 1e-10, "nonzero reader")
    edits = {}
    geometry = {}
    for target, dose in zip(p.TARGETS, (1, 2), strict=True):
        for tag, v in (("", d), ("_plus", r), ("_minus", -r)):
            edits[target + tag] = (x + dose * torch.stack((-v, v))).to(rows.dtype)
        changes = torch.stack(
            [
                (edits[target + k].double() - x).flatten()
                for k in ("", "_plus", "_minus")
            ]
        )
        geometry[target] = (changes @ changes.T).tolist()
    edits["swap"] = rows.flip(0)
    return edits, {
        "gram": geometry,
        "projection": float(c),
        "norm": float(delta.norm()),
        "after": {
            k: float((v[0].double() - v[1].double()) @ u / 2) for k, v in edits.items()
        },
    }


def verify(before, after):
    for a, b in zip(before["letters"], after["letters"], strict=True):
        check(a[:1] + a[2:3] + a[4:] == b[:1] + b[2:3] + b[4:], "untouched alphabet")


def run(dest, packed, source, folder, job):
    w.guard(dest, job, p, 420, "beacon")
    path = folder / f"original-bd-{job}.safetensors"
    check(not path.exists(), "separate saved rows")
    u = predicted(torch.tensor(w.r.data()["BD"], dtype=torch.float64))
    records = []
    digest = w.m.g.edit.digest

    def measure(head, z, baseline):
        check(
            head.bias is None and head.weight.dtype == torch.bfloat16,
            "untied projection",
        )
        idx = torch.tensor([33, 35], device=head.weight.device)
        rows = head.weight.index_select(0, idx)
        check(digest(rows) == p.HEAD, "checkpoint rows")
        if not records:
            save_file({"bd": rows.cpu()}, str(path))
        saved = load_file(str(path))["bd"]
        check(digest(saved) == p.HEAD, "separate persistence")
        restore = saved.to(rows.device)
        edits, stats = variants(rows, u.to(rows.device))
        scores = {}
        try:
            for mode, v in (("original", rows), *edits.items(), ("restore", restore)):
                head.weight.index_copy_(0, idx, v)
                check(head.weight.index_select(0, idx).equal(v), "installed")
                for state in p.STATES:
                    sc = w.m.score(head, z[state])
                    if mode in ("original", "restore"):
                        check(sc == baseline[state], "restored scores")
                    verify(baseline[state], sc)
                    scores[p.arm(mode, state)] = sc
        finally:
            head.weight.index_copy_(0, idx, restore)
        check(
            tuple(scores) == p.ARMS
            and digest(head.weight.index_select(0, idx)) == p.HEAD,
            "restored rows",
        )
        records.append(
            {
                "scores": scores,
                "turns": {},
                "parameter": stats,
                "restored": digest(restore),
            }
        )

    w.run(dest, packed, source, folder, job, measure)
    w.save(dest, job, records, p, 420, "beacon")


if __name__ == "__main__":
    run(**vars(w.g.cli.cli().parse_args()))
