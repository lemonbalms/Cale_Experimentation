"""Observe factorial interventions at 241 and check a separate native pilot."""

import json
from functools import partial

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_corners as p
from experiments.cale import pivot_splithead_gpu as g
from experiments.cale.causal_stats import check


def axis(delta, vector):
    a = delta.double()
    b = vector.double().expand_as(a)
    return torch.stack([(a * b).sum(1), b.square().sum(1), a.square().sum(1)], dim=1)


def observe(rec, mode, key, d, here, peer, w, x, z):
    def factors(parts):
        return [parts[k][:, 241] for k in ("gate", "up")]

    if mode == "insert" and key == "gate":
        rec["factors"] = torch.stack([*factors(here), *factors(peer)], dim=1).tolist()
    w0 = w[:, 241].double()[None]
    delta = z.double() - d["shared"].double()
    state = g.plane.states(d, z)
    column = torch.sigmoid(d["gate"]).double() * w0
    r = (column[:, None, :] * d["gain"].double()[:, :, None]).flatten(1)
    movement = state.double() - d["final"].double()
    same = x[:, 241] == d["input"][:, 241]
    check(not delta[same].any() and not movement[same].any(), "stationary product")
    rec[mode + "." + key] = torch.cat(
        [
            d["input"][:, 241:242].double(),
            x[:, 241:242].double(),
            axis(delta, w0),
            axis(movement, r),
        ],
        dim=1,
    ).tolist()


def replay(layer, lm, head, i, t):
    if i != 39:
        g.step(layer, lm, head, i, t)
        return
    meta = {k: {} for k in p.SOURCES}
    g.step(
        layer,
        lm,
        head,
        i,
        t,
        observers={k: partial(observe, r) for k, r in meta.items()},
    )
    t["out"] = {"replay": t["out"], "trace": meta}


def baseline(layer, lm, head, i, t):
    b, rb = t["b"]
    clean = g.st.forward(layer, b, t["states"]["clean"])
    roll = g.st.forward(layer, rb, t["roll"])
    check(clean.roll(17, 0).equal(roll), "pilot rotation")
    if i == 39:
        answer = g.base.output(lm, head, clean, b)
        other = g.base.output(lm, head, roll, rb)
        check(
            all(v[-17:] + v[:-17] == other[k] for k, v in answer.items()),
            "pilot scores",
        )
        t["out"] = answer
    t["states"] = {"clean": clean.cpu()}
    t["roll"] = roll.cpu()


def run(dest, packed, source, folder, job):
    path = dest / f"corners-{job}.json"
    check(
        dest.name == "pivot-390"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-corners-inputs.json") == p.spec(),
        "plan",
    )
    prior = p.ROOT / f"pivot-389/splithead-{job}.json"
    ref = preflight.read(prior)
    check(ref["spec"] == p.prev.spec() and ref["job"] == job, "previous")

    def prompts(tok):
        old = p.prev.encode(tok, p.prev.layout(job))
        check(lab_plan.digest(old) == ref["tokens"], "same tokens")
        return old + [p.encode(tok, p.pilot(job), label) for label in p.LABELS]

    counts = [0] * 40

    def callback(layer, lm, head, i, t):
        method = replay if counts[i] < 6 else baseline
        counts[i] += 1
        method(layer, lm, head, i, t)

    out = g.port.compute(packed, source, job, callback, prompts=prompts)
    check(counts == [10] * 40 and out["weights"] == ref["weights"], "coverage")
    for row, old in zip(out["rows"][:6], ref["rows"], strict=True):
        check(row.pop("replay") == old, "exact intervention replay")
    out.update(
        spec=p.spec(), prior=g.port.capture.file_hash(prior), pilot_undo_layers=0
    )
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
