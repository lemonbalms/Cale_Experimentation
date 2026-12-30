"""Repeat only the declared path tests on new pairs. Keep both product pins common."""

import json

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_bypass_gpu as b
from experiments.cale import pivot_detour as p
from experiments.cale import pivot_perp_gpu as perp
from experiments.cale.causal_stats import check

g = b.g


def wire(early, late, weight, source):
    # For the first write use its post-addition state as one operand. Zero + state
    # is exact and the replay of both complete states is still mandatory.
    left = [dict(early[k], a=early[k]["state"]) for k in (0, source)]
    right = [late[k] for k in (0, source)]
    obj = b.Circuit(torch.zeros_like(left[0]["a"]), left, right, weight)
    if source != 1:
        # Clamp every control to the real head-5 product, never its own product.
        for side, d in enumerate(right):
            x = d["input"].clone()
            x[:, 241] = late[1]["input"][:, 241]
            obj.columns[1, side] = g.edit.project(x, weight)
            obj.writes[1, 3, side] = obj.component(1, 3, side * 15)
    return obj


def configurations():
    yield "clean", 0, None, None
    yield "changed", 15, None, None
    for j in range(4):
        yield f"insert.{j}", 1 << j, None, None
        yield f"restore.{j}", 15 ^ (1 << j), None, None
    if p.PART is not None:
        for j in range(4):
            yield f"insert.part{j}", 0, p.SITE, 1 << j
            yield f"restore.part{j}", 15, p.SITE, 15 ^ (1 << j)


def key(target, mode):
    if target == "joint":
        return "changed" if mode == "insert" else "clean"
    j = str(p.SITE) if target == "site" else f"part{p.PART}"
    return mode + "." + j


def evaluate(lm, head, circuit, pin, real):
    states = {k: circuit.state(pin, bits, j, v) for k, bits, j, v in configurations()}
    out = {"scores": {k: b.score(lm, head, x) for k, x in states.items()}}
    if real:
        controls = {}
        for target in p.TARGETS:
            for mode in p.MODES:
                baseline = states["clean" if mode == "insert" else "changed"]
                affected = states[key(target, mode)]
                delta = affected.double() - baseline.double()
                variants, geo = perp.perpendicular(baseline, affected)
                check(geo[:, 0].equal(delta.norm(dim=1)), "matched displacement")
                controls[target + "." + mode] = {
                    "geometry": geo.tolist(),
                    "positive": b.score(lm, head, variants[:, 0]),
                    "negative": b.score(lm, head, variants[:, 1]),
                }
        out["controls"] = controls
    return out


def step(layer, lm, head, i, t):
    if i < 38:
        g.port.step(layer, lm, head, i, t)
        return
    batch, rb = t["b"]
    h = t["states"]["clean"]
    rotated = g.st.forward(layer, rb, t["roll"])
    t["roll"] = rotated.cpu()
    clean = None
    states = []
    variants = None
    for j, mode in enumerate(("clean", "h5", "clean", "clean", "undo")):
        source = j % 4
        x = h.clone()
        override = None
        if i == 39:
            x[:, -1] = t["early"][source]["final"]
        elif j in (2, 3):
            if variants is None:
                variants, geometry = perp.perpendicular(
                    states[0]["state"], states[1]["state"]
                )
                t["source"] = geometry.tolist()
            override = variants[:, j - 2]
        y, d = b.capture(layer, batch, x, i, mode, override=override)
        if j == 0:
            clean = y
            check(clean.roll(17, 0).equal(rotated), "permutation")
            if i == 39:
                a = b.score(lm, head, y[:, -1])
                u = b.score(lm, head, rotated[:, -1])
                check(
                    all(v[-17:] + v[:-17] == u[k] for k, v in a.items()),
                    "vocabulary replay",
                )
        check(y[:, :-1].equal(clean[:, :-1]), "prefix")
        if j == 4:
            check(
                y.equal(clean)
                and all(tensor.equal(states[0][name]) for name, tensor in d.items()),
                "undo",
            )
        else:
            states.append(d)
    if i == 38:
        t["early"] = [{k: v.cpu() for k, v in rec.items()} for rec in states]
        t["states"] = {"clean": clean.cpu()}
        return
    early = [{k: v.cuda() for k, v in rec.items()} for rec in t.pop("early")]
    w = layer.mlp.shared_expert.down_proj.weight
    arms = {}
    for source, name in enumerate(p.SOURCES, 1):
        path = wire(early, states, w, source)
        arms[name] = {
            str(pin): evaluate(lm, head, path, pin, source == 1) for pin in p.PINS
        }
        for pin in ("0", "1"):
            check(
                arms[name][pin]["scores"]["clean"]
                == arms["head"][pin]["scores"]["clean"],
                "common recipient",
            )
    for pin in p.PINS:
        check(
            arms["head"][str(pin)]["scores"]["clean" if not pin else "changed"]
            == b.score(lm, head, states[pin]["final"]),
            "natural endpoints",
        )
    t["out"] = {"arms": arms, "source": t["source"]}


def run(dest, packed, source, folder, job):
    path = dest / f"detour-{job}.json"
    prior = p.ROOT / "pivot-bypass.json"
    ref = preflight.read(prior)
    check(
        dest.name == "pivot-394"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-detour-inputs.json") == p.spec(),
        "protocol",
    )
    check(ref["selected"] == p.CHOICE and ref["spec"] == p.prev.spec(), "selection")

    def prompts(tok):
        return [
            p.prev.prev.prev.encode(tok, words, label) for words, label in p.layout(job)
        ]

    out = g.port.compute(packed, source, job, step, prompts=prompts)
    out.update(spec=p.spec(), prior=g.port.capture.file_hash(prior))
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
