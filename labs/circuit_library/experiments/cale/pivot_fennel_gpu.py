"""Replay two training frames, then seal fresh endpoints before channel selection."""

import json

import torch
from safetensors.torch import save_file

from experiments.cale import full, preflight
from experiments.cale import pivot_cumin_gpu as old
from experiments.cale import pivot_fennel as p
from experiments.cale.causal_stats import check

m, c, g, st = old.m, old.c, old.g, old.st
KEEP = ("mid", "shared", "z", "routed", "mlp_gain", "gate", "final")


def encode(tok, job):
    rows = p.old.pairs()[192:288] + p.pairs()
    seq = g.base.encode(tok, job, rows, groups=5)
    return [
        x for i, x in enumerate(seq) if i % 8 in ((1, 7) if i < 8 else (0, 1, 6, 7))
    ]


def early(layer, t, params, restore, pair):
    g.base.verify(layer)
    src = t["states"].pop("clean")
    slab = layer.linear_attn.out_proj.weight[:, m.columns(5)]
    masks = g.groups(t, pair, slab.device)
    children = t["children"] = {}

    def store(name, x, ref=None, forced=None):
        children[name], raw = c.run(layer, t, x, ref, forced)
        return raw

    native = store("ref", src)
    c.permute(layer, t, children["ref"], 38)
    try:
        for name, key in (("rest", "drop"), ("only", "keep")):
            slab.copy_(params[key])
            check(slab.equal(params[key]), "actual edit")
            before = store(name, src)
            slab.copy_(params["5"])
            edge = "U1" if name == "rest" else "R1"
            c.turn(layer, t, src, masks, edge, before, native, native, store)
    finally:
        restore()
    g.base.verify(layer)
    store("undo", src, native)
    check(children["ref"].equal(children["undo"]), "38 recovery")


def raw(lm, head, y):
    return m.vocab.raw(head, lm.hyper_connection_mixer(y[:, None])[:, 0])


def switch(src, dst, ids):
    mixed = src.clone()
    mixed[:, ids] = dst[:, ids]
    return mixed


def screen(proj, r, b, lm, head, prior):
    host = r["ref"]
    for k in p.ENDS:
        full_scores = m.vocab.pack(raw(lm, head, r[k]["final"]), b[:, 40])
        check(full_scores == prior["live"][k], "561 replay")

    def read(v):
        return raw(lm, head, old.mix(host, v, host))

    for e, k in p.EDGES.items():
        y = read(r[k]["shared"])
        check(
            m.vocab.pack(y, b[:, 40]) == prior["crossed"][e]["ref"]["101"], "561 path"
        )
    base = r["rest"]
    start = read(base["shared"])[:, 33].float()
    mask = b[:, 55] == 35
    check(mask.sum() == 32, "discovery D rows")
    effects = []
    for j in range(512):
        v = old.project(proj, switch(base["mid"], host["mid"], [j]))
        effects.append((start - read(v)[:, 33].float())[mask])
    values = torch.stack(effects, 1)
    check(values.isfinite().all(), "finite screen")
    return values.tolist()


def collect(layer, lm, head, t, private, job, prior):
    n = t["n"]
    b = t["b"][0]
    ids = b["x"].to(head.weight.device).long()
    proj = layer.mlp.shared_expert.down_proj
    children = t.pop("children")
    r = {}
    for k in p.MODES:
        y, row = old.capture(layer, t, children.pop(k))
        if k == "ref":
            native = y
            scores = raw(lm, head, y[:, -1])
            a = st.forward(layer, t["b"][1], t.pop("roll"))
            check(
                a.equal(y.roll(17, 0))
                and raw(lm, head, a[:, -1]).equal(scores.roll(17, 0)),
                "permutation",
            )
        check(
            old.project(proj, row["mid"]).equal(row["shared"])
            and old.mix(row, row["shared"], row).equal(row["final"]),
            "terminal replay",
        )
        r[k] = {v: row[v] for v in KEEP}
    back = st.forward(layer, b, children.pop("undo"))
    check(
        not children
        and back.equal(native)
        and raw(lm, head, back[:, -1]).equal(scores),
        "full recovery",
    )
    t["out"] = {"calls": t["calls"], "geometry": t["geometry"]}
    if n < 2:
        t["out"]["screen"] = screen(proj, r, ids, lm, head, prior[9 + 2 * n])
    else:
        path = private / f"terminal-{job}-{n - 2}.safetensors"
        check(not path.exists(), "fresh terminal file")
        states = {
            k + "/" + v: tensor.cpu().contiguous()
            for k, row in r.items()
            for v, tensor in row.items()
        }
        states.update(
            first=ids[:, 40].cpu().contiguous(), last=ids[:, 55].cpu().contiguous()
        )
        save_file(states, str(path))
        t["out"]["sealed"] = g.port.capture.file_hash(path)


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"screen-{job}.json"
    check(
        dest.name == "pivot-565"
        and not path.exists()
        and p.spec() == preflight.read(p.ROOT / "pivot-fennel-inputs.json"),
        "design",
    )
    prior = preflight.read(p.ROOT / f"pivot-561/cumin-{job}.json")
    counters = [[0, 0, 0] for _ in range(38)]
    count = 0
    params = restore = None
    info = {}

    def step(layer, lm, head, i, t):
        nonlocal params, restore, count
        if i == 0:
            t.update(n=count, calls=[], geometry={})
            count += 1
        if i < 38:
            g.base.fold.step(g.base.g, layer, lm, head, i, t, counters)
            return
        n = t["n"]
        if i == 38:
            if n == 0:
                params, restore, info["blocks"] = m.configure(
                    layer.linear_attn.out_proj, folder, job
                )
                check(info["blocks"] == prior["blocks"], "same W and direction")
            early(
                layer, t, params, restore, "BD" if n < 2 else p.PANELS[(n - 2) // 4][:2]
            )
        else:
            if n == 0:
                w = layer.mlp.shared_expert.down_proj.weight
                check(m.digest(w) == prior["weights"]["down_proj"], "39 weights")
                info["norm"] = w.cpu().double().square().sum(0).sqrt().tolist()
            collect(layer, lm, head, t, folder, job, prior["rows"])
        print("verified", i, n + 1, flush=True)

    out = g.port.compute(
        packed, source, job, step, prompts=lambda tok: encode(tok, job)
    )
    check(
        out["weights"] == prior["weights"] and len(out["rows"]) == count == 18,
        "coverage",
    )
    out.update(spec=p.spec(), prior=p.PRIOR, fold=counters, **info)
    full.atomic(path, json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(g.port.cli.cli().parse_args()))
