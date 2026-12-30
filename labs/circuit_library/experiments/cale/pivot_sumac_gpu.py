"""Record identical-width input products and native/rotated U restorations on new stems."""

import json

import torch
from safetensors.torch import save_file

from experiments.cale import full, preflight
from experiments.cale import pivot_fennel_gpu as f
from experiments.cale import pivot_sumac as p
from experiments.cale.causal_stats import check

m, g, st, c = f.m, f.g, f.st, f.c
MODES = ("rest", *p.DEST)
KEEP = (*f.KEEP, "x", "act", "up")


def masks(device):
    return [torch.arange(64, device=device) % 2 == j for j in range(2)]


def early(layer, t, params, restore):
    g.base.verify(layer)
    src = t["states"].pop("clean")
    slab = layer.linear_attn.out_proj.weight[:, m.columns(5)]
    states = t["children"] = {}

    def store(k, x, ref=None, forced=None):
        states[k], value = c.run(layer, t, x, ref, forced)
        return value

    native = store("ref", src)
    c.permute(layer, t, states["ref"], 38)
    try:
        slab.copy_(params["drop"])
        check(slab.equal(params["drop"]), "remove U")
        before = store("rest", src)
        slab.copy_(params["5"])
        c.turn(layer, t, src, masks(slab.device), "U", before, native, native, store)
    finally:
        restore()
    g.base.verify(layer)
    store("undo", src, native)
    check(states["undo"].equal(states["ref"]), "layer 38 recovery")


def factors(expert, x):
    gate = f.old.project(expert.gate_proj, x)
    up = f.old.project(expert.up_proj, x)
    a = expert.act_fn(gate)
    return a, up, a * up


def record(layer, lm, head, t, folder, job):
    expert = layer.mlp.shared_expert
    children = t.pop("children")
    b = t["b"][0]
    buf = {}
    for k in MODES:

        def capture(_, args):
            buf["x"] = args[0].reshape(64, 64, 2048)[:, -1].clone()

        with expert.gate_proj.register_forward_pre_hook(capture):
            y, row = f.old.capture(layer, t, children.pop(k))
        if k == "ref":
            native = y
            vocab = f.raw(lm, head, y[:, -1])
            rolled = st.forward(layer, t["b"][1], t.pop("roll"))
            check(
                rolled.equal(y.roll(17, 0))
                and f.raw(lm, head, rolled[:, -1]).equal(vocab.roll(17, 0)),
                "permutation",
            )
        row["x"] = buf.pop("x")
        row["act"], row["up"], mid = factors(expert, row["x"])
        check(
            mid.equal(row["mid"])
            and f.old.project(expert.down_proj, mid).equal(row["shared"])
            and f.old.mix(row, row["shared"], row).equal(row["final"]),
            "exact factor replay",
        )
        for key in KEEP:
            buf[k + "/" + key] = row[key].cpu().contiguous()
    undo = st.forward(layer, b, children.pop("undo"))
    check(
        not children
        and native.equal(undo)
        and f.raw(lm, head, undo[:, -1]).equal(vocab),
        "recovered final logits",
    )
    path = folder / f"bounds-{job}-{t['n']}.safetensors"
    check(not path.exists(), "fresh state")
    buf["tokens"] = b["x"][:, 40:56:3].cpu().contiguous()
    save_file(buf, str(path))
    t["out"] = {
        "sealed": g.port.capture.file_hash(path),
        "calls": t["calls"],
        "geometry": t["geometry"]["U"],
    }


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"trace-{job}.json"
    check(
        dest.name == "pivot-569"
        and not path.exists()
        and p.spec() == preflight.read(p.ROOT / "pivot-sumac-inputs.json"),
        "inputs",
    )
    prev = preflight.read(p.ROOT / f"pivot-565/screen-{job}.json")
    counters = [[0, 0, 0] for _ in range(38)]
    n = 0
    params = restore = None
    info = {}

    def step(layer, lm, head, i, t):
        nonlocal n, params, restore
        if i == 0:
            t.update(n=n, calls=[], geometry={})
            n += 1
        if i < 38:
            g.base.fold.step(g.base.g, layer, lm, head, i, t, counters)
            return
        if i == 38:
            if t["n"] == 0:
                params, restore, info["blocks"] = m.configure(
                    layer.linear_attn.out_proj, folder, job
                )
                check(info["blocks"] == prev["blocks"], "prior U")
            early(layer, t, params, restore)
        else:
            record(layer, lm, head, t, folder, job)
        print("verified", i, t["n"] + 1, flush=True)

    out = g.port.compute(
        packed, source, job, step, prompts=lambda tok: p.encode(tok, job)
    )
    check(out["weights"] == prev["weights"] and len(out["rows"]) == n == 24, "coverage")
    out.update(spec=p.spec(), fold=counters, **info)
    full.atomic(path, json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(g.port.cli.cli().parse_args()))
