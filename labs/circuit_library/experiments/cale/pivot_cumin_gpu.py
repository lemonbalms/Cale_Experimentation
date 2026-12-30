"""Actual 36/38 edits, final scalar restoration and a crossed terminal shared expert."""

import json

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import full, preflight
from experiments.cale import pivot_clove_gpu as c
from experiments.cale import pivot_cumin as p
from experiments.cale.causal_stats import check

m, g, st = c.m, c.g, c.st


def combine(layer, t, params, restore, pair):
    g.base.verify(layer)
    w = layer.linear_attn.out_proj.weight
    masks = g.groups(t, pair, w.device)
    slab = w[:, m.columns(5)]
    bank = t.pop("bank")

    def store(k, x, ref=None, forced=None):
        t["children"][k], raw = c.run(layer, t, x, ref, forced)
        return raw

    t["children"] = {}
    vals = {k: store(k, bank[k]) for k in p.FIRST}
    c.permute(layer, t, t["children"]["ref"], 38)
    try:
        for name, patch in (
            ("empty", torch.zeros_like(slab)),
            ("only", params["keep"]),
            ("rest", params["drop"]),
        ):
            slab.copy_(patch)
            check(slab.equal(patch), "38 weight assignment")
            vals[name] = store(name, bank["ref"])
        slab.copy_(params["5"])
        for edge, (left, right) in p.EDGES.items():
            c.turn(
                layer,
                t,
                bank["ref"],
                masks,
                edge,
                vals[left],
                vals[right],
                vals["ref"],
                store,
            )
    finally:
        restore()
    g.base.verify(layer)
    store("undo", bank["undo"], vals["ref"])
    children = t["children"]
    check(
        tuple(children) == (*p.MODES, "undo")
        and children["ref"].equal(children["undo"]),
        "38 restoration",
    )


def components(delta):
    paired = delta.reshape(-1, 2)
    common = paired.mean(1).repeat_interleave(2)
    return {"common": common, "split": delta - common, "both": delta}


def clamp(x, u, amount):
    """Search scale monotonically after BF16 casting. Ties keep the earlier candidate."""
    low = torch.zeros_like(amount)
    high = torch.full_like(low, 4)
    origin = x.double()
    step = amount[:, None] * u

    def candidate(scale):
        z = (origin + step * scale[:, None]).to(x.dtype)
        projection = (z.double() - origin) @ u
        return z, projection, (projection - amount).abs()

    best, _, error = candidate(torch.ones_like(low))
    initial = error.clone()
    for _ in range(20):
        center = (low + high) / 2
        z, v, err = candidate(center)
        better = err < error
        best = torch.where(better[:, None], z, best)
        error = torch.minimum(err, error)
        smaller = (v - amount) * amount < 0
        low = torch.where(smaller, center, low)
        high = torch.where(smaller, high, center)
    moved = best.double() - origin
    actual = moved @ u
    check(
        (error <= initial).all()
        and best[:, 6144:].equal(x[:, 6144:])
        and best[:, 2048:4096].equal(x[:, 2048:4096]),
        "best scalar correction",
    )
    return best, torch.stack([amount, actual, initial, moved.square().sum(1)], 1)


def save_channels(proj, folder, job):
    w = proj.weight
    path = folder / f"late-{job}.safetensors"
    check(
        not path.exists()
        and proj.bias is None
        and w.dtype == torch.bfloat16
        and w.shape == (2048, 512),
        "39 projection",
    )
    saved = {str(k): w[:, k].cpu().contiguous() for k in p.CHANNELS}
    save_file(saved, str(path))
    sha = m.digest(w)

    def restore():
        data = load_file(str(path))
        for k, v in saved.items():
            check(data[k].equal(v) and data[k].dtype == v.dtype, "late disk")
            w[:, int(k)].copy_(data[k])
        check(m.digest(w) == sha, "column recovery")

    return sha, restore


def project(proj, mid):
    # Keep the original GEMM row count, including the target row offset in each sequence.
    return proj(mid.repeat_interleave(64, dim=0))[63::64].contiguous()


def zero_columns(proj, restore, records):
    for j in p.CHANNELS:
        try:
            proj.weight[:, j].zero_()
            check(not proj.weight[:, j].any(), "column delete")
            for record in records.values():
                record[j] = project(proj, record["mid"])
        finally:
            restore()
        for record in records.values():
            check(
                record["shared"].equal(project(proj, record["mid"])),
                "exact projection replay",
            )


def mix(host, value, gate):
    return host["z"] + c.product(
        host["routed"] + value * gate["gate"].sigmoid(), host["mlp_gain"]
    )


def cube(proj, a, b):
    arms = (a, b)
    out = {
        k: mix(arms[int(k[0])], arms[int(k[1])]["shared"], arms[int(k[2])])
        for k in p.CUBE
    }
    check(
        out["000"].equal(a["final"]) and out["111"].equal(b["final"]),
        "crossed endpoints",
    )
    for j in p.CHANNELS:
        v = a["mid"].clone()
        v[:, j] = b["mid"][:, j]
        out[str(j) + "before"] = mix(b, a[j], b)
        out[str(j) + "after"] = mix(b, b[j], b)
        out[str(j) + "one"] = mix(b, project(proj, v), b)
    return out


def capture(layer, t, h):
    mid = []

    def grab(_, args):
        mid.append(args[0].reshape(64, 64, 512)[:, -1].clone())

    with (
        c.audited(layer, t),
        layer.mlp.shared_expert.down_proj.register_forward_pre_hook(grab),
    ):
        out, rec = m.final.capture(layer, t["b"][0], h)
    check(len(mid) == 1, "one shared input")
    return out, {**rec, "mid": mid[0], "final": out[:, -1].clone()}


def late(layer, lm, head, t, v, restore):
    proj = layer.mlp.shared_expert.down_proj
    device = head.weight.device
    b = t["b"][0]
    first = b["x"][:, 40].to(device).long()

    def logits(x):
        return m.vocab.raw(head, lm.hyper_connection_mixer(x[:, None])[:, 0])

    def score(x):
        return m.vocab.pack(logits(x), first)

    children = t.pop("children")
    anchor = children["ref"][:, -1].to(device)
    axis = g.prior.g.axis(v)
    positions = {"ref": (anchor.double() @ axis).tolist()}
    live, precision, early, records = {}, {}, {}, {}
    for k in p.MODES:
        h = children.pop(k)
        out, r = capture(layer, t, h)
        if k == "ref":
            native = out.clone()
            reference = logits(native[:, -1])
            perm = st.forward(layer, t["b"][1], t.pop("roll"))
            check(
                perm.equal(native.roll(17, 0))
                and logits(perm[:, -1]).equal(reference.roll(17, 0)),
                "permutation",
            )
            del perm
        live[k] = score(r["final"])
        if k in p.FIRST[1:]:
            y = h[:, -1].to(device)
            positions[k] = (y.double() @ axis).tolist()
            change = (anchor.double() - y.double()) @ axis
            precision[k], early[k] = {}, {}
            for kind, delta in components(change).items():
                fixed, info = clamp(y, axis, delta)
                precision[k][kind] = info.tolist()
                edited = h.clone()
                edited[:, -1] = fixed.cpu()
                with c.audited(layer, t):
                    revised = st.forward(layer, b, edited)
                check(revised[:, :-1].equal(out[:, :-1]), "preserve edit prefix")
                early[k][kind] = score(revised[:, -1])
        else:
            records[k] = r
    zero_columns(proj, restore, records)
    crossed = {}
    fixed = {
        key: score(mix(r, records["ref"]["shared"], records["ref"]))
        for key, r in records.items()
    }
    for key, (src, dest) in p.EDGES.items():
        crossed[key] = {}
        for tag in (dest, key + ".plus", key + ".minus"):
            cells = cube(proj, records[src], records[tag])
            packed = {name: score(x) for name, x in cells.items()}
            check(
                packed["000"] == live[src] and packed["111"] == live[tag],
                "full results",
            )
            crossed[key][tag] = packed
    undo = st.forward(layer, b, children.pop("undo"))
    check(
        not children and native.equal(undo) and logits(undo[:, -1]).equal(reference),
        "complete restoration",
    )
    t["out"] = {
        "live": live,
        "fixed": fixed,
        "early": early,
        "positions": positions,
        "precision": precision,
        "crossed": crossed,
        "geometry": t.pop("geometry"),
        "calls": t.pop("calls"),
    }


def encode(tok, job):
    seq = g.base.encode(tok, job, p.pairs(), groups=4)
    return [q for i, q in enumerate(seq) if i % 8 in (0, 1, 6, 7)]


@torch.inference_mode()
def execute(dest, packed, source, folder, job):
    path = dest / f"cumin-{job}.json"
    check(
        dest.name == "pivot-561"
        and not path.exists()
        and p.spec() == preflight.read(p.ROOT / "pivot-cumin-inputs.json"),
        "locked inputs",
    )
    counters = [[0, 0, 0] for _ in range(36)]
    vectors = g.prior.g.iris.r.data()
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    number = 0
    params = restore = None
    meta = {}

    def step(layer, lm, head, i, t):
        nonlocal number, params, restore
        if i == 0:
            t.update(n=number, calls=[], geometry={})
            number += 1
        n = t["n"]
        if i < 36:
            g.base.fold.step(g.base.g, layer, lm, head, i, t, counters)
            return
        pair = p.PANELS[n // 4][:2]
        if i == 36:
            if n == 0:
                orig = g.port.pack_model.tensor(
                    source, index, f"{preflight.PREFIX}36.linear_attn.out_proj.weight"
                )
                w = layer.linear_attn.out_proj.weight
                check(orig.equal(w.cpu()) and w.dtype == orig.dtype, "36 full source")
                meta["source36"] = m.digest(orig)
                params, restore = c.save36(folder, job, w)
                meta["blocks36"] = {k: m.digest(a) for k, a in params.items()}
            c.early(layer, t, params, restore, meta["source36"], pair)
        elif i == 37:
            c.bridge(layer, t)
        elif i == 38:
            if n == 0:
                params, restore, meta["blocks"] = m.configure(
                    layer.linear_attn.out_proj, folder, job
                )
            combine(layer, t, params, restore, pair)
        else:
            v = torch.tensor(
                vectors[pair], device=head.weight.device, dtype=torch.float64
            )
            if n == 0:
                meta["source39"], restore = save_channels(
                    layer.mlp.shared_expert.down_proj, folder, job
                )
            late(layer, lm, head, t, v, restore)
        print("verified", i, n + 1, flush=True)

    out = g.port.compute(
        packed, source, job, step, prompts=lambda tok: encode(tok, job)
    )
    check(len(out["rows"]) == number == 16, "all frames")
    out.update(spec=p.spec(), prior=p.PRIOR, fold=counters, undo_layers=4, **meta)
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    execute(**vars(g.port.cli.cli().parse_args()))
