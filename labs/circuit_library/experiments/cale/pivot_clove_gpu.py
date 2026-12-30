"""Exact alterations of two attention projections with final write interventions."""

import json
from contextlib import contextmanager

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import full, preflight
from experiments.cale import pivot_clove as p
from experiments.cale import pivot_mint_gpu as m
from experiments.cale.causal_stats import check
from experiments.cale.pivot_spine_gpu import product

g, st = m.g, m.st


def save36(folder, job, w):
    path = folder / f"early-{job}.safetensors"
    check(
        not path.exists() and w.shape == (2048, 4096) and w.dtype == torch.bfloat16,
        "archive",
    )
    original = {str(k): w[:, m.columns(k)].cpu().contiguous() for k in (21, 22, 23)}
    save_file(original, str(path))

    def restore():
        read = load_file(str(path))
        for k, v in original.items():
            check(v.equal(read[k]) and v.dtype == read[k].dtype, "36 archive integrity")
            w[:, m.columns(int(k))].copy_(read[k])

    return {k: v.to(w.device) for k, v in original.items()}, restore


@contextmanager
def audited(layer, t):
    with m.folded(layer, (t["n"] + len(t["calls"])) % 16 == 0) as fold:
        yield
        t["calls"].append([fold.reference, fold.fallback])


def permute(layer, t, native, depth):
    rolled = st.forward(layer, t["b"][1], t.pop("roll"))
    check(native.roll(17, 0).equal(rolled.cpu()), f"{depth} permutation")
    t["roll"] = rolled.cpu()


def run(layer, t, src, ref=None, forced=None, hold=None):
    raw = {}

    def project(_, args, y):
        value = y.reshape(64, 64, 2048)
        if ref is not None:
            check(value.equal(ref), "native projection")
        if forced is not None:
            value = forced
        raw["out"] = value.clone()
        return value.reshape_as(y)

    def tap(_, args, out):
        raw["z"] = out[1][:, -1].clone()
        raw["gain"] = out[2][:, -1].clone()

    def write(_, args, out):
        raw["v"] = out[:, -1].clone()

    with (
        audited(layer, t),
        layer.linear_attn.out_proj.register_forward_hook(project),
        layer.mlp_hyper_connection.register_forward_hook(tap),
        layer.mlp.register_forward_hook(write),
    ):
        result = st.forward(layer, t["b"][0], src)
    y = product(raw["v"], raw["gain"])
    check((raw["z"] + y).equal(result[:, -1]), "38 or 36 reconstruction")
    if hold is not None:
        if "ref" not in hold:
            hold["ref"] = y
        hold["fixed"] = (raw["z"] + hold["ref"]).cpu()
    return result.cpu(), raw["out"]


def turn(layer, t, src, masks, name, base, target, original, store):
    changed = [target.float() - base.float()]
    for side, y in m.lattice.rotate(base, target).items():
        rotated = store(name + "." + side, src, original, y)
        check(rotated.equal(y), "rotation")
        changed.append(rotated.float() - base.float())
    t["geometry"][name] = m.dose(*changed, masks)


def early(layer, t, params, restore, digest, pair):
    w = layer.linear_attn.out_proj.weight
    check(m.digest(w) == digest, "36 original")
    src = t["states"].pop("clean")
    masks = g.groups(t, pair, w.device)
    bank = {}

    def store(k, x, ref=None, forced=None):
        bank[k], out = run(layer, t, x, ref, forced)
        return out

    ref = store("ref", src)
    permute(layer, t, bank["ref"], 36)
    try:
        for k in (22, 21, 23):
            slab = w[:, m.columns(k)]
            slab.zero_()
            check(not slab.any(), "36 deletion")
            raw = store("h" + str(k), src)
            slab.copy_(params[str(k)])
            if k == 22:
                turn(layer, t, src, masks, "h22", ref, raw, ref, store)
    finally:
        restore()
    check(m.digest(w) == digest, "36 byte restore")
    store("undo", src, ref)
    check(
        tuple(bank) == (*p.FIRST, "undo") and bank["undo"].equal(bank["ref"]),
        "36 restored state",
    )
    t["bank"] = bank


def bridge(layer, t):
    for tag, x in t["bank"].items():
        with audited(layer, t):
            state = st.forward(layer, t["b"][0], x)
        t["bank"][tag] = state.cpu()
        if tag == "ref":
            permute(layer, t, t["bank"][tag], 37)
    check(t["bank"]["ref"].equal(t["bank"]["undo"]), "37 restore")


def combine(layer, t, params, restore, pair):
    g.base.verify(layer)
    w = layer.linear_attn.out_proj.weight
    masks = g.groups(t, pair, w.device)
    slab = w[:, m.columns(5)]
    children, held, bank, hold = {}, {}, t.pop("bank"), {}

    def store(k, x, ref=None, forced=None):
        children[k], raw = run(layer, t, x, ref, forced, hold)
        held[k] = hold.pop("fixed")
        return raw

    starts = {k: store(k, bank[k]) for k in p.FIRST}
    permute(layer, t, children["ref"], 38)
    try:
        for prefix, origin in p.BACKGROUND.items():
            x = bank[origin]
            val = {"full": starts[origin]}
            for key, param in zip(
                p.CELLS,
                (torch.zeros_like(slab), params["keep"], params["drop"]),
                strict=True,
            ):
                slab.copy_(param)
                check(slab.equal(param), "38 patch")
                val[key] = store(prefix + key, x)
            slab.copy_(params["5"])
            for edge, (src, dest) in p.EDGES.items():
                turn(
                    layer,
                    t,
                    x,
                    masks,
                    prefix + edge,
                    val[src],
                    val[dest],
                    val["full"],
                    store,
                )
    finally:
        restore()
    g.base.verify(layer)
    store("undo", bank["undo"], starts["ref"])
    check(
        tuple(children) == (*p.MODES, "undo")
        and children["ref"].equal(children["undo"])
        and held["ref"].equal(children["ref"][:, -1]),
        "38 restoration",
    )
    t.update(children=children, held=held)


def movement(a, b):
    x, d = a[::2], (b - a)[::2]
    return torch.stack([x.square().sum(1), (x * d).sum(1), d.square().sum(1)], 1)


def reset(base, y, u):
    delta = (base.double() - y.double()) @ u
    fixed = (y.double() + delta[:, None] * u).to(y.dtype)
    residue = (base.double() - fixed.double()) @ u
    return fixed, torch.stack((delta, residue), 1)


def holds(native, actual):
    ns = native["shared"] * native["gate"].sigmoid()
    share = actual["shared"] * actual["gate"].sigmoid()
    r = actual["routed"]
    gain = actual["mlp_gain"]
    z = actual["z"]
    return {
        "preMLP": z + native["write"],
        "fixedRouted": z + product(native["routed"] + share, gain),
        "fixedShared": z + product(r + ns, gain),
        "fixedGain": z + product(actual["mlp"], native["mlp_gain"]),
    }


def late(layer, lm, head, t, v):
    device = head.weight.device

    def logits(x):
        return m.vocab.raw(head, lm.hyper_connection_mixer(x[:, None])[:, 0])

    batch = t["b"][0]
    first = batch["x"][:, 40].to(device).long()
    fullruns = t.pop("children")
    held = t.pop("held")
    native_x = fullruns["ref"][:, -1].to(device)
    axis = g.prior.g.axis(v)
    parts = g.old.split(native_x, v)
    scores, signals, precision = {}, {}, {}
    for k in p.MODES:
        h = fullruns.pop(k)
        y = h[:, -1].to(device)
        with audited(layer, t):
            out, r = m.final.capture(layer, batch, h)
        if k == "ref":
            native = out.clone()
            base = r
            reference = logits(native[:, -1])
            rolled = st.forward(layer, t["b"][1], t.pop("roll"))
            check(
                native.roll(17, 0).equal(rolled)
                and logits(rolled[:, -1]).equal(reference.roll(17, 0)),
                "39 permutation",
            )
            del rolled

        def freeze(a, base=base):
            return a + base["attention"] + base["write"]

        edited = g.old.split(y, v)
        signals[k] = torch.stack(
            [movement(a, b) for a, b in zip(parts, edited, strict=True)], 1
        ).tolist()
        fixed, errors = reset(native_x, y, axis)
        precision[k] = errors.tolist()
        rec = h.clone()
        rec[:, -1] = fixed.cpu()
        with audited(layer, t):
            changed = st.forward(layer, batch, rec)
        check(changed[:, :-1].equal(out[:, :-1]), "P clamp unchanged prefix")
        row = {
            "pre38": freeze(held[k].to(device)),
            "pre39": freeze(y),
            **holds(base, r),
            "live": out[:, -1],
            "resetP": changed[:, -1],
            "P": freeze((native_x.double() + edited[0] + parts[1]).to(native_x.dtype)),
        }
        check(tuple(row) == p.ROUTES, "routes")
        if k == "ref":
            check(
                all(z.equal(native[:, -1]) for name, z in row.items() if name != "P"),
                "frozen reference",
            )
        scores[k] = {key: m.vocab.pack(logits(z), first) for key, z in row.items()}
    undo = st.forward(layer, batch, fullruns.pop("undo"))
    check(
        not fullruns and undo.equal(native) and logits(undo[:, -1]).equal(reference),
        "39 complete vocabulary restoration",
    )
    t["out"] = {
        "scores": scores,
        "signals": signals,
        "precision": precision,
        "geometry": t.pop("geometry"),
        "calls": t.pop("calls"),
    }


def encode(tok, job):
    seq = g.base.encode(tok, job, p.pairs(), groups=4)
    return [q for i, q in enumerate(seq) if i % 8 in (0, 1, 6, 7)]


@torch.inference_mode()
def execute(dest, packed, source, folder, job):
    path = dest / f"clove-{job}.json"
    check(
        dest.name == "pivot-557"
        and not path.exists()
        and p.spec() == preflight.read(p.ROOT / "pivot-clove-inputs.json"),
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
                params, restore = save36(folder, job, w)
                meta["blocks36"] = {k: m.digest(a) for k, a in params.items()}
            early(layer, t, params, restore, meta["source36"], pair)
        elif i == 37:
            bridge(layer, t)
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
            late(layer, lm, head, t, v)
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
