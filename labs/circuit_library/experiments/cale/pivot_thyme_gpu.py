"""Transplant paired native increments, reroute the suffix and restore exact outputs."""

import itertools
import json

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_sorrel_gpu as old
from experiments.cale import pivot_thyme as p
from experiments.cale import pivot_thyme_screen_gpu as screen
from experiments.cale.causal_stats import check

prior, base, port = screen.prior, screen.base, screen.port


def observe(layer, slot, depth, number, counters):
    """Keep the native attention residual, whole layer result and the permutation check."""
    grid = layer.mlp.experts
    folded = prior.g.PrefixFold(grid, audit=number == depth % 32)
    layer.mlp.experts = folded
    try:
        with old.trace(layer, slot, depth):
            native = port.st.forward(layer, slot["b"][0], slot["states"]["clean"])
            rolled = port.st.forward(layer, slot["b"][1], slot["roll"])
            check(
                native.roll(17, 0).equal(rolled) and folded.calls == 2,
                "native permutation",
            )
            slot["states"]["clean"] = native.cpu()
            slot["roll"] = rolled.cpu()
        for i, value in enumerate((folded.calls, folded.reference, folded.fallback)):
            counters[depth][i] += value
    finally:
        layer.mlp.experts = grid


def increment(before, after):
    return after.double() - before.double()


def replace(x, y, donor, variant):
    """Match the displacement AFTER native rounding, about this branch's own origin."""
    desired = (x.double() + donor).to(y.dtype)
    if variant == "actual":
        return desired
    turns = prior.lattice.rotate(y.unflatten(1, (4, -1)), desired.unflatten(1, (4, -1)))
    return turns[variant].flatten(1)


def geometry(movements, masks):
    d = torch.stack([movements[k] for k in p.VARIANTS], dim=1)
    z = d.unflatten(-1, (4, -1)).transpose(1, 2)
    g = z @ z.transpose(-1, -2)
    return torch.stack([g[mask].sum(0) for mask in masks]).tolist()


def groups(slot, pair, dev):
    data = slot["b"][0]["x"]
    ids = data[:, 55].long().to(dev)
    check(
        data[:, 40].equal(prior.peer(data[:, 40]))
        and (abs(ids - prior.peer(ids)) == 2).all(),
        "paired endings",
    )
    masks = [ids == (ord(c) - 33) for c in pair]
    check(all(int(m.sum()) == 32 for m in masks), "label counts")
    return masks


def writes(trail, i, device):
    a, b, c = (v.to(device) for v in trail[2 * i : 2 * i + 3])
    return {"a": increment(a, b), "m": increment(b, c)}


def drive(
    layer, batch, state, depth, mode, variant, native, donor, log, *, transform=None
):
    """A write can be clamped, exchanged, or left open to recomputation."""

    def change(suffix, before, after):
        site = str(depth) + suffix
        if mode == "undo" or (mode == "cut" and site in p.LATE):
            return (before.double() + native[suffix]).to(after.dtype)
        if site not in p.PATHS[mode]:
            return after
        moves = log.setdefault(site, {})
        if transform is None:
            changed = replace(before, after, donor[suffix], variant)
        else:
            changed = transform(before, after, donor[suffix], variant, moves)
        moves[variant] = increment(after, changed)
        return changed

    last = []

    def midway(_, args):
        v = args[0]
        update = change("a", state[:, -1].to(v.device), v[:, -1])
        last.append(update.clone())
        result = v.clone()
        result[:, -1] = update
        return (result,)

    with layer.mlp_hyper_connection.register_forward_pre_hook(midway):
        out = port.st.forward(layer, batch, state)
    check(len(last) == 1, "post-attention boundary")
    return out, change("m", last[0], out[:, -1])


def replay(layer, depth, slot, peer, pair, *, transform=None):
    saved = layer.mlp.experts
    layer.mlp.experts = prior.w.prior.ReusePrefix(saved)
    try:
        batch = slot["b"][0]
        start = slot.pop("start")
        clean = port.st.forward(layer, batch, start)
        dev = clean.device
        check(clean.cpu().equal(slot["states"]["clean"]), "full-grid replay")
        state = start.to(dev)
        masks = groups(slot, pair, dev)
        native = writes(slot["trail"], depth, dev)
        donor = writes(peer["trail"], depth, dev)
        updated = {}
        for mode, sites in p.PATHS.items():
            if depth < int(sites[0][:-1]):
                continue
            local = {}
            for variant in p.VARIANTS:
                key = mode + "." + variant
                x = state.clone()
                if key in slot["active"]:
                    x[:, -1] = slot["active"][key]
                out, y = drive(
                    layer,
                    batch,
                    x,
                    depth,
                    mode,
                    variant,
                    native,
                    donor,
                    local,
                    transform=transform,
                )
                check(out[:, :-1].equal(clean[:, :-1]), "unchanged prefix")
                updated[key] = y.contiguous().cpu()
            for site, moves in local.items():
                slot["controls"][mode + "." + site] = geometry(moves, masks)
        # Restore both original increments using the same hooks on a separate pass.
        out, z = drive(layer, batch, state, depth, "undo", "actual", native, donor, {})
        check(out.equal(clean) and z.equal(clean[:, -1]), "suffix restoration")
        slot["active"] = updated
    finally:
        layer.mlp.experts = saved


def trajectory(slots, axis):
    """Per-stem projection numerators and denominator, independent of row orientation."""
    result = {}
    traces = []
    for slot in slots:
        x = torch.stack(slot["trail"]).to(axis.device)
        diff = x[:, ::2].double() - x[:, 1::2].double()
        traces.append((diff @ axis, diff[:, :, 6144:].contiguous()))
        del x, diff
    for a, b in itertools.combinations(range(4), 2):
        row = {}
        for k, label in enumerate(p.SIGNALS):
            z = traces[b][k] - traces[a][k]
            check(not z[0].any(), "equal initial pair contrast")
            end = z[-1]
            dots = torch.diff(z, dim=0) * end
            energy = end.square()
            if k:
                dots = dots.sum(-1)
                energy = energy.sum(-1)
            check(
                torch.allclose(dots.sum(0), energy, atol=1e-8, rtol=1e-10),
                "additive shares",
            )
            row[label] = torch.cat([energy[:, None], dots.T], 1).tolist()
        result[f"{a}{b}"] = row
    return result


def packer(first, pair, ref):
    outside = ref.float().clone()
    excluded = [ord(c) - 33 for c in pair]
    outside[:, excluded] = -torch.inf
    frozen = outside.argmax(1)

    def pack(logits):
        usual = prior.yew.pack(logits, first)
        r = logits.gather(1, frozen[:, None])
        other = logits.float().clone()
        other[:, excluded] = -torch.inf
        maximum, idx = other.max(1)
        extra = (
            torch.stack(
                [frozen, r[:, 0], idx, maximum, logits[:, 332], logits[:, 357]], 1
            )
            .double()
            .tolist()
        )
        return [a + b for a, b in zip(usual, extra, strict=True)]

    return pack


def alignment(base, donor, trial):
    """One pairing per independent stem, raw dot, target and perturbation energy."""
    parts = []
    for a, b, c in zip(base, donor, trial, strict=True):
        target = b - a
        move = c - a
        z = torch.stack(
            [(target * move).sum(1), target.square().sum(1), move.square().sum(1)], 1
        )
        check(z[::2].equal(z[1::2]), "reciprocal movement")
        parts.append(z[::2])
    return torch.stack(parts, 1).tolist()


def finish(layer, lm, head, slot, peer, h, pair, vector):
    grid = layer.mlp.experts
    layer.mlp.experts = prior.w.prior.ReusePrefix(grid)
    batch = slot["b"][0]
    src = slot["states"]["clean"]
    dev = head.weight.device
    first = batch["x"][:, 40].long().to(dev)
    x = src[:, -1].to(dev)
    masks = groups(slot, pair, dev)
    ctrl = slot["controls"]

    def logits(z):
        mixed = lm.hyper_connection_mixer(z[:, None])[:, 0]
        return prior.pine.old.alder.a.raw(head, mixed)

    def capture(tail, fixed=None):
        z = src.clone()
        z[:, -1] = tail
        out, record = prior.pine.trial.capture(layer, batch, z, fixed)
        if fixed is not None:
            check(out[:, :-1].equal(clean[:, :-1]), "39 prefix")
        return out, record

    try:
        clean, native = capture(x)
        check(
            (x + native["attention"] + native["write"]).equal(clean[:, -1]), "39 writes"
        )
        baseline = logits(clean[:, -1])

        def shift(z):
            return (x.double() + z[0] + z[1]).to(x.dtype)

        def carry(z):
            return shift(z) + native["attention"] + native["write"]

        a = old.split(x, vector)
        b = old.split(peer["trail"][-1].to(dev), vector)
        shifted = shift(a)
        both, r = capture(shifted, native)
        pt = carry(a)
        host = clean[:, -1]
        write = native["z"] + r["write"]
        joint = both[:, -1]
        check(pt.equal(r["z"] + native["write"]), "isolated carry")
        pack = packer(first, pair, logits(pt))
        scores = {"host": pack(baseline)}
        for k, z in (("PT", pt), ("write", write), ("joint", joint)):
            scores[k] = pack(logits(z))
        for k, u, v in (("m0", host, write), ("m1", pt, joint)):
            variants, ctrl[k] = old.rotate(u, v, masks)
            for name in ("plus", "minus"):
                scores[k + "." + name] = pack(logits(variants[name]))

        values = {}
        if h in p.TRACED:
            for k, z in (("P", (b[0], a[1])), ("T", (a[0], b[1])), ("PT", b)):
                scores["donor." + k] = pack(logits(carry(z)))
            target, _ = capture(shift(b), native)
            scores["donor.joint"] = pack(logits(target[:, -1]))
            check(len(slot["active"]) == len(p.PATHS) * 3, "every live intervention")
            for key, tail in slot["active"].items():
                z = tail.to(dev)
                c = old.split(z, vector)
                values[key] = alignment(a, b, c)
                live, _ = capture(z)
                check(live[:, :-1].equal(clean[:, :-1]), "live prefix")
                transferred, _ = capture(shift(c), native)
                arms = {
                    "live": live[:, -1],
                    "P": carry((c[0], a[1])),
                    "T": carry((a[0], c[1])),
                    "PT": carry(c),
                    "joint": transferred[:, -1],
                }
                for route, v in arms.items():
                    scores[key + "." + route] = pack(logits(v))
        undo, _ = capture(x)
        check(
            undo.equal(clean) and logits(undo[:, -1]).equal(baseline),
            "39 full-vocabulary recovery",
        )
        slot["out"] = {"scores": scores, "controls": ctrl, "align": values}
    finally:
        layer.mlp.experts = grid
    rolled = port.st.forward(layer, slot["b"][1], slot["roll"])
    check(
        rolled.equal(clean.roll(17, 0))
        and logits(rolled[:, -1]).equal(baseline.roll(17, 0)),
        "39 permutation",
    )


@torch.inference_mode()
def run(
    dest,
    packed,
    source,
    folder,
    job,
    *,
    plan=p,
    name="thyme",
    number=545,
    transform=None,
):
    path = dest / f"{name}-{job}.json"
    check(
        dest.name == f"pivot-{number}"
        and not path.exists()
        and plan.spec() == preflight.read(plan.ROOT / f"pivot-{name}-inputs.json"),
        "frozen split",
    )
    counters = [[0, 0, 0] for _ in range(39)]
    slots = []
    totals = []
    vectors = prior.g.iris.r.data()

    def step(layer, lm, head, i, t):
        if i == 0:
            t.update(index=len(slots), active={}, controls={})
            slots.append(t)
        n = t["index"]
        if i == 38 and not n:
            base.verify(layer)
        if i < 39:
            if i >= 31 and n % 8 // 2 in p.TRACED:
                t["start"] = t["states"]["clean"]
            observe(layer, t, i, n, counters)
        if n % 8 != 7:
            return
        chunk = slots[n - 7 : n + 1]
        pair = p.PANELS[n // 8][:2]
        check(
            all(
                z["b"][0]["x"][:, 40:56:3].equal(t["b"][0]["x"][:, 40:56:3])
                for z in chunk
            ),
            "wording alignment",
        )
        if 31 <= i < 39:
            for j in (0, 1, 6, 7):
                replay(layer, i, chunk[j], chunk[j ^ 6], pair, transform=transform)
            if i == 38:
                base.verify(layer)
        elif i == 39:
            vector = torch.tensor(
                vectors[pair], device=head.weight.device, dtype=torch.float64
            )
            for cue in (0, 1):
                totals.append(trajectory(chunk[cue::2], prior.g.axis(vector)))
            for j, slot in enumerate(chunk):
                finish(layer, lm, head, slot, chunk[j ^ 6], j // 2, pair, vector)
            for slot in chunk:
                for key in ("trail", "states", "roll", "active"):
                    del slot[key]
            print("verified", n + 1, flush=True)

    def prompts(tok):
        return base.encode(tok, job, plan.pairs(), groups=4)

    out = port.compute(packed, source, job, step, prompts=prompts)
    check(len(out["rows"]) == 32 and len(totals) == 8, "all panels")
    out.update(
        spec=plan.spec(), prior=plan.PRIOR, fold=counters, events=totals, undo_layers=9
    )
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(prior.g.iris.g.cli.cli().parse_args()))
