"""Recompute both layers after a final-position residual change and clamp one product."""

import json
from unittest.mock import patch

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_cress_gpu as prev
from experiments.cale import pivot_mace as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_parallax_gpu import PrefixFold

s, g, m = prev.s, prev.g, prev.m
st, f = s.st, s.f
K = 140


def replace_last(x, new):
    y = x.clone()
    y[:, -1] = new
    return y


def reroute(a, b):
    return (a.sort(1).values != b.sort(1).values).any(1).int().tolist()


def early(layer, t, pair, v):
    g.base.verify(layer)

    def run(row, edit=None):
        meta = {}

        def inject(_, args):
            x = args[0]
            meta["original"] = x[:, -1].clone()
            if edit is not None:
                check(x[:, -1].equal(row["A"]), "pre-intervention residual")
                return (replace_last(x, edit),)

        def mlp(_, args, out):
            meta["residual"] = out[1][:, -1].clone()
            meta["gain"] = out[2][:, -1].clone()

        def write(_, args, out):
            meta["M"] = s.c.product(out[:, -1], meta["gain"])

        def routes(_, args, out):
            meta["ids"] = args[1].reshape(64, 64, 8)[:, -1].clone()

        with (
            s.c.audited(layer, row),
            layer.mlp_hyper_connection.register_forward_pre_hook(inject),
            layer.mlp_hyper_connection.register_forward_hook(mlp),
            layer.mlp.register_forward_hook(write),
            layer.mlp.experts.register_forward_hook(routes),
        ):
            y = st.forward(layer, row["b"][0], row["states"]["clean"])
        a = meta["original"] if edit is None else edit
        check(
            a.equal(meta["residual"]) and (a + meta["M"]).equal(y[:, -1]),
            "38 exact intervention",
        )
        return y.cpu(), a, meta["M"], meta["ids"]

    native, t["A"], t["M"], t["routes"] = run(t)
    t["native"] = native
    s.c.permute(layer, t, native, 38)
    check(len(pair) == t["n"] % 2, "cue alignment")
    pair.append(t)
    if len(pair) < 2:
        return
    check(
        pair[0]["b"][0]["x"][:, 40:56:3].equal(pair[1]["b"][0]["x"][:, 40:56:3]),
        "same list",
    )
    for n, row in enumerate(pair):
        a = row["A"]
        edits, inverse, geo = prev.controls(a, pair[1 - n]["A"], v.to(a.device))
        row["geo"] = geo
        row["edits"] = edits.cpu()
        row["tail"] = []
        for edit in edits:
            out, _, _, ids = run(row, edit)
            check(out[:, :-1].equal(row["native"][:, :-1]), "38 unchanged prefix")
            row["tail"].append((out[:, -1].clone(), reroute(row["routes"], ids)))
        recovered, _, write, ids = run(row, inverse)
        check(
            recovered.equal(row["native"])
            and write.equal(row["M"])
            and ids.equal(row["routes"]),
            "38 inverse",
        )
        row["undo"] = recovered[:, -1].clone()
        row["states"].pop("clean")
        row.pop("routes")
    for row in pair:
        for key in ("A", "M"):
            row[key] = row[key].cpu()
    pair.clear()
    g.base.verify(layer)


def capture(layer, t, x):
    y, r = f.old.capture(layer, t, x)
    h = layer.mlp.shared_expert
    gate, up, mid = s.factors(h, r["x"])
    check(
        mid.equal(r["mid"])
        and f.old.project(h.down_proj, mid).equal(r["shared"])
        and f.old.mix(r, r["shared"], r).equal(r["final"]),
        "exact factors",
    )
    r.update(u=up[:, K], g=gate[:, K])
    return y, r


def operands(ref, live, bits):
    host, up, gate = (ref if x == "0" else live for x in bits)
    return host, up["u"] * gate["g"]


def clamp(layer, t, state, live, wanted, expected, lm, head):
    calls = []

    def replace(_, args):
        x = args[0]
        y = x.clone()
        end = y.view(64, 64, 512)[:, -1]
        check(live["mid"].equal(end), "pre-clamp product")
        end[:, K] = wanted
        calls.append(1)
        return (y,)

    with (
        s.c.audited(layer, t),
        layer.mlp.shared_expert.down_proj.register_forward_pre_hook(replace),
    ):
        y = st.forward(layer, t["b"][0], state)
    check(
        calls == [1]
        and y[:, -1].equal(expected)
        and f.raw(lm, head, y[:, -1]).equal(f.raw(lm, head, expected)),
        "physical clamp",
    )


def terminal(layer, lm, head, t, job):
    i = t["n"]
    device = head.weight.device
    tokens = t["b"][0]["x"][:, 40:56:3].to(device).long()
    truth = tokens[:, p.position(i)]
    rival = torch.tensor(
        [ord(c) - 33 for pair in p.rival(i)[job::3] for c in pair], device=device
    )
    check((truth != rival).all(), "contrast")
    h = layer.mlp.shared_expert
    native, ref = capture(layer, t, t["native"])
    logits = f.raw(lm, head, native[:, -1])
    perm = st.forward(layer, t["b"][1], t.pop("roll"))
    check(
        perm.equal(native.roll(17, 0))
        and f.raw(lm, head, perm[:, -1]).equal(logits.roll(17, 0)),
        "39 permutation",
    )
    del perm

    def packed(y):
        return [
            a + [b]
            for a, b in zip(
                m.vocab.pack(y, truth),
                y.gather(1, rival[:, None])[:, 0].tolist(),
                strict=True,
            )
        ]

    def replay(host, q):
        z = host["mid"].clone()
        z[:, K] = q
        v = f.old.project(h.down_proj, z)
        return f.old.mix(host, v, host)

    def fixed(a, verify=False):
        z = (a.to(device) + t["M"].to(device)) + ref["attention"]
        x = layer.mlp_hyper_connection(z[:, None].expand(-1, 64, -1).contiguous())[0][
            :, -1
        ]
        u = f.old.project(h.up_proj, x)[:, K]
        if verify:
            check(
                z.equal(ref["z"]) and x.equal(ref["x"]) and u.equal(ref["u"]),
                "fixed identity",
            )
        return u

    fixed(t["A"], True)
    out = {
        "baseline": packed(logits),
        "u": ref["u"].tolist(),
        "g": ref["g"].tolist(),
        "arms": {},
        "geo": t.pop("geo"),
    }
    for arm, edit, (tail, changed) in zip(
        p.ARMS, t.pop("edits"), t.pop("tail"), strict=True
    ):
        state = replace_last(t["native"], tail)
        y, live = capture(layer, t, state)
        check(y[:, :-1].equal(native[:, :-1]), "39 unchanged prefix")
        u = fixed(edit)
        scored = {"fixed": packed(f.raw(lm, head, replay(ref, u * ref["g"])))}
        for bits in p.VERTICES:
            host, q = operands(ref, live, bits)
            z = replay(host, q)
            vals = f.raw(lm, head, z)
            if bits in ("000", "111"):
                check(
                    z.equal(host["final"])
                    and vals.equal(f.raw(lm, head, host["final"])),
                    "factorial endpoint",
                )
            if bits != "000":
                scored[bits] = packed(vals)
            if arm == "axis" and bits in ("100", "101", "110"):
                clamp(layer, t, state, live, q, z, lm, head)
        out["arms"][arm] = {
            "u": live["u"].tolist(),
            "g": live["g"].tolist(),
            "fixed": u.tolist(),
            "r38": changed,
            "r39": reroute(ref["ids"], live["ids"]),
            "scores": scored,
        }
    undo = st.forward(layer, t["b"][0], replace_last(t.pop("native"), t.pop("undo")))
    check(
        undo.equal(native) and f.raw(lm, head, undo[:, -1]).equal(logits), "39 inverse"
    )
    out["calls"] = t["calls"]
    check(len(out["calls"]) == 16, "coverage")
    t["out"] = out


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"trace-{job}.json"
    check(
        dest.name == "pivot-601"
        and not path.exists()
        and p.spec() == preflight.read(p.ROOT / "pivot-mace-inputs.json")
        and prev.SEAL == p.AXIS,
        "inputs",
    )
    ref = preflight.read(p.ROOT / f"pivot-597/trace-{job}.json")
    counters = [[0, 0, 0] for _ in range(38)]
    n = 0
    pair = []
    v = prev.direction(folder)

    def step(layer, lm, head, i, t):
        nonlocal n
        if i == 0:
            t.update(n=n, calls=[])
            n += 1
        if i < 38:
            g.base.fold.step(g.base.g, layer, lm, head, i, t, counters)
            return
        if i == 38:
            early(layer, t, pair, v)
        else:
            terminal(layer, lm, head, t, job)
        print("verified", i, t["n"] + 1, flush=True)

    with patch.object(g.base.fold, "Fold", PrefixFold):
        out = g.port.compute(
            packed, source, job, step, prompts=lambda tok: p.encode(tok, job)
        )
    check(
        out["weights"] == ref["weights"] and not pair and len(out["rows"]) == n == 24,
        "coverage",
    )
    out.update(axis=p.AXIS, spec=p.spec(), fold=counters)
    full.atomic(path, json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(g.port.cli.cli().parse_args()))
