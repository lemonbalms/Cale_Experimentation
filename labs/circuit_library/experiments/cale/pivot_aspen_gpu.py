"""Run crossed coefficient transfers, actual four-stream recomputation and head edits."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from experiments.cale import pivot_aspen as p
from experiments.cale import pivot_maple_gpu as old
from experiments.cale import pivot_mixer_gpu as m
from experiments.cale.causal_stats import check

g, w, s = old.g, old.w, old.s


def exchange(x, donor, u):
    step = (donor.double() - x.double()) @ u
    y = (x.double() + step[:, None] * u).to(x.dtype)
    return y, step.tolist()


def prepare(layer, t, i, vectors, inputs):
    proj = layer.mlp.shared_expert.down_proj
    axes = {
        k: g.axis(torch.tensor(v, device=proj.weight.device, dtype=torch.float64))
        for k, v in vectors.items()
        if k in ("BD", "AC")
    }
    steps = {}
    rotations = {}

    def movement(x, _, ids, panel):
        here, end = inputs[i]
        check(x.cpu().equal(here) and ids.cpu().equal(end), "original residual")
        peer = g.s.peer(x)
        out = {p.NATIVE: x, p.FULL: peer}
        for k in p.LEVELS:
            b, steps[k] = exchange(x, peer, axes["AC" if k == "core" else "BD"])
            out[k] = b
            if k == "core":
                variants, rotations[k] = g.s.rotate(x, b)
                out.update({k + "." + side: value for side, value in variants.items()})
        if i < 16:
            other, labels = inputs[i ^ 8]
            other = other.to(x.device)
            check(
                ((end ^ labels) == 1).all() and ((end ^ g.s.peer(labels)) == 3).all(),
                "paired donors",
            )
            for k, z in zip(p.SWAPS, (other, g.s.peer(other)), strict=True):
                out[k], steps[k] = exchange(x, z, axes["AC"])
        check(tuple(out) == p.arms(i), "residual order")
        return out, {}

    check(s.p.old is s.prev.p, "shared plan")
    with (
        patch.object(s.prev.p, "ARMS", p.arms(i)),
        patch.object(s.prev.p, "SOURCES", p.sources(i)),
        patch.object(s.prev, "movement", movement),
    ):
        states = s.capture(layer, t, i, vectors)
    j = p.TARGET
    a = states[p.NATIVE]["mid"][:, j]

    def compute(b, k):
        def write(value):
            z = b["mid"].clone()
            z[:, j] = value
            return s.inject(b, s.project(proj, z))

        z = b["mid"][:, j]
        cells = {"base": write(z)}
        check(cells["base"].cpu().equal(t["tails"][k]), "input replay")
        if k != p.NATIVE:
            cells["drop"] = write(a)
        if "zero" in p.cells(k):
            cells["zero"] = write(0)
        if "neg" in p.cells(k):
            cells.update(neg=write(-10), pos=write(10))
        if "orth.neg" in p.cells(k):
            with old.turn(proj, j):
                check(cells["zero"].equal(write(0)), "orthogonal zero")
                cells.update({"orth.neg": write(-10), "orth.pos": write(10)})

            def span(side):
                return cells[side + "neg"].double() - cells[side + "pos"].double()

            rotations["column." + k] = old.gram(span(""), span("orth."))
            check(write(z).equal(cells["base"]), "projection restoration")
        check(tuple(cells) == p.cells(k), "cell coverage")
        return {q: y.cpu() for q, y in cells.items()}

    t["cross"] = {k: compute(states[k], k) for k in (p.NATIVE, *p.sources(i))}
    t["record"].update(
        values={k: states[k]["mid"][:, j].tolist() for k in t["cross"]},
        steps=steps,
        rotations=rotations,
    )
    t["column"] = proj.weight[:, j].detach().cpu().clone()


def streams(start, end, j):
    return torch.cat(
        [
            z[:, 2048 * i : 2048 * (i + 1)]
            for i, z in enumerate(end if j & bit else start for bit in (1, 2, 4, 8))
        ],
        1,
    )


def grid(h, t, weights, mixer, score):
    a, b = m.parts(h, weights), m.parts(t, weights)
    rows = []
    for j in range(16):
        v = streams(h, t, j)
        value = v.reshape_as(a[0])
        rows.append(value)
    full = []
    for j, value in enumerate(rows):
        z = value.flatten(2)
        full.append(score(mixer(z)[:, 0]))
    parts = []
    for mask in range(64):
        u = m.blend(
            rows[mask & 15],
            (b if mask & 16 else a)[1],
            (b if mask & 32 else a)[2],
            weights[0],
        )
        if mask in (0, 63):
            check(
                u.equal(mixer((t if mask else h)[:, None])[:, 0]), "mixer decomposition"
            )
        parts.append(score(u))
    check(full[0] == parts[0] and full[15] == parts[63], "two path endpoints")
    return {"full": full, "parts": parts}


def proposals(w0, d):
    d = d.double() / d.double().norm()
    x = w0.double()
    u = x @ d
    step = -u[:, None] * d
    null = old.rotate(step)
    edits = {
        k: (x + v).to(w0.dtype)
        for k, v in (("joint", step), ("plus", null), ("minus", -null))
    }
    for k, j in (("A", 0), ("C", 1)):
        z = w0.clone()
        z[j] = edits["joint"][j]
        edits[k] = z
    realized = [edits[k].double() - x for k in ("joint", "plus", "minus")]
    return edits, {"projection": u.tolist(), "grams": old.gram(step, *realized)}


@contextmanager
def install(head, ids, edited):
    with torch.no_grad():
        saved = head.weight.index_select(0, ids)
        try:
            head.weight.index_copy_(0, ids, edited)
            check(head.weight.index_select(0, ids).equal(edited), "installed")
            yield
        finally:
            head.weight.index_copy_(0, ids, saved)
        check(head.weight.index_select(0, ids).equal(saved), "restored readout")


def raw(head, x):
    return head(x[:, None]).squeeze(1)


def pack(y, first, all_letters=False):
    check(y.shape[1] > 100000 and torch.isfinite(y).all(), "full vocabulary")
    values, top = y.float().topk(2)
    z = (
        y[:, 32:58]
        if all_letters
        else torch.cat((y[:, 32:36], y.gather(1, first[:, None])), 1)
    )
    return torch.cat([z.float(), top.float(), values], dim=1).tolist()


def edited_scores(head, vectors, d, first):
    ids = torch.tensor([32, 34], device=head.weight.device)
    w0 = head.weight.index_select(0, ids)
    check(head.bias is None and w0.dtype == torch.bfloat16, "readout")
    edits, geometry = proposals(w0, d)
    geometry["identity"] = g.iris.m.g.edit.digest(w0)
    data = {}
    for k, z in vectors.items():
        orig = raw(head, z)
        bank = {}
        for key in p.EDITS:
            with install(head, ids, edits[key]):
                y = raw(head, z)
            bank[key] = pack(y, first)
            if key == "A":
                check(y[:, 34].equal(orig[:, 34]), "only A")
            if key == "C":
                check(y[:, 32].equal(orig[:, 32]), "only C")
            if key == "joint":
                check(
                    all(
                        a[0] == q[0] and b[2] == q[2]
                        for a, b, q in zip(bank["A"], bank["C"], bank[key], strict=True)
                    ),
                    "joint rows",
                )
            y.index_copy_(1, ids, orig.index_select(1, ids))
            check(y.equal(orig), "others unchanged")
        check(raw(head, z).equal(orig), "vocabulary restored")
        data[k] = bank
    return data, geometry


def late(layer, lm, head, t):
    batch = t["b"][0]
    h = t["states"]["clean"].clone()
    first = batch["x"][:, 40].to(head.weight.device).long()
    check(
        first.min() >= 32 and first.max() < 58 and (batch["last"] == 63).all(),
        "first token",
    )
    mixer = lm.hyper_connection_mixer
    weights, _, _ = m.parameters(mixer)
    direction = t.pop("column").to(first.device).double()
    # The same shared column writes to four streams. Average their fixed RMS scales.
    direction *= 1 + weights[0].double().reshape(4, 2048).mean(0)
    saved = layer.mlp.experts
    layer.mlp.experts = w.prior.ReusePrefix(saved)

    def score(z):
        return pack(raw(head, z), first)

    def forward(tail):
        h[:, -1] = tail
        ref = {}
        with ExitStack() as stack:
            w.hooks(stack, layer, ref, 7, True)
            y = w.g.st.forward(layer, batch, h)
        writes = (
            w.product(ref["attn"], ref["attn_gain"]),
            w.product(ref["mlp"], ref["mlp_gain"]),
        )
        check(
            (h[:, -1].to(y.device) + writes[0] + writes[1]).equal(y[:, -1]),
            "residual endpoint",
        )
        return y, writes

    def mixed(y):
        return mixer(y[:, None])[:, 0]

    data, paths, z, core = {}, {}, {}, {}
    try:
        original, _ = forward(t["tails"][p.NATIVE])
        for k, arms in t.pop("cross").items():
            data[k] = {}
            for q, tail in arms.items():
                y, writes = forward(tail)
                check(y[:, :-1].equal(original[:, :-1]), "unchanged prefix")
                state = y[:, -1].clone()
                x = mixed(state)
                data[k][q] = pack(raw(head, x), first, True)
                if k == p.NATIVE and q == "base":
                    z["native"] = x
                if k == "core" and q in ("drop", "base", "neg", "pos"):
                    core[q] = (tail, state, writes)
                    z[q] = x
        for scenario, l, r in (("natural", "drop", "base"), ("fixed", "pos", "neg")):
            _, start, (a, b) = core[l]
            end = core[r][0].to(a.device) + a + b
            paths[scenario] = grid(start, end, weights, mixer, score)
            z["direct" if scenario == "natural" else "fixed"] = mixed(end)
        check(forward(t["tails"][p.NATIVE])[0].equal(original), "layer undo")
    finally:
        layer.mlp.experts = saved
    edits, geometry = edited_scores(head, {k: z[k] for k in p.READS}, direction, first)
    w.late_native(layer, lm, head, t)
    for k, r in data.items():
        v = t["out"]["scores"][k]
        check(
            r["base"]
            == [
                a + b + c
                for a, b, c in zip(v["letters"], v["top"], v["values"], strict=True)
            ],
            "full replay",
        )
    t["out"].update(cross=data, paths=paths, readout=edits, geometry=geometry)
    if t["frame"] % 4 == 3:
        print("verified frames", t["frame"] + 1, flush=True)


def run(dest, packed, source, folder, job):
    vectors = g.iris.r.data()
    hashes, _, _ = p.old.old.selection(p.ROOT)

    def operate(layer, slots):
        check(s.verify(layer, source) == hashes, "source matrices")
        inputs = [
            (
                t["states"]["clean"][:, -1].cpu().clone(),
                t["b"][0]["x"][:, 55].long().cpu(),
            )
            for t in slots
        ]
        for i, t in enumerate(slots):
            if i < 16:
                a, b = t["b"][0]["x"], slots[i ^ 8]["b"][0]["x"]
                check(
                    (a != b).sum() == 64 and (a[:, 55] != b[:, 55]).all(),
                    "donor token only",
                )
            prepare(layer, t, i, vectors, inputs)
            check(s.verify(layer, source) == hashes, "original columns")
            t["record"]["restored"] = hashes

    with (
        patch.object(g.base.fold, "Fold", g.PrefixFold),
        patch.object(w.prior, "late", late),
    ):
        g.base.execute(p, dest, packed, source, job, "aspen", 449, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
