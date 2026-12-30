"""Transfer actual matrix edits, restore, and replay all four layer-39 paths."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from experiments.cale import pivot_birch_gpu as before
from experiments.cale import pivot_willow as p
from experiments.cale.causal_stats import check

s, g, w, old = before.s, before.g, before.w, before.prior


@contextmanager
def change(proj, index, row):
    with torch.no_grad():
        saved = proj.weight[index].clone()
        try:
            proj.weight[index].copy_(row)
            check(proj.weight[index].equal(row), "physical edit")
            yield
        finally:
            proj.weight[index].copy_(saved)
        check(proj.weight[index].equal(saved), "restored row")


def projection(proj, x):
    return proj(x.repeat(64, 1))[:64].clone()


def variants(h, x, edits, original):
    proposals = {}
    gram = []
    i = p.TARGET
    for index, proj in enumerate((h.gate_proj, h.up_proj)):
        source = proj.weight[i].clone()
        base = projection(proj, x)
        check(base.equal(original[index]), "row baseline")
        deltas = []
        for name, d in edits.items():
            delta = torch.tensor(d[index], dtype=torch.float64, device=x.device)
            new = (source.double() + delta).to(source.dtype)
            deltas.append(new.double() - source.double())
            with change(proj, i, new):
                y = projection(proj, x)
                check(
                    y[:, :i].equal(base[:, :i])
                    and y[:, i + 1 :].equal(base[:, i + 1 :]),
                    "isolation",
                )
                proposals.setdefault(name, []).append(y[:, i])
            check(projection(proj, x).equal(base), "functional restoration")
        stack = torch.stack(deltas)
        gram.append((stack @ stack.T).tolist())
    return proposals, gram


def edited(h, x, b, edits, cells):
    i = p.TARGET
    gate = projection(h.gate_proj, x)
    up = projection(h.up_proj, x)
    check(h.act_fn(gate).equal(b["act"]) and up.equal(b["up"]), "operands")
    proposals, gram = variants(h, x, edits, (gate, up))

    def response(a, b):
        act = h.act_fn(a)
        return torch.stack((a, b, act, act * b), dim=1)

    original = response(gate[:, i], up[:, i])
    check(original[:, 3].equal(b["mid"][:, i]), "product")
    observed = {"original": original.tolist()}

    def write(v):
        z = b["mid"].clone()
        z[:, i] = v
        return s.inject(b, s.project(h.down_proj, z))

    zero = torch.zeros_like(gate[:, i])
    cells["zero"] = write(zero)
    # Physical joint replay, not just a computation from two single-row runs.
    for mode in ("zero", *p.MODES):
        weights = []
        for idx, proj in enumerate((h.gate_proj, h.up_proj)):
            raw = proj.weight[i]
            if mode == "zero":
                new = torch.zeros_like(raw)
            else:
                new = (
                    raw.double()
                    + torch.tensor(
                        edits[mode][idx], device=x.device, dtype=torch.float64
                    )
                ).to(raw.dtype)
            weights.append(new)
        with change(h.gate_proj, i, weights[0]):
            if mode == "zero":
                check(s.inject(b, projection(h, x)).equal(cells["zero"]), "zero gate")
            with change(h.up_proj, i, weights[1]):
                joint = s.inject(b, projection(h, x))
        if mode == "zero":
            with change(h.up_proj, i, weights[1]):
                check(s.inject(b, projection(h, x)).equal(cells["zero"]), "zero up")
            with old.ablate(h.down_proj, h.down_proj.weight.detach().clone(), [i]):
                check(
                    s.inject(b, s.project(h.down_proj, b["mid"])).equal(joint)
                    and joint.equal(cells["zero"]),
                    "zero down",
                )
        else:
            a, c = proposals[mode]
            out = response(a, c)
            observed[mode] = out.tolist()
            cells[mode + ".gate"] = write(out[:, 2] * up[:, i])
            cells[mode + ".up"] = write(original[:, 2] * c)
            cells[mode + ".both"] = joint
            check(joint.equal(write(out[:, 3])), "joint projection")
        check(projection(h, x).equal(b["shared"]), "full branch restored")
    return observed, gram


def prepare(layer, t, i, vectors, groups, edits):
    h = layer.mlp.shared_expert
    inputs = []

    def save(_, args):
        inputs.append(before.last(args[0]))

    with h.register_forward_pre_hook(save):
        states = old.states_and_controls(layer, t, i, vectors)
    check(
        inputs[0].equal(inputs[-1]) and len(inputs) == len(p.ARMS) + 1, "input capture"
    )
    a = states[p.NATIVE]
    bank = {}
    params = {}
    for key in (p.NATIVE, *p.SOURCES):
        b = states[key]

        def write(z, b=b):
            return s.inject(b, s.project(h.down_proj, z))

        cells = {"15": s.inject(b, b["shared"])}
        if key in p.LEVELS:
            cells["value"] = s.inject(b, a["shared"])
        if key != p.NATIVE:
            for verb, base, other in (("drop", b, a), ("keep", a, b)):
                for k, idx in groups.items():
                    label = verb + "." + k
                    if label in p.arms(key):
                        cells[label] = write(
                            old.replace(base["mid"], other["mid"], idx)
                        )
        if key in p.LEVELS:
            cells["clamp.gate"] = write(
                old.replace(b["act"], a["act"], groups["one"]) * b["up"]
            )
            cells["clamp.up"] = write(
                old.replace(b["up"], a["up"], groups["one"]) * b["act"]
            )
            turns = {}
            for k in p.ROTATE:
                rot, turns[k] = g.s.rotate(cells["15"], cells[k])
                cells.update({k + "." + name: v for name, v in rot.items()})
            t["record"]["rotations"][key] = turns
        if key not in p.SOURCES or key in p.LEVELS:
            params[key], gram = edited(h, inputs[p.ARMS.index(key)], b, edits, cells)
            check(
                t["record"].setdefault("gram", gram) == gram, "same weights all states"
            )
        check(
            tuple(cells) == p.arms(key) and cells["15"].cpu().equal(t["tails"][key]),
            "cross inventory",
        )
        bank[key] = {k: v.cpu() for k, v in cells.items()}
    t["cross"] = bank
    t["record"].update(responses=params, calibration=p.CALIBRATION)


def late(layer, lm, head, t):
    batch = t["b"][0]
    h = t["states"]["clean"].clone()
    first = (batch["x"][:, 40] - 32).tolist()
    check(
        min(first) >= 0 and max(first) < 26 and (batch["last"] == 63).all(), "positions"
    )
    grid = layer.mlp.experts
    layer.mlp.experts = w.prior.ReusePrefix(grid)
    ref = {}
    bank = t.pop("cross")
    results = {}

    def forward(mask, record=None):
        with ExitStack() as stack:
            w.hooks(
                stack,
                layer,
                ref if record is None else record,
                mask,
                record is not None,
            )
            y = w.g.st.forward(layer, batch, h)
        if record is not ref:
            check(y[:, :-1].equal(original[:, :-1]), "prefix")
        return y

    def read(z):
        x = lm.hyper_connection_mixer(z[:, None])[:, 0]
        return s.prev.compact(g.iris.m.score(head, x), t["panel"], first)

    try:
        original = forward(7, ref)
        fixed_attn = w.product(ref["attn"], ref["attn_gain"])
        fixed_mlp = w.product(ref["mlp"], ref["mlp_gain"])
        for k, cells in bank.items():
            results[k] = {}
            for name, tail in cells.items():
                h[:, -1] = tail
                live = {}
                y = forward(7, live)[:, -1]
                attn = w.product(live["attn"], live["attn_gain"])
                start = tail.to(attn.device)
                check(
                    (start + attn + w.product(live["mlp"], live["mlp_gain"])).equal(y),
                    "full 39",
                )
                held = start + fixed_attn + fixed_mlp
                attention = start + attn + fixed_mlp
                mlp = forward(4)[:, -1]
                if name == "15":
                    check(
                        forward(0)[:, -1].equal(held)
                        and forward(2)[:, -1].equal(attention),
                        "cross replay",
                    )
                results[k][name] = [read(v) for v in (held, attention, mlp, y)]
        h[:, -1] = t["tails"][p.NATIVE]
        check(forward(7).equal(original), "layer restoration")
    finally:
        layer.mlp.experts = grid
    w.late_native(layer, lm, head, t)
    scores = t["out"]["scores"]
    check(
        all(
            results[k]["15"][3] == s.prev.compact(scores[k], t["panel"], first)
            for k in bank
        ),
        "open scores",
    )
    t["out"].update(cross=results)
    if t["frame"] % 4 == 3:
        print("verified frames", t["frame"] + 1, flush=True)


def run(dest, packed, source, folder, job):
    vectors = g.iris.r.data()
    hashes, edits, groups = p.selection(p.ROOT)

    def operate(layer, slots):
        check(s.verify(layer, source) == hashes, "verified source")
        for i, t in enumerate(slots):
            prepare(layer, t, i, vectors, groups, edits)
            t["record"]["restored"] = s.verify(layer, source)
            check(t["record"]["restored"] == hashes, "checkpoint replay")

    with (
        patch.object(g.base.fold, "Fold", g.PrefixFold),
        patch.object(w.prior, "late", late),
    ):
        g.base.execute(p, dest, packed, source, job, "willow", 441, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
