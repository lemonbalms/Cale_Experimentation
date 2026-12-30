"""Run genuine signed write, crossed layer-39, and post-mixer interventions."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from experiments.cale import pivot_maple as p
from experiments.cale import pivot_willow_gpu as prev
from experiments.cale.causal_stats import check

g, s, w = prev.g, prev.s, prev.w


def rotate(v):
    x = v.unflatten(-1, (-1, 2))
    return torch.stack((x[..., 1], -x[..., 0]), -1).flatten(-2)


def signed(a, b):
    def use(x, y):
        return torch.where(x < 0, -y.abs(), y.abs())

    return {"drop": a, "sign": use(b, a), "size": use(a, b)}


@contextmanager
def turn(proj, j):
    with torch.no_grad():
        src = proj.weight[:, j].clone()
        new = rotate(src)
        check(
            src.double().dot(new.double()) == 0
            and src.double().square().sum() == new.double().square().sum(),
            "column geometry",
        )
        try:
            proj.weight[:, j].copy_(new)
            check(proj.weight[:, j].equal(new), "perpendicular column")
            yield
        finally:
            proj.weight[:, j].copy_(src)
        check(proj.weight[:, j].equal(src), "column restoration")


def gram(*moves):
    x = torch.stack(moves, 1).double()
    return (x @ x.transpose(1, 2)).tolist()


def prepare(layer, t, i, vectors):
    proj = layer.mlp.shared_expert.down_proj
    states = prev.old.states_and_controls(layer, t, i, vectors)
    j = p.TARGET
    a = states[p.NATIVE]["mid"][:, j]

    def compute(b, k):
        z = b["mid"][:, j]

        def write(value):
            m = b["mid"].clone()
            m[:, j] = value
            return s.inject(b, s.project(proj, m))

        cells = {"base": write(z)}
        check(cells["base"].cpu().equal(t["tails"][k]), "native write")
        if k in p.CONTEXTS:
            cells.update(invert=write(-z), zero=write(0))

            def levels(d):
                for scale in p.SCALES:
                    for side, value in zip(p.SIGNS, (-scale, scale), strict=True):
                        cells[f"{d}.{scale}.{side}"] = write(value)

            levels("real")
            with turn(proj, j):
                check(write(0).equal(cells["zero"]), "zero invariant")
                levels("orth")
            check(write(z).equal(cells["base"]), "restored output")

            def span(d, r):
                return cells[f"{d}.{r}.neg"].double() - cells[f"{d}.{r}.pos"].double()

            t["record"]["rotations"][k] = {
                str(r): gram(span("real", r), span("orth", r)) for r in p.SCALES
            }
            if k != p.NATIVE:
                for label, v in signed(a, z).items():
                    cells[label] = write(v)
        else:
            cells["drop"] = write(a)
        check(tuple(cells) == p.arms(k), "write inventory")
        return {label: v.cpu() for label, v in cells.items()}

    t["cross"] = {k: compute(states[k], k) for k in (p.NATIVE, *p.SOURCES)}
    t["record"]["values"] = {k: states[k]["mid"][:, j].tolist() for k in t["cross"]}


def mix(base, other, m):
    # Each message has already been calculated on its own path.
    def x(k):
        return (other if m & p.MESSAGES[k] else base)[k]

    return x("carry") + x("attention") + w.product(x("routed") + x("shared"), x("gain"))


def adjust(x, d, target):
    diff = target - x.double() @ d
    return diff[:, None] * d[None, :] / d.dot(d)


def intervene(head, states, panel, score):
    left, right = [ord(c) - 33 for c in panel]
    d = head.weight[right].double() - head.weight[left].double()
    check(
        head.bias is None and d.dot(d) > 0 and d.dot(rotate(d)).abs() < 1e-10,
        "head axis",
    )
    summary = {}
    for target in p.TARGETS:
        results = {}
        for path, (x, y) in states.items():
            delta = adjust(x, d, target)
            check(
                torch.allclose(
                    (x.double() + delta) @ d,
                    torch.full_like(x[:, 0], target, dtype=torch.float64),
                    atol=1e-8,
                    rtol=0,
                ),
                "margin",
            )
            orth = rotate(delta)
            rows = {}
            steps = []
            for kind, dv in (("match", delta), ("plus", orth), ("minus", -orth)):
                z = (x.double() + dv).to(x.dtype)
                v = (y.double() + dv).to(y.dtype)
                rows[kind] = [score(z), score(v)]
                steps.extend((z.double() - x.double(), v.double() - y.double()))
            results[path] = {
                "scores": rows,
                "grams": gram(*steps),
                "ideal": delta.square().sum(1).tolist(),
            }
        summary[str(target)] = results
    return summary


def late(layer, lm, head, t):
    batch = t["b"][0]
    h = t["states"]["clean"].clone()
    first = (batch["x"][:, 40] - 32).tolist()
    check(
        min(first) >= 0 and max(first) < 26 and (batch["last"] == 63).all(), "positions"
    )
    grid = layer.mlp.experts
    layer.mlp.experts = w.prior.ReusePrefix(grid)
    bank = t.pop("cross")
    scores, split, messages, margins = {}, {}, {}, {}
    ref = {}

    def forward(tail, hold=False, save=False):
        h[:, -1] = tail
        captured = {}

        def hook(k):
            def store(_, args, out):
                captured[k] = out.reshape(64, 64, -1)[:, -1].contiguous()

            return store

        with ExitStack() as stack:
            if hold:
                w.hooks(stack, layer, ref, 4, False)
            if save:
                w.hooks(stack, layer, captured, 7, True)
                for mod, key in (
                    (layer.mlp.shared_expert, "value"),
                    (layer.mlp.shared_expert_gate, "gate"),
                    (layer.mlp.experts, "routed"),
                ):
                    stack.enter_context(mod.register_forward_hook(hook(key)))
            y = w.g.st.forward(layer, batch, h)
        if ref:
            check(y[:, :-1].equal(original[:, :-1]), "prefix")
        if save:
            z = captured
            z.update(
                carry=h[:, -1].clone().to(y.device),
                attention=w.product(z["attn"], z["attn_gain"]),
                gain=z["mlp_gain"],
                shared=z["value"] * z["gate"].sigmoid(),
            )
            check(
                (z["routed"] + z["shared"]).equal(z["mlp"])
                and mix(z, z, 0).equal(y[:, -1]),
                "39 decomposition",
            )
            if hold:
                check(z["attention"].equal(ref["attention"]), "attention clamp")
        return y, captured

    def mixer(z):
        return lm.hyper_connection_mixer(z[:, None])[:, 0]

    def score(x):
        return s.prev.compact(g.iris.m.score(head, x), t["panel"], first)

    def read(y):
        return score(mixer(y))

    def paths(live, held):
        def choose(m):
            # Attention is conditioned first, then any enabled MLP terms.
            b = live if m & 1 else held
            return mix(ref, b, 1 | (m << 1))

        a = [choose(m) for m in range(16)]
        check(
            a[14].equal(mix(held, held, 0)) and a[15].equal(mix(live, live, 0)),
            "conditional endpoints",
        )
        return a

    try:
        original, ref = forward(t["tails"][p.NATIVE], save=True)
        for k, cells in bank.items():
            scores[k] = {}
            saved = {}
            for label, tail in cells.items():
                full = k in p.LEVELS and label in p.REFERENCES
                out, z = forward(tail, save=full)
                scores[k][label] = read(out[:, -1])
                if full:
                    _, clamp = forward(tail, hold=True, save=True)
                    a = paths(z, clamp)
                    with ExitStack() as stack:
                        w.hooks(stack, layer, ref, 0, False)
                        check(
                            w.g.st.forward(layer, batch, h)[:, -1].equal(a[0]),
                            "bypass replay",
                        )
                    saved[label] = z, a
            if k in p.LEVELS:
                b, ab = saved["base"]
                c, ac = saved["drop"]
                split[k] = {
                    label: [read(y) for y in saved[label][1]] for label in p.REFERENCES
                }
                messages[k] = [read(mix(c, b, m)) for m in range(32)]
                margins[k] = intervene(
                    head,
                    {
                        "held": (mixer(ab[0]), mixer(ac[0])),
                        "live": (mixer(ab[15]), mixer(ac[15])),
                    },
                    t["panel"],
                    score,
                )
                check(
                    messages[k][0] == scores[k]["drop"]
                    and messages[k][-1] == scores[k]["base"],
                    "messages",
                )
        check(forward(t["tails"][p.NATIVE])[0].equal(original), "restored layer")
    finally:
        layer.mlp.experts = grid
    w.late_native(layer, lm, head, t)
    check(
        all(
            scores[k]["base"]
            == s.prev.compact(t["out"]["scores"][k], t["panel"], first)
            for k in scores
        ),
        "score replay",
    )
    t["out"].update(cross=scores, split=split, messages=messages, margins=margins)
    if t["frame"] % 4 == 3:
        print("verified frames", t["frame"] + 1, flush=True)


def run(dest, packed, source, folder, job):
    vectors = g.iris.r.data()
    hashes, _, _ = p.old.selection(p.ROOT)

    def operate(layer, slots):
        check(s.verify(layer, source) == hashes, "source")
        for i, t in enumerate(slots):
            prepare(layer, t, i, vectors)
            t["record"]["restored"] = s.verify(layer, source)
            check(t["record"]["restored"] == hashes, "columns restored")

    with (
        patch.object(g.base.fold, "Fold", g.PrefixFold),
        patch.object(w.prior, "late", late),
    ):
        g.base.execute(p, dest, packed, source, job, "maple", 445, "lattice", operate)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
