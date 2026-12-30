"""Cross fixed wording sources, decompose direct writes and restore the actual head."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import pivot_beacon_gpu as beacon
from experiments.cale import pivot_sorrel as p
from experiments.cale import pivot_walnut_gpu as prev
from experiments.cale.causal_stats import check

prior = prev.prior
fold = prior.g.base.fold
native_step = fold.step
native_early = prior.g.s.early


@contextmanager
def trace(layer, slot, index):
    def last(x):
        return x[:, -1].contiguous().cpu()

    if not index:
        slot["trail"] = [last(slot["states"]["clean"])]
    trail = slot["trail"]
    check(len(trail) == 1 + 2 * index, "trace order")

    def grab(_, args):
        if len(trail) == 1 + 2 * index:
            trail.append(last(args[0]))

    with layer.mlp_hyper_connection.register_forward_pre_hook(grab):
        yield
    check(len(trail) == 2 + 2 * index, "attention residual")
    trail.append(last(slot["states"]["clean"]))


def step(g, layer, lm, head, i, t, counters):
    with trace(layer, t, i):
        native_step(g, layer, lm, head, i, t, counters)


def early(layer, t, i, plan, build):
    with trace(layer, t, 38):
        native_early(layer, t, i, plan, build)


def split(x, vector):
    u = prior.g.axis(vector)
    delta = prior.peer(x).double() - x.double()
    core = (delta @ u)[:, None] * u
    third = torch.zeros_like(delta)
    third[:, 6144:] = delta[:, 6144:]
    return core, third


def splice(bg, absolute):
    src = absolute.chunk(4, 1)
    return torch.cat((src[0], bg[:, 2048:4096], src[2], src[3]), 1)


def rotate(start, target, masks):
    turns = prior.lattice.rotate(
        start.unflatten(-1, (4, -1)), target.unflatten(-1, (4, -1))
    )
    variants = {"actual": target, **{k: v.flatten(-2) for k, v in turns.items()}}
    d = torch.stack([z.double() - start.double() for z in variants.values()], 1)
    d = d.unflatten(-1, (4, -1)).transpose(1, 2)
    gram = d @ d.transpose(-1, -2)
    totals = torch.stack([gram[use].sum(0) for use in masks])
    return variants, totals.tolist()


def paths(a, b):
    check(
        len(a) == len(b) == len(p.STEPS) + 1 and a[0].equal(b[0]),
        "identical starting token",
    )
    base = a[-1]
    origin = base.double()
    prev_delta = total = torch.zeros_like(origin)
    for key, x, y in zip(p.STEPS, a[1:], b[1:], strict=True):
        d = y.to(origin) - x.to(origin)
        diff = d - prev_delta
        total = total + diff
        yield key, (origin + diff).to(base.dtype), (origin + d).to(base.dtype)
        prev_delta = d
    check(
        (origin + total).to(base.dtype).equal(b[-1])
        and (b[-1].double() - total).to(base.dtype).equal(base),
        "direct decomposition and recovery",
    )


def reader(head, pair, vector, file, first, states, scores, raw, pack):
    idx = torch.tensor([ord(k) - 33 for k in pair], device=head.weight.device)
    rows = head.weight.index_select(0, idx)
    if first:
        check(not file.exists(), "fresh snapshot")
        save_file({"rows": rows.cpu()}, str(file))
    restored = load_file(str(file))["rows"].to(rows.device)
    check(restored.equal(rows), "saved rows")
    originals = {k: raw(states[k]) for k in p.STATES}
    u, v = beacon.predicted(vector), prev.axis3(vector)
    details = {}
    for name, x, y in zip(p.AXES, (u, v), (v, u), strict=True):
        unique = beacon.unit(x - (x @ y) * y)
        check(abs(unique @ y) < 1e-10, "orthogonal reader")
        edits, detail = beacon.variants(rows, unique)

        def project(z, axis=y):
            return float((z[0].double() - z[1].double()) @ axis / 2)

        details[name] = {
            "gram": detail["gram"]["erase"],
            "before": detail["projection"],
            "after": detail["after"]["erase"],
            "other_before": project(rows),
            "other_after": project(edits["erase"]),
        }
        try:
            for which, suffix in zip(p.VARIANTS, ("", "_plus", "_minus"), strict=True):
                change = edits["erase" + suffix]
                head.weight.index_copy_(0, idx, change)
                check(
                    head.weight.index_select(0, idx).equal(change), "row installation"
                )
                for key, before in originals.items():
                    z = raw(states[key])
                    scores[f"{name}.{which}.{key}"] = pack(z)
                    z.index_copy_(1, idx, before.index_select(1, idx))
                    check(z.equal(before), "unrelated logits")
        finally:
            head.weight.index_copy_(0, idx, restored)
        check(
            rows.equal(head.weight.index_select(0, idx))
            and all(raw(states[k]).equal(z) for k, z in originals.items()),
            "full restoration",
        )
    return details


class Experiment(prev.old.Experiment):
    def late(self, layer, lm, head, t):
        if t["frame"] % 8 == 0:
            self.waiting = []
        self.waiting.append(t)
        if len(self.waiting) < 8:
            return
        self.bank = []
        first = self.waiting[0]["b"][0]["x"][:, 40:56:3]
        for slot in self.waiting:
            batch = slot["b"][0]
            check(first.equal(batch["x"][:, 40:56:3]), "matched stems")
            _, ref = prior.pine.trial.capture(
                layer, batch, slot["states"]["clean"], None
            )
            x = slot["tails"][p.NATIVE].to(head.weight.device)
            trail = slot.pop("trail")
            check(trail[-1].equal(x.cpu()), "input to layer 39")
            self.bank.append((x, ref["attention"], ref["write"], trail))
        for slot in self.waiting:
            super().late(layer, lm, head, slot)
        self.waiting.clear()
        self.bank.clear()

    def measure(self, layer, mixer, i, refs, pack, logits, raw, initial):
        pair = p.PANELS[i // 8][:2]
        dev = initial.device
        ids = self.slot["b"][0]["x"][:, 55].to(dev)
        masks = [ids == ord(k) - 33 for k in pair]
        check(all(keep.sum() == 32 for keep in masks), "endings")
        vector = torch.tensor(
            prior.g.iris.r.data()[pair], dtype=torch.float64, device=dev
        )
        h = i % 8 // 2
        bank = self.bank[i % 2 :: 2]
        x, attn, write, trail = zip(*bank, strict=True)
        check(
            attn[h].equal(refs[0]["attention"]) and write[h].equal(refs[0]["write"]),
            "native replay",
        )
        core, third = zip(*(split(z, vector) for z in x), strict=True)

        def shifted(a, b, c):
            return (x[a].double() + core[b] + third[c]).to(x[a].dtype)

        def end(a, z):
            return z + attn[a] + write[a]

        def final(a, b, c):
            return end(a, shifted(a, b, c))

        def absolute(bg, src):
            return end(bg, splice(x[bg], shifted(src, 3, 3)))

        def series(a):
            z = shifted(a, 3, 3)
            return [*trail[a], z, z + attn[a], end(a, z)]

        host = end(h, x[h])
        projected = end(h, (x[h].double() + core[h]).to(x[h].dtype))
        pt = final(h, h, h)
        inputs = self.slot["states"]["clean"].clone()
        inputs[:, -1] = shifted(h, h, h)
        out, changed = prior.pine.trial.capture(
            layer, self.slot["b"][0], inputs, refs[0]
        )
        check(
            shifted(h, h, h).equal(prev.old.exchanges(x[h], vector)["plus3"])
            and (changed["z"] + write[h]).equal(pt)
            and logits(host).equal(initial),
            "locked skip",
        )
        states = {"host": host, "P": projected, "PT": pt}
        scores = {k: pack(logits(z)) for k, z in states.items()}
        scores.update(
            write=pack(logits(refs[0]["z"] + changed["write"])),
            joint=pack(logits(out[:, -1])),
        )
        for b in range(4):
            for c in range(4):
                scores[f"grid{h}{b}{c}"] = pack(logits(final(h, b, c)))
        streams = {}

        def edge(key, a, b, record=True):
            if record:
                scores[key + ".start"] = pack(logits(a))
            turns, streams[key] = rotate(a, b, masks)
            base = logits(a)
            for variant, z in turns.items():
                result = logits(z)
                fixed = (z == a).all(1)
                if fixed.any():
                    check(result[fixed].equal(base[fixed]), "stationary scores")
                scores[key + "." + variant] = pack(result)

        fixed = final(h, 3, 3)
        for d in p.CHANGES:
            g = h ^ d
            for k, t in (
                ("host", final(g, h, h)),
                ("P", final(h, g, h)),
                ("T", final(h, h, g)),
                ("all", final(g, g, g)),
            ):
                edge(k + str(d), pt, t)
            edge(f"fixed{d}", fixed, final(g, 3, 3))
            edge(f"background{d}", absolute(h, 3), absolute(g, 3))
            edge(f"absolute{d}", fixed, absolute(h, g))
        if h in p.TRACED:
            g = h ^ 3
            before = logits(fixed)
            for k, single, prefix in paths(series(h), series(g)):
                edge("single." + k, fixed, single, False)
                edge("prefix." + k, fixed, prefix, False)
            check(
                logits(prefix).equal(logits(final(g, 3, 3)))
                and before.equal(logits(final(h, 3, 3))),
                "full prefix and recovery",
            )
        mixed = {k: mixer(z[:, None])[:, 0] for k, z in states.items()}
        file = self.dest.parent / f"sorrel-{pair}-{self.job}.safetensors"
        details = reader(
            self.head, pair, vector, file, i % 16 == 0, mixed, scores, raw, pack
        )
        check(logits(host).equal(initial), "native restored")
        return {
            "routes": {
                "cross": {
                    "scores": scores,
                    "controls": {},
                    "streams": streams,
                    "readers": details,
                }
            }
        }


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    with patch.object(fold, "step", step), patch.object(prior.g.s, "early", early):
        prior.run(
            **vars(prior.g.iris.g.cli.cli().parse_args()),
            trial=Experiment,
            plan=p,
            key="sorrel",
        )
