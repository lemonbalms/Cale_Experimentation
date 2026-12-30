"""Screen 512 product channels, then restore fixed candidates on fresh lists."""

import json
import time
from contextlib import ExitStack
from unittest.mock import patch

import torch

from experiments.cale import full, lab_plan, pack_model, preflight
from experiments.cale import pivot_juniper as p
from experiments.cale import pivot_larch_gpu as prev
from experiments.cale.causal_stats import check

oak, g, w = prev.oak, prev.g, prev.w
alder = prev.alder


def verify(layer, source):
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    hashes = {}
    for key in ("gate_proj", "up_proj", "down_proj", "shared_expert_gate"):
        name = key if key == "shared_expert_gate" else "shared_expert." + key
        actual = layer.mlp.get_submodule(name)
        raw = pack_model.tensor(
            source, index, f"{preflight.PREFIX}39.mlp.{name}.weight"
        )
        check(
            actual.bias is None
            and raw.dtype == actual.weight.dtype == torch.bfloat16
            and actual.weight.cpu().equal(raw),
            "39 original matrices",
        )
        hashes[key] = oak.fit.digest(raw)
    return hashes


def capture(layer, batch, h, donor):
    expert = layer.mlp.shared_expert
    fields = {}

    def last(value):
        return value.reshape(64, 64, 512)[:, -1].contiguous()

    def grab(key):
        def tap(_, args, out):
            fields[key] = last(expert.act_fn(out) if key == "act" else out)

        return tap

    def read(_, args, out):
        fields["mid"] = last(args[0])

    with ExitStack() as stack:
        stack.enter_context(expert.gate_proj.register_forward_hook(grab("act")))
        stack.enter_context(expert.up_proj.register_forward_hook(grab("up")))
        stack.enter_context(expert.down_proj.register_forward_hook(read))
        y, ref = prev.capture(layer, batch, h, donor)
    check(
        fields["mid"].equal(fields["act"] * fields["up"])
        and alder.s.project(expert.down_proj, fields["mid"]).equal(ref["shared"]),
        "39 product identity",
    )
    return y, {**ref, **fields}


def write(ref, value, gate):
    return w.product(ref["routed"] + value * gate.sigmoid(), ref["mlp_gain"])


def screen(proj, mixer, x, y, delta, ending):
    check((ending == 34).sum() == 32 and (ending == 32).sum() == 32, "AC screen")

    def measure(mid):
        v = proj(mid.flatten(0, 1)).reshape(64, 64, 2048)
        z = x["z"] + write(x, v, x["gate"])
        mixed = mixer(z.reshape(4096, 1, 8192))[:, 0]
        return (mixed.double() @ delta).reshape(64, 64)[:, ending == 34]

    out = {}
    for name, a, b in (("open", y, x), ("remove", x, y)):
        base = measure(b["mid"].repeat(64, 1, 1))
        check((base == base[0]).all(), "batched ranking identity")
        change = []
        for i in range(0, 512, 64):
            values = measure(alder.s.single_grid(a["mid"], b["mid"], i))
            change.append((values - base).sum(1))
        effects = torch.cat(change) * (1 if name == "open" else -1)
        check(torch.isfinite(effects).all() and effects.shape == (512,), "channel scan")
        out[name] = effects.tolist()
    return out


def substitutions(x, y, ids):
    def take(base, other):
        v = base.clone()
        v[:, ids] = other[:, ids]
        return v

    a, b = x["mid"], y["mid"]
    opened = take(a, b)
    omitted = take(b, a)
    check(take(opened, a).equal(a) and take(omitted, b).equal(b), "product restoration")
    return (
        opened,
        omitted,
        take(x["act"], y["act"]) * x["up"],
        x["act"] * take(x["up"], y["up"]),
    )


def grid(proj, x, y, sets, observe):
    def change(mid):
        return write(x, alder.s.project(proj, mid), x["gate"])

    native = x["write"]
    check(change(x["mid"]).equal(native), "exact native")
    data = {}

    def push(name, v):
        data[name] = observe(x["z"] + v)

    push("native", native)
    push("product", change(y["mid"]))
    push("gate", write(x, x["shared"], y["gate"]))
    push("both", write(x, y["shared"], y["gate"]))
    gram = {}
    for key, ids in sets.items():
        changed = substitutions(x, y, ids)
        vectors = list(map(change, changed))
        turns, gram[key] = g.s.rotate(native, vectors[0])
        for label, v in zip(
            p.STEPS, (*vectors, turns["plus"], turns["minus"]), strict=True
        ):
            push(key + "." + label, v)
    check(
        tuple(data) == p.CELLS and observe(x["z"] + native) == data["native"],
        "replayed channel grid",
    )
    return {"scores": data, "rotations": gram}


def synchronize(folder, job, scan):
    paths = [folder / f"screen-{i}.json" for i in range(3)]
    check(not paths[job].exists(), "new screen")
    full.dump(paths[job], {"job": job, "pairs": p.spec()["pairs"], "rows": scan})
    start = time.monotonic()
    while not all(f.is_file() for f in paths):
        check(time.monotonic() - start < 900, "missing screen worker")
        time.sleep(1)
    raw = [json.loads(f.read_bytes()) for f in paths]
    check(
        all(
            x["job"] == i and x["pairs"] == p.spec()["pairs"] for i, x in enumerate(raw)
        ),
        "screen manifest",
    )
    selection = p.select([x["rows"] for x in raw])
    print("screen sealed", lab_plan.digest(selection), flush=True)
    return selection


class Experiment:
    def __init__(self, source, folder, job):
        self.source, self.folder, self.job = source, folder, job
        self.scan = []
        self.weights = None
        self.selection = None
        self.index = 0
        self.artifacts = oak.fit.read(folder)

    def late(self, layer, lm, head, t):
        i = self.index
        check(i == t["frame"], "screen precedes holdout")
        self.index += 1
        if i == 0:
            self.weights = verify(layer, self.source)
        rows, undo, info = self.artifacts
        dev = head.weight.device
        check(oak.fit.digest(head.weight[34]) == info["row"], "same C row")
        edits = {
            k: (v, u)
            for k, v, u in zip(oak.p.EDITS, rows.to(dev), undo.to(dev), strict=True)
        }
        first = t["b"][0]["x"][:, 40].to(dev).long()
        mixer = lm.hyper_connection_mixer
        proj = layer.mlp.shared_expert.down_proj

        def observe(value):
            scores = alder.score(head, mixer(value[:, None])[:, 0], first, edits)
            return [[q[2], *q[9:12]] for q in scores]

        def forward(tail, donor=None):
            h = t["states"]["clean"].clone()
            h[:, -1] = tail
            return capture(layer, t["b"][0], h, donor)

        extras = {"matrices": self.weights}
        carry = t.pop("carry")
        if i < 16:
            saved = layer.mlp.experts
            layer.mlp.experts = w.prior.ReusePrefix(saved)
            try:
                full0, x = forward(t["tails"][p.NATIVE])
                if i < 8:
                    y, b = forward(carry["pulse"])
                    check(y[:, :-1].equal(full0[:, :-1]), "prefix")
                    delta = head.weight[34].double() - edits["protected"][0].double()
                    trial = screen(
                        proj, mixer, x, b, delta, t["b"][0]["x"][:, 55].to(dev)
                    )
                    self.scan.append(trial)
                    extras["screen"] = trial
                    if i == 7:
                        self.selection = synchronize(self.folder, self.job, self.scan)
                else:
                    sets = self.selection["sets"]
                    extras["selected"] = lab_plan.digest(self.selection)
                    extras["channels"] = {}
                    for path in p.PATHS:
                        sources = {}
                        for k in p.SOURCES:
                            y, b = forward(carry[k], None if path == "both" else x)
                            check(y[:, :-1].equal(full0[:, :-1]), "prefix")
                            sources[k] = grid(proj, x, b, sets, observe)
                        extras["channels"][path] = sources
                restored, back = forward(t["tails"][p.NATIVE])
                check(
                    restored.equal(full0)
                    and all(back[k].equal(v) for k, v in x.items()),
                    "39 undo",
                )
            finally:
                layer.mlp.experts = saved
        alphabet = {}
        evaluate = oak.evaluate

        def measure(head, z, first, bank, k, state):
            result = evaluate(head, z, first, bank, k, state)
            if k == p.NATIVE or (k == "pulse" and state == "live"):
                raw = oak.a.pack(oak.a.raw(head, z), first, True)
                check(
                    all(
                        v[:4] == a[:4] and v[-4:] == a[-4:]
                        for v, a in zip(result["original"], raw, strict=True)
                    ),
                    "alphabet replay",
                )
                alphabet[k] = raw
            return result

        with patch.object(oak, "evaluate", measure):
            oak.late(layer, lm, head, t, self.artifacts)
        check(len(alphabet) == 2, "alphabet")
        if i in (7, 15, 23):
            check(verify(layer, self.source) == self.weights, "matrix restoration")
        t["out"].update(alphabet=alphabet, **extras)


def run(dest, packed, source, folder, job):
    alder.wide.frozen(folder)
    exp = Experiment(source, folder, job)
    execute = g.base.execute

    def apply(plan, out, packed, source, job, key, idx, prior, operate):
        check(plan is oak.p and key == "oak" and idx == 453, "same intervention")
        with patch.object(w.prior, "late", exp.late):
            return execute(p, out, packed, source, job, "juniper", 465, prior, operate)

    with (
        patch.object(g.base, "execute", apply),
        patch.object(oak, "prepare", prev.prepare),
    ):
        oak.run(dest, packed, source, folder, job)


if __name__ == "__main__":
    run(**vars(g.iris.g.cli.cli().parse_args()))
