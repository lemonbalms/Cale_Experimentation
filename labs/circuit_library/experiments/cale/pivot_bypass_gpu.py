"""Trace all terminal write combinations with the product held fixed in either state."""

import json
from contextlib import ExitStack

import torch

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_atlas_gpu as grid
from experiments.cale import pivot_bypass as p
from experiments.cale import pivot_carry_gpu as carry
from experiments.cale import pivot_splithead_gpu as g
from experiments.cale.causal_stats import check


def bit(bits, j):
    return (bits >> j) & 1


def mix(expert, shared, gate, gain):
    combined = expert + torch.sigmoid(gate) * shared
    return (combined[:, :, None] * gain[:, None, :]).transpose(1, 2).flatten(1)


def capture(layer, b, h, i, mode, *, override=None):
    att = {}

    def replace(_, args):
        x = args[0].clone()
        check((h[:, -1].to(x.device) + att["a"]).equal(x[:, -1]), "control origin")
        x[:, -1] = override
        return (x,)

    def before(_, args):
        return (g.exchange(args[0], mode),)

    def gain(_, args, out):
        att["g"] = out[2]

    def attention(_, args, out):
        value = out[0] if isinstance(out, tuple) else out
        att["a"] = carry.write(value, att.pop("g")).contiguous()

    def shared(_, args):
        att["input"] = args[0].reshape(64, 64, 512)[:, -1].clone()

    with ExitStack() as stack:
        if override is not None:
            check(i == 38 and mode == "clean", "source intervention")
            stack.enter_context(
                layer.mlp_hyper_connection.register_forward_pre_hook(replace)
            )
        if i == 38 and mode != "clean":
            stack.enter_context(
                layer.linear_attn.out_proj.register_forward_pre_hook(before)
            )
        op = layer.linear_attn if i == 38 else layer.self_attn
        stack.enter_context(layer.attn_hyper_connection.register_forward_hook(gain))
        stack.enter_context(op.register_forward_hook(attention))
        if i == 39:
            stack.enter_context(
                layer.mlp.shared_expert.down_proj.register_forward_pre_hook(shared)
            )
        cache = grid.capture(layer, stack)
        y = g.st.forward(layer, b, h)
    out = {k: v.reshape(64, -1).contiguous() for k, v in cache.items()}
    out.update(att)
    out["final"] = y[:, -1].clone()
    expected = h[:, -1].to(y.device) + out["a"] if override is None else override
    check(expected.equal(out["state"]), "attention replay")
    check(g.plane.states(out, out["shared"]).equal(out["final"]), "mlp replay")
    return y, out


class Circuit:
    def __init__(self, start, early, late, weight):
        self.start = start
        self.buffers = {1: early, 3: late}
        self.columns = {}
        for pin in p.PINS:
            for source in p.PINS:
                buf = late[source]
                x = buf["input"].clone()
                x[:, 241] = late[pin]["input"][:, 241]
                z = g.edit.project(x, weight)
                if pin == source:
                    check(z.equal(buf["shared"]), "native projection")
                self.columns[pin, source] = z
        self.writes = {}
        for j in p.INDICES:
            for s in p.PINS:
                for pin in p.PINS:
                    buf = self.buffers[j][s]
                    q = self.component(pin, j, s * 15)
                    self.writes[pin, j - 1, s] = buf["a"]
                    self.writes[pin, j, s] = q
                    if pin == s or j == 1:
                        check(
                            (buf["state"] + q).equal(buf["final"]), "component replay"
                        )
        for s in p.PINS:
            check(self.state(s, s * 15).equal(late[s]["final"]), "joint replay")

    def pieces(self, pin, j, bits):
        data = self.buffers[j]
        return (
            data[bit(bits, 0)]["expert"],
            self.columns[pin, bit(bits, 1)] if j == 3 else data[bit(bits, 1)]["shared"],
            data[bit(bits, 2)]["gate"],
            data[bit(bits, 3)]["gain"],
        )

    def component(self, pin, j, bits):
        return mix(*self.pieces(pin, j, bits))

    def operands(self, pin, bits, split=None, choice=None):
        return [
            self.component(pin, j, choice)
            if split == j
            else self.writes[pin, j, bit(bits, j)]
            for j in range(4)
        ]

    def state(self, pin, bits, split=None, choice=None):
        return replay(self.start, self.operands(pin, bits, split, choice))


def replay(start, writes):
    y = start
    for x in writes:
        y = y + x
    return y


def score(lm, head, x):
    last = {"last": torch.zeros(64, device=x.device, dtype=torch.long)}
    return g.base.output(lm, head, x[:, None], last)


def survey(lm, head, circuit):
    return {key: score(lm, head, circuit.state(*code)) for key, code in p.codes()}


def step(layer, lm, head, i, t, read=survey):
    if i < 38:
        g.port.step(layer, lm, head, i, t)
        return
    check(layer.ple is None, "late PLE")
    b, rb = t["b"]
    native = t["states"]["clean"]
    rotation = g.st.forward(layer, rb, t["roll"])
    t["roll"] = rotation.cpu()
    buffers = []
    clean = None
    for j, label in enumerate(("clean", "h5", "undo")):
        x = native.clone()
        if i == 39:
            x[:, -1] = t["early"][j % 2]["final"].cpu()
        y, data = capture(layer, b, x, i, label)
        if j == 0:
            clean = y
            check(y.roll(17, 0).equal(rotation), "native rotation")
            if i == 39:
                answer = score(lm, head, y[:, -1])
                shuffled = score(lm, head, rotation[:, -1])
                check(
                    all(v[-17:] + v[:-17] == shuffled[k] for k, v in answer.items()),
                    "rotated vocabulary",
                )
        check(y[:, :-1].equal(clean[:, :-1]), "same prefix")
        if j == 2:
            check(
                y.equal(clean) and all(v.equal(buffers[0][k]) for k, v in data.items()),
                "full restoration",
            )
        else:
            buffers.append(data)
    if i == 38:
        t["start"] = native[:, -1].clone()
        t["early"] = [{k: v.cpu() for k, v in d.items()} for d in buffers]
        t["states"] = {"clean": clean.cpu()}
    else:
        early = [{k: v.cuda() for k, v in d.items()} for d in t.pop("early")]
        c = Circuit(
            t.pop("start").cuda(),
            early,
            buffers,
            layer.mlp.shared_expert.down_proj.weight,
        )
        t["out"] = read(lm, head, c)


def anchors(prior):
    h = prior["arms"]["h5"]
    return {
        "0.0": prior["arms"]["clean"]["scores"],
        "1.15": h["scores"],
        "0.15": h["local"]["repair.both"],
        "1.0": h["local"]["insert.both"],
    }


def run(dest, packed, source, folder, job):
    path = dest / f"bypass-{job}.json"
    prior = p.ROOT / f"pivot-391/bilinear-{job}.json"
    ref = preflight.read(prior)
    check(
        dest.name == "pivot-393"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-bypass-inputs.json") == p.spec(),
        "manifest",
    )
    check(ref["spec"] == p.prev.spec() and ref["job"] == job, "prior")

    def prompts(tok):
        inputs = [
            p.prev.prev.encode(tok, words, label) for words, label in p.prev.layout(job)
        ]
        check(lab_plan.digest(inputs) == ref["tokens"], "input replay")
        return inputs

    out = g.port.compute(packed, source, job, step, prompts=prompts)
    check(
        all(
            out[k] == ref[k]
            for k in ("weights", "permutation_layers", "source", "undo_layers")
        ),
        "same execution",
    )
    for row, old in zip(out["rows"], ref["rows"], strict=True):
        check(all(row[k] == v for k, v in anchors(old).items()), "four cross checks")
    out.update(spec=p.spec(), prior=g.port.capture.file_hash(prior))
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
