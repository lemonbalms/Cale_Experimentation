"""Record layer 37 operands and replay individual write matrices at native inputs."""

import torch

from experiments.cale import pack_model, preflight
from experiments.cale import pivot_hyssop_gpu as h
from experiments.cale import pivot_tally_gpu as tally
from experiments.cale import pivot_tulsi as p
from experiments.cale import pivot_tulsi_weights as weights
from experiments.cale.causal_stats import check

WRITE_KEYS = {
    "attention": "linear_attn.out_proj.weight",
    "shared": "mlp.shared_expert.down_proj.weight",
    "routed": "mlp.experts.down_proj",
}


def combine(x, y, mask):
    operands = [
        (y if mask & bit else x)[name] for name, bit in p.BITS.items() if name != "mlp"
    ]
    initial, attn, routed, extra, gain = operands
    return (initial + attn) + h.prev.s.c.product(routed + extra, gain)


def native(layer, t):
    inputs = {}

    def remember(key):
        def hook(_, args):
            # h.capture also runs an independent permutation after its native pass.
            if key not in inputs:
                inputs[key] = h.prev.last(args[0]).clone()

        return hook

    with (
        layer.linear_attn.out_proj.register_forward_pre_hook(remember("attention")),
        layer.mlp.shared_expert.down_proj.register_forward_pre_hook(remember("shared")),
    ):
        r, (carry, value, gain) = h.capture(layer, t)
    data = {
        "input": carry.clone(),
        "attention": h.prev.s.c.product(value, gain),
        "routed": r["routed"],
        "shared": r["extra"],
        "gain": r["gain"],
    }
    check(combine(data, data, 0).cpu().equal(t["native"][:, -1]), "37 write")
    t["operands"] = data
    t["op_inputs"] = {
        **inputs,
        **{k: r[k] for k in ("x", "ids", "weight", "gate")},
        "shared_output": r["shared"],
        "value": value,
        "attn_gain": gain,
    }
    t["changed"] = {name: {} for name in p.WEIGHTS}


def evaluate(layer, row, name):
    r = row["op_inputs"]
    if name == "routed":
        x = tally.fixed(layer.mlp.experts.ex, r["x"], r["ids"], r["weight"])
        return x, x, row["operands"]["routed"]
    proj = (
        layer.linear_attn.out_proj
        if name == "attention"
        else layer.mlp.shared_expert.down_proj
    )
    x = h.prev.f.old.project(proj, r[name])
    if name == "attention":
        return x, h.prev.s.c.product(x, r["attn_gain"]), r["value"]
    return x, x * r["gate"].sigmoid(), r["shared_output"]


def run(layer, trials, source, index, v):
    check(layer.ple is None, "37 residual")
    for t in trials:
        native(layer, t)
    stats = {}
    for name, w in (
        ("attention", layer.linear_attn.out_proj.weight),
        ("shared", layer.mlp.shared_expert.down_proj.weight),
        ("routed", layer.mlp.experts.ex.down),
    ):
        key = f"{preflight.PREFIX}37.{WRITE_KEYS[name]}"
        raw = pack_model.tensor(source, index, key)
        check(w.cpu().equal(raw) and raw.dtype == torch.bfloat16, "37 weight identity")
        seal = h.port.ferry.edit.digest(raw)
        del raw

        def read(cut, kind=name):
            for t in trials:
                x, z, ref = evaluate(layer, t, kind)
                if cut in ("before", "after"):
                    check(
                        x.equal(ref) and z.equal(t["operands"][kind]),
                        "native " + kind + " replay",
                    )
                else:
                    t["changed"][kind][cut] = z.clone()

        geo = weights.experiment(w, v[0], read)
        check(h.port.ferry.edit.digest(w) == seal, "restored projection bytes")
        stats[name] = {"geometry": geo, "sha": seal}
        print("replayed", name, weights.valid(geo), flush=True)
    for t in trials:
        t.pop("op_inputs")
        restored = h.st.forward(layer, t["b"][0], t.pop("source"))
        check(t.pop("native").equal(restored.cpu()), "37 complete restoration")
        t["source"] = restored.cpu()
        t.pop("A")
        t.pop("M")
    return stats


def parts(x, y, mask):
    return combine(x["operands"], y["operands"], mask)


def edited(x, y, name, cut, solo):
    a, b = x["operands"], y["operands"]
    start = {**a, name: x["changed"][name][cut]}
    end = {**b, name: y["changed"][name][cut]}
    return combine(start, start, 0), combine(start, end, p.BITS[name] if solo else 31)
