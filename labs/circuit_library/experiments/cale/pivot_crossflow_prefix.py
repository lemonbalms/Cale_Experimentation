"""Seal layer 35 native states and exact additive operands before the paired replay."""

import json
from contextlib import ExitStack

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import full, preflight
from experiments.cale import pivot_chicory_prefix as old
from experiments.cale import pivot_crossflow as p
from experiments.cale import pivot_senna_prefix as prior
from experiments.cale.causal_stats import check

port, sha = prior.port, prior.sha


def product(value, gain):
    check(value.shape == (64, 2048) and gain.shape == (64, 4), "factor layout")
    return (gain[:, :, None] * value[:, None, :]).flatten(1)


def verify(data):
    old.verify({k: v for k, v in data.items() if k not in ("value", "gain")})
    check(
        product(data["value"], data["gain"]).equal(data["attention"])
        and data["value"].dtype == data["gain"].dtype == torch.bfloat16,
        "exact write",
    )


def operands(layer, t, counters):
    values = []
    gains = []

    def capture_value(_, args, out):
        v = out[0] if isinstance(out, tuple) else out
        values.append(v[:, -1].contiguous().cpu())

    def capture_gain(_, args, out):
        gains.append(out[2][:, -1].contiguous().cpu())

    module = (
        layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
    )
    with ExitStack() as stack:
        stack.enter_context(module.register_forward_hook(capture_value))
        stack.enter_context(
            layer.attn_hyper_connection.register_forward_hook(capture_gain)
        )
        _, r = prior.forward(layer, t, 35, counters)
    check(
        len(gains) == len(values) == 2
        and values[0].roll(17, 0).equal(values[1])
        and gains[0].roll(17, 0).equal(gains[1]),
        "permuted factors",
    )
    return r, values[0], gains[0]


def restore(folder, job, i, seal):
    path = folder / f"native-{job}-{i}.safetensors"
    check(sha(path) == seal, "sealed operands")
    data = load_file(str(path))
    verify(data)
    return data


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"prefix-{job}.json"
    check(
        dest.name == "pivot-632"
        and not path.exists()
        and p.spec() == preflight.read(p.ROOT / "pivot-crossflow-inputs.json")
        and sha(folder / "axes.safetensors") == p.AXIS,
        "inputs",
    )
    prev = preflight.read(p.ROOT / f"pivot-628/prefix-{job}.json")
    counters = [[0, 0, 0] for _ in range(36)]
    seals = []

    def step(layer, lm, head, i, t):
        if i >= 36:
            return
        if i < 35:
            prior.forward(layer, t, i, counters)
        else:
            r, value, gain = operands(layer, t, counters)
            x = t.pop("states")["clean"]
            check(x.roll(17, 0).equal(t.pop("roll")) and layer.ple is None, "same Y35")
            file = folder / f"native-{job}-{len(seals)}.safetensors"
            check(not file.exists(), "fresh operands")
            data = {
                "y": x.contiguous(),
                "value": value,
                "gain": gain,
                **{k: r[k].cpu().contiguous() for k in ("start", "attention", "mlp")},
            }
            verify(data)
            save_file(data, str(file))
            t["out"] = sha(file)
            seals.append(t["out"])

    out = port.compute(
        packed, source, job, step, prompts=lambda tok: p.encode(tok, job)
    )
    check(
        out["weights"] == prev["weights"]
        and out["rows"] == seals
        and len(set(seals)) == len(seals) == p.CELLS,
        "coverage",
    )
    out.update(
        axis=p.AXIS, spec=p.spec(), fold=counters, permutation_layers=36, undo_layers=0
    )
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("prefix complete", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
