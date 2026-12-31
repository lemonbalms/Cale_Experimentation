"""Seal layer 35 native states and exact additive operands before the paired replay."""

import json

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import full, preflight
from experiments.cale import pivot_chicory as p
from experiments.cale import pivot_senna_prefix as prior
from experiments.cale.causal_stats import check

port, sha = prior.port, prior.sha


def verify(data):
    check(
        set(data) == {"y", "start", "attention", "mlp"}
        and data["y"].shape == (64, 64, 8192)
        and all(v.dtype == torch.bfloat16 for v in data.values())
        and all(data[k].shape == (64, 8192) for k in ("start", "attention", "mlp")),
        "native layout",
    )
    check(
        ((data["start"] + data["attention"]) + data["mlp"]).equal(data["y"][:, -1]),
        "restore Y35",
    )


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
        dest.name == "pivot-628"
        and not path.exists()
        and p.spec() == preflight.read(p.ROOT / "pivot-chicory-inputs.json")
        and sha(folder / "axes.safetensors") == p.AXIS,
        "inputs",
    )
    prev = preflight.read(p.ROOT / f"pivot-627/precision-{job}.json")
    counters = [[0, 0, 0] for _ in range(36)]
    seals = []

    def step(layer, lm, head, i, t):
        if i >= 36:
            return
        _, r = prior.forward(layer, t, i, counters)
        if i == 35:
            x = t.pop("states")["clean"]
            check(x.roll(17, 0).equal(t.pop("roll")) and layer.ple is None, "same Y35")
            file = folder / f"native-{job}-{len(seals)}.safetensors"
            check(not file.exists(), "fresh operands")
            data = {
                "y": x.contiguous(),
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
