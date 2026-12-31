"""Capture the exact post-sigmoid o_proj input and rank only on reserved prompts."""

import json

import torch
from safetensors.torch import load_file, save_file
from torch.nn.functional import linear

from experiments.cale import full, preflight
from experiments.cale import pivot_crossflow_prefix as old
from experiments.cale import pivot_tributary as p
from experiments.cale.causal_stats import check

port, sha = old.port, old.sha
digest = port.ferry.edit.digest


def projection(layer, source, index):
    w = port.pack_model.tensor(
        source, index, preflight.PREFIX + "35.self_attn.o_proj.weight"
    )
    # The checkpoint's full_attention entry is normalized at model load.
    check(
        layer.layer_type == "indexed_attention" and layer.ple is None, "35 runtime type"
    )
    op = layer.self_attn.o_proj
    check(
        op.bias is None
        and w.dtype == op.weight.dtype == torch.bfloat16
        and tuple(w.shape) == (2048, 4096)
        and op.weight.cpu().equal(w),
        "35 projection",
    )
    return digest(w)


def attribution(w, x, y):
    # One panel is the sum of signed inner products, not a sum of head norms.
    delta = (y.double() - x.double()).view(64, 16, 256).transpose(0, 1)
    weight = w.double().view(2048, 16, 256).permute(1, 2, 0)
    terms = delta @ weight
    total = terms.sum(0)
    check(
        torch.allclose(
            total, (y.double() - x.double()) @ w.double().T, atol=1e-9, rtol=1e-9
        ),
        "head reconstruction",
    )
    power = total.square().sum(-1)
    dots = (terms * total).sum(-1).T
    check(
        (power > 0).all() and torch.allclose(dots.sum(-1), power, rtol=1e-9, atol=1e-9),
        "energy",
    )
    return [
        torch.cat((dots[z::2].sum(0), power[z::2].sum().view(1))).tolist()
        for z in (0, 1)
    ]


def verify(d):
    check(
        set(d) == {"x", "y", "value", "gain", "mlp", "heads"}
        and d["x"].shape == (64, 64, 8192)
        and d["heads"].shape == (64, 4096)
        and d["y"].shape == d["mlp"].shape == (64, 8192)
        and all(t.dtype == torch.bfloat16 for t in d.values()),
        "layout",
    )
    a = d["x"][:, -1] + old.product(d["value"], d["gain"])
    check((a + d["mlp"]).equal(d["y"]), "native BF16 sum")


def restore(folder, job, n, seal):
    f = folder / f"source-{job}-{n}.safetensors"
    check(sha(f) == seal, "paired source")
    data = load_file(str(f))
    verify(data)
    return data


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"prefix-{job}.json"
    check(
        dest.name == "pivot-638"
        and not path.exists()
        and p.spec() == preflight.read(p.ROOT / "pivot-tributary-inputs.json"),
        "inputs",
    )
    prev = preflight.read(p.ROOT / f"pivot-632/prefix-{job}.json")
    counters = [[0, 0, 0] for _ in range(36)]
    seals = []
    model = []
    discovery = []
    stats = []

    def step(layer, lm, head, i, t):
        if i == 0 and not model:
            idx = preflight.check_index(
                preflight.read(source / "model.safetensors.index.json")
            )
            model.append(projection(lm.layers[35], source, idx))
        if i >= 36:
            return
        if i < 35:
            old.prior.forward(layer, t, i, counters)
            return
        n = len(seals)
        if n == 0:
            check(digest(layer.self_attn.o_proj.weight) == model[0], "same projection")
        x = t["states"]["clean"]
        inputs = []
        outputs = []

        def inspect(module, args, out):
            u = args[0]
            check(
                u.shape[-1] == 4096
                and u.numel() == 64 * 64 * 4096
                and linear(u, module.weight).equal(out),
                "native projection",
            )
            inputs.append(u.reshape(64, 64, 4096)[:, -1].contiguous().cpu())
            outputs.append(out.reshape(64, 64, 2048)[:, -1].contiguous().cpu())

        with layer.self_attn.o_proj.register_forward_hook(inspect):
            r, value, gain = old.operands(layer, t, counters)
        y = t.pop("states")["clean"]
        check(
            y.roll(17, 0).equal(t.pop("roll"))
            and len(inputs) == 2
            and inputs[0].roll(17, 0).equal(inputs[1])
            and outputs[0].equal(value)
            and outputs[1].equal(value.roll(17, 0)),
            "post-gate check",
        )
        data = {
            "x": x.contiguous(),
            "y": y[:, -1].contiguous(),
            "value": value,
            "gain": gain,
            "heads": inputs[0],
            "mlp": r["mlp"].cpu().contiguous(),
        }
        verify(data)
        if n < p.HOLDOUT:
            f = folder / f"source-{job}-{n}.safetensors"
            check(not f.exists(), "fresh operands")
            save_file(data, str(f))
            seal = sha(f)
        else:
            discovery.append(inputs[0])
            seal = digest(inputs[0])
            if n % 2:
                stats.append(
                    attribution(
                        layer.self_attn.o_proj.weight.cuda(),
                        discovery[-2].cuda(),
                        discovery[-1].cuda(),
                    )
                )
        seals.append(seal)
        t["out"] = seal

    out = port.compute(
        packed, source, job, step, prompts=lambda tok: p.encode(tok, job)
    )
    check(
        out["weights"] == prev["weights"]
        and out["rows"] == seals
        and len(set(seals)) == p.CELLS
        and len(model) == 1
        and len(stats) == 2,
        "coverage",
    )
    out.update(
        spec=p.spec(),
        fold=counters,
        permutation_layers=36,
        undo_layers=0,
        projection=model[0],
        discovery=stats,
    )
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("prefix complete", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
