"""Save actual 35th-layer operands for recipients and independent donor runs."""

import json

import torch
from safetensors.torch import save_file
from torch.nn.functional import linear

from experiments.cale import full, preflight
from experiments.cale import pivot_estuary as p
from experiments.cale import pivot_tributary_prefix as pre
from experiments.cale import pivot_tributary_rank as rank
from experiments.cale.causal_stats import check

port, old = pre.port, pre.old


def previous(root):
    path = root / "pivot-638/selection.json"
    record = json.loads(path.read_bytes())
    check(
        record == rank.selection(root) and record["order"][:2] == list(p.HEADS),
        "prior ranking",
    )
    return record["projection"], pre.sha(path)


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"prefix-{job}.json"
    check(
        dest.name == "pivot-643"
        and not path.exists()
        and p.spec() == preflight.read(p.ROOT / "pivot-estuary-inputs.json"),
        "inputs",
    )
    prev = preflight.read(p.ROOT / f"pivot-638/prefix-{job}.json")
    expected, seal = previous(p.ROOT)
    counters = [[0, 0, 0] for _ in range(36)]
    seals = []
    model = []

    def step(layer, lm, head, i, t):
        if i == 0 and not model:
            idx = preflight.check_index(
                preflight.read(source / "model.safetensors.index.json")
            )
            model.append(pre.projection(lm.layers[35], source, idx))
            check(model[0] == expected, "original weights")
        if i >= 36:
            return
        if i < 35:
            old.prior.forward(layer, t, i, counters)
            return
        n = len(seals)
        if n == 0:
            check(
                pre.digest(layer.self_attn.o_proj.weight) == model[0], "same projection"
            )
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
        pre.verify(data)
        f = folder / f"source-{job}-{n}.safetensors"
        check(not f.exists(), "fresh operands")
        save_file(data, str(f))
        seals.append(pre.sha(f))
        t["out"] = seals[-1]

    out = port.compute(
        packed, source, job, step, prompts=lambda tok: p.encode(tok, job)
    )
    check(
        out["weights"] == prev["weights"]
        and out["rows"] == seals
        and len(set(seals)) == p.CELLS
        and len(model) == 1,
        "coverage",
    )
    out.update(
        spec=p.spec(),
        fold=counters,
        permutation_layers=36,
        undo_layers=0,
        projection=model[0],
        ranking=seal,
    )
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("prefix complete", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
