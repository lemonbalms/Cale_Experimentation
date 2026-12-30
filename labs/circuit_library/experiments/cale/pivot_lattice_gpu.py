"""Match displacement at the output while performing actual block ablation and reversal."""

import json

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_chord_gpu as prev
from experiments.cale import pivot_lattice as p
from experiments.cale.causal_stats import check

h, g, base = prev.h, prev.g, prev.base


def quarter_turn(native, changed, ordered=True):
    displacement = changed.float() - native.float()
    order = native.abs().argsort(dim=-1, stable=True) if ordered else None
    stacked = displacement.gather(-1, order) if ordered else displacement
    pair = stacked.unflatten(-1, (-1, 2))
    turns = torch.stack((pair[..., 1], -pair[..., 0]), dim=-1).flatten(-2)
    if ordered:
        turns = torch.empty_like(turns).scatter_(-1, order, turns)
    check(torch.isfinite(turns).all(), "finite changes")
    return turns


def rotate(native, changed, ordered=True):
    turns = quarter_turn(native, changed, ordered)
    return {
        "plus": (native.float() + turns).to(native.dtype),
        "minus": (native.float() - turns).to(native.dtype),
    }


def matched(layer, t, params, restore, u):
    sequence = [
        (name, mode)
        for name in ("native", "remove", "local", "plus", "minus", "all", "only")
        for mode in ("clean", "swap")
    ] + [("undo", "clean")]
    original = {}
    actual = {}
    raw = {m: {} for m in p.prev.prev.MODES}
    fixed = {}

    def last(y):
        return y.reshape(64, 64, 2048)[:, -1].float()

    def calibrate(module, args, output):
        tag, mode = sequence.pop(0)
        parameter = {"local": "remove", "undo": "native"}.get(tag, tag)
        check(module.weight[:, h.SL].equal(params[parameter]), "control ordering")
        if tag == "native":
            original[mode] = output.clone()
        elif tag == "remove":
            start = original[mode]
            actual[mode] = rotate(start, output)
            change = last(output) - last(start)
            raw[mode]["remove"] = change
            fixed[mode] = h.geometry(
                {
                    "remove": change,
                    **{
                        k: last(v) - last(start)
                        for k, v in rotate(start, output, False).items()
                    },
                }
            )
        elif tag in ("plus", "minus"):
            raw[mode][tag] = last(output) - last(original[mode])
            return actual[mode][tag]
        return output

    with layer.linear_attn.out_proj.register_forward_hook(calibrate):
        h.early(layer, t, params, restore, u)
    check(not sequence, "all projection calls")
    t["record"].update(
        matrix_control={k: h.geometry(v) for k, v in raw.items()}, fixed_control=fixed
    )


def run(dest, packed, source, folder, job):
    path = dest / f"lattice-{job}.json"
    ref = p.ROOT / "pivot-ruler.json"
    check(
        dest.name == "pivot-406"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-lattice-inputs.json") == p.spec()
        and g.port.capture.file_hash(ref) == p.PRIOR,
        "sealed reference",
    )
    u = prev.predict(preflight.read(ref)["axes"])
    counters = [[0, 0, 0] for i in range(38)]
    params = restore = meta = None

    def step(layer, lm, head, i, t):
        nonlocal params, restore, meta
        if i < 38:
            base.fold.step(g, layer, lm, head, i, t, counters)
        elif i == 38:
            if params is None:
                base.verify(layer)
                w = layer.linear_attn.out_proj.weight
                restore = h.archive(folder, job, w)
                cpu, meta = h.changes(restore(), u)
                params = {k: v.to(w.device) for k, v in cpu.items()}
            base.cube.prepare(layer, t)
            matched(layer, t, params, restore, u)
        else:
            h.late(layer, lm, head, t)

    out = g.port.compute(
        packed, source, job, step, prompts=lambda tok: base.encode(tok, job, p.pairs())
    )
    check(
        out["weights"]["source38"] == p.prev.prev.prev.prev.prev.OUTPUT
        and len(out["rows"]) == 24,
        "grid",
    )
    out.update(
        spec=p.spec(),
        prior=p.PRIOR,
        parameter=p.prev.prev.prev.prev.prev.INJECTION,
        positions=[21, 27, 23],
        fold=counters,
        patch=meta,
    )
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    run(**vars(g.cli.cli().parse_args()))
