"""Single upstream intervention, exact downstream replay and both directions of a gate path."""

import json
import time

import torch

from experiments.cale import full, lab_plan, pack_model, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_atlas_gpu as grid
from experiments.cale import pivot_duet_gpu as duet
from experiments.cale import pivot_ferry as p
from experiments.cale import pivot_gpu as base
from experiments.cale import pivot_native_gpu as cli
from experiments.cale import pivot_plane_gpu as plane
from experiments.cale import pivot_quill_edit_gpu as edit
from experiments.cale import pivot_quill_gpu as capture
from experiments.cale.causal_stats import check


def swap(x, ids):
    # Every neighbouring row pair shares its prefix. Touch only the answer position.
    z = x.clone().reshape(64, 64, 32, 128)
    selected = z[:, -1, list(ids)]
    z[:, -1, list(ids)] = selected[torch.arange(64, device=x.device) ^ 1]
    return z.reshape_as(x)


def intervene(layer, b, h, arm, rec):
    def before(_, args):
        x = args[0]
        if arm == "clean":
            rec["input"] = x.reshape(64, 64, -1)[:, -1].clone()
            return
        check(x.reshape(64, 64, -1)[:, -1].equal(rec["input"]), "34 precondition")
        z = swap(x, p.HEADS["pair" if arm == "undo" else arm])
        if arm == "undo":
            z = swap(z, p.HEADS["pair"])
            check(z.equal(x), "cancel upstream")
        return (z,)

    def after(_, args, out):
        z = out.reshape(64, 64, -1)[:, -1]
        if arm == "clean":
            rec["origin"] = z.clone()
            return
        origin = rec["origin"]
        if arm == "other":
            mod, dose = plane.match(origin, rec["pair"], z.float() - origin.float())
            rec["dose"] = dose.tolist()
            out = out.clone()
            out.reshape(64, 64, -1)[:, -1].copy_(mod)
            check(out.reshape(64, 64, -1)[:, -1].equal(mod), "other output")
        elif arm == "pair":
            rec["pair"] = z.clone()
        elif arm == "undo":
            check(z.equal(origin), "cancel output")
        return out

    op = layer.linear_attn.out_proj
    with op.register_forward_pre_hook(before), op.register_forward_hook(after):
        return st.forward(layer, b, h)


def reflect(z, target):
    """Control with identical absolute BF16 movement at every coordinate."""
    rnd = torch.Generator().manual_seed(p.SEED)
    signs = (torch.rand(z.shape[-1], generator=rnd) < 0.5).to(z.device)
    d = target.float() - z.float()
    opposite = (z.float() - d).to(z.dtype)
    allowed = (opposite.float() - z.float()) == -d
    other = torch.where(signs & allowed, opposite, target)
    move = other.float() - z.float()
    check(d.abs().equal(move.abs()), "reflected magnitude")
    return other, torch.stack(
        [d.double().square().sum(-1), (d.double() * move.double()).sum(-1)], -1
    )


def replace(c, parts, donor, key):
    index = 186 if key == "gate186" else 241
    g = parts if key == "up" else donor
    u = donor if key in ("up", "both") else parts
    x = c["input"].clone()
    x[:, index] = g["gate"][:, index] * u["up"][:, index]
    return x


def local(lm, head, w, contexts, expected=p.SCORES):
    last = {"last": torch.zeros(64, device=w.device, dtype=torch.long)}
    scores = {}
    matches = {}
    movement = {}

    def read(key, c, z):
        y = plane.states(c, z)
        scores[key] = base.output(lm, head, y[:, None], last)

    c0, v0 = contexts["clean"]
    original = v0["gate"][:, 241].float()
    toward = original[torch.arange(64, device=w.device) ^ 1] - original
    for arm, (c, v) in contexts.items():
        check(edit.project(c["input"], w).equal(c["shared"]), "original projection")
        read(arm, c, c["shared"])
        change = v["gate"][:, 241].float() - original
        movement[arm] = torch.stack(
            [toward.square(), change * toward, change.square()], -1
        ).tolist()
        if arm not in p.MATCHED:
            continue
        for mode, dest, src in (("insert", (c0, v0), v), ("repair", (c, v), v0)):
            a, b = dest
            prefix = f"{arm}.{mode}"
            for key in ("gate", "up", "both", "gate186"):
                z = edit.project(replace(a, b, src, key), w)
                read(prefix + "." + key, a, z)
                if key == "gate":
                    mirror, stats = reflect(a["shared"], z)
                    matches[prefix] = stats.tolist()
                    read(prefix + ".mirror", a, mirror)
    check(
        set(scores) == set(expected) and scores["clean"] == scores["undo"],
        "arm coverage",
    )
    return {"scores": scores, "movement": movement, "matches": matches}


def forward(layer, lm, head, i, trial):
    b, rb = trial["b"]
    states = trial["states"]
    contexts = {}
    rec = {}

    def step(arm):
        state = states.get(arm, states["clean"])
        if i == 34:
            return intervene(layer, b, state, arm, rec)
        if i == 39:
            y, cache, parts = duet.collect(layer, b, state)
            contexts[arm] = (cache, parts)
            return y
        return st.forward(layer, b, state)

    y = step("clean")
    u = st.forward(layer, rb, trial["roll"])
    check(y.roll(17, 0).equal(u), "rotation")
    if i == 39:
        native = base.output(lm, head, y, b)
        rotated = base.output(lm, head, u, rb)
        check(
            all(v[-17:] + v[:-17] == rotated[k] for k, v in native.items()),
            "rolled scores",
        )
    trial["roll"] = u.cpu()
    del u
    next_states = {"clean": y.cpu()}
    if i >= 34:
        for arm in p.ARMS:
            z = step(arm)
            check(z[:, :-1].equal(y[:, :-1]), "causal prefix")
            if arm == "undo":
                check(z.equal(y), "state restore")
            if i < 39:
                next_states[arm] = z.cpu()
            del z
    trial["states"] = next_states
    if i == 34:
        trial["dose"] = rec["dose"]
    if i == 39:
        row = local(lm, head, layer.mlp.shared_expert.down_proj.weight, contexts)
        check(row["scores"]["clean"] == native, "native logits")
        trial["row"] = dict(row, dose=trial["dose"])


def verify(lm, source, index):
    result = {}
    for op, layer, suffix in [
        (lm.layers[34].linear_attn.out_proj, 34, "linear_attn.out_proj"),
        *(
            (getattr(lm.layers[39].mlp.shared_expert, k), 39, "mlp.shared_expert." + k)
            for k in ("gate_proj", "up_proj", "down_proj")
        ),
    ]:
        key = f"{preflight.PREFIX}{layer}.{suffix}.weight"
        raw = pack_model.tensor(source, index, key)
        check(
            op.weight.cpu().equal(raw)
            and op.weight.dtype == raw.dtype == torch.bfloat16
            and op.bias is None,
            "checkpoint tensor",
        )
        result[suffix.split(".")[-1]] = edit.digest(raw)
    return result


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"ferry-{job}.json"
    spec = p.spec()
    check(
        dest.name == "pivot-384"
        and not path.exists()
        and preflight.read(p.ROOT / "pivot-ferry-inputs.json") == spec,
        "frozen destination",
    )
    lm, head, tok = base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(len(lm.layers) == 40 and capture.file_hash(idx) == spec["index"], "source")
    index = preflight.check_index(preflight.read(idx))
    weights = verify(lm, source, index)
    layout = p.layout(job)
    seq = p.p.encode(tok, layout)
    trials = []
    for row in seq:
        b, rb = [base.batch(lm, x) for x in (row, row[-17:] + row[:-17])]
        trials.append(
            {
                "b": (b, rb),
                "states": {"clean": b.pop("initial").cpu()},
                "roll": rb.pop("initial").cpu(),
            }
        )
    tick = time.monotonic()
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = grid.Grid(st.raw_experts(source, index, i))
        for trial in trials:
            forward(layer, lm, head, i, trial)
        st.release(layer)
        st.progress(i, tick)
    out = {
        "job": job,
        "spec": spec,
        "layout": lab_plan.digest(layout),
        "tokens": lab_plan.digest(seq),
        "weights": weights,
        "permutation_layers": 40,
        "undo_layers": 6,
        "rows": [t["row"] for t in trials],
    }
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - tick, 2), flush=True)


if __name__ == "__main__":
    run(**vars(cli.cli().parse_args()))
