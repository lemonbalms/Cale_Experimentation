"""Recompute live layers 34–39 with a single directed edge opened or closed."""

import json
import time
from contextlib import ExitStack

import numpy as np
import torch
from safetensors.torch import load_file

from experiments.cale import full, preflight
from experiments.cale import pivot_neighbor as p
from experiments.cale import pivot_neighbor_prefix as capture
from experiments.cale import pivot_neighbor_verify as verify
from experiments.cale.causal_stats import check

port, pre, st, grid = capture.port, capture.pre, capture.st, capture.grid


def replace(x, other, name):
    if "." not in name:
        return capture.old.replace(x, other, (63,))
    kind, subset = name.split(".")
    check(
        kind in ("heads", "final") and x.shape == other.shape and x.shape[-1] == 4096,
        "heads",
    )
    out = x.clone(memory_format=torch.contiguous_format)
    shape = (-1, 64, 16, 256)
    idx = p.GROUPS[subset]
    start = 63 if kind == "final" else 0
    out.view(*shape)[:, start:, idx, :] = other.reshape(*shape)[:, start:, idx, :]
    return out


def forward(layer, b, x, i, *, watch=None, edit=None):
    """Observe both clean passes or insert one component from the paired pass."""
    att = (
        layer.linear_attn if layer.layer_type == "linear_attention" else layer.self_attn
    )
    seen = set()

    def intercept(key, v):
        check(key not in seen, "hook multiplicity")
        seen.add(key)
        if watch is not None:
            watch[key] = v.clone()
        if edit is not None:
            name, base, source = edit
            check(v.equal(base[key]), "reference operand")
            y = replace(v, source[key], name)
            check(replace(y, v, name).equal(v), "rollback")
            return y
        return v

    def read(_, args, out):
        if isinstance(out, tuple):
            return (intercept("attention", out[0]), *out[1:])
        return intercept("attention", out)

    def heads(_, args):
        return (intercept("heads", args[0]), *args[1:])

    need_heads = i == 35 and (edit is None or "." in edit[0])
    need_read = edit is None or "." not in edit[0]
    with ExitStack() as stack:
        if need_read:
            stack.enter_context(att.register_forward_hook(read))
        if need_heads:
            stack.enter_context(att.o_proj.register_forward_pre_hook(heads))
        result = st.forward(layer, b, x)
    check(len(seen) == int(need_heads) + int(need_read), "hook coverage")
    return result


def replay(layer, trial, i):
    clean = trial["x"].cuda()
    edit = torch.cat((clean[:, :58], trial["late"].cuda()), 1)
    b, rb = trial["b"]
    native, joint = {}, {}
    a = forward(layer, b, clean, i, watch=native)
    z = forward(layer, b, edit, i, watch=joint)
    check(
        a[:, :58].equal(z[:, :58])
        and st.forward(layer, rb, clean.roll(17, 0)).equal(a.roll(17, 0)),
        "prefix and permutation",
    )
    results = {}
    for cut, origin in p.CUTS.items():
        if origin > i:
            continue
        for side in ("only", "closed"):
            k = cut + "." + side
            if origin < i:
                current = torch.cat((clean[:, :58], trial["partial"].pop(k).cuda()), 1)
                y = st.forward(layer, b, current)
            elif cut == f"last{i}":
                u, v = (a, z) if side == "only" else (z, a)
                y = replace(u, v, cut)
                check(replace(y, u, cut).equal(u), "restore final state")
            else:
                u, base, source = (
                    (clean, native, joint) if side == "only" else (edit, joint, native)
                )
                y = forward(layer, b, u, i, edit=(cut, base, source))
            check(y[:, :58].equal(a[:, :58]), "causal order")
            results[k] = y[:, 58:].contiguous().cpu()
    check(not trial["partial"] and st.forward(layer, b, clean).equal(a), "unhook")
    for side in ("only", "closed"):
        for u, v in (("last34", "read34"), ("final.all", "read35")):
            if v + "." + side in results:
                check(
                    results[u + "." + side].equal(results[v + "." + side]),
                    "component identity",
                )
    trial.update(x=a.cpu(), late=z[:, 58:].contiguous().cpu(), partial=results)


def finish(lm, head, t, ref, peer):
    ids = torch.tensor(ref["ids"], device="cuda")
    check(tuple(t["partial"]) == p.PATHS[2:], "arm order")
    # Exploratory after the first unrestricted replay. Read the very same
    # logits without changing the preregistered operands or decision gates.
    rivals = verify.rivals(ref, peer)
    extra = torch.cat(
        (t["b"][0]["x"][:, 40:56:3], torch.tensor(rivals, device="cuda")), 1
    ).long()
    companion = []
    items = []
    for key, x in (("native", t["x"]), ("late", t["late"]), *t["partial"].items()):
        z = capture.old.raw(lm, head, x[:, -1].contiguous().cuda())
        if key == "native":
            native = pre.digest(z)
            check(native == ref["nativeHash"], "native vocabulary")
        items.append(capture.scores(z, ids))
        companion.append(z.gather(1, extra).float())
    y = torch.stack(items).cpu().numpy()
    check(
        np.array_equal(y[:2], np.asarray(ref["scores"])[[0, p.DIRECT.index("late")]]),
        "full replay",
    )
    verify.audit_routes(y)
    return {
        "nativeHash": native,
        "scores": y.tolist(),
        "extraIds": extra.tolist(),
        "competitors": torch.stack(companion).tolist(),
    }


def prepare(lm, seq, folder, job, prefix):
    trials = []
    for n, row in enumerate(seq):
        b, rb = [port.base.batch(lm, v) for v in (row, row[-17:] + row[:-17])]
        for d in (b, rb):
            d.pop("initial")
        f = folder / f"entry-{job}-{n}.safetensors"
        check(pre.sha(f) == prefix["rows"][n]["source"], "entry digest")
        x = load_file(str(f))["x"]
        check(x.shape == (64, 64, 8192) and x.dtype == torch.bfloat16, "entry")
        trials.append({"b": (b, rb), "x": x, "partial": {}})
    for n, t in enumerate(trials):
        donor = trials[n ^ 2]
        x = t["x"]
        t["late"] = capture.old.replace(x, donor["x"], p.SITES["late"])[
            :, 58:
        ].contiguous()
    return trials


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    part = p.shard(dest)
    path = dest / f"trace-{job}.json"
    check(not path.exists(), "fresh trace")
    record, seal = verify.prefix(p.ROOT, part, job)
    lm, head, tok = port.base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(pre.sha(idx) == record["spec"]["index"] and head.bias is None, "index")
    index = preflight.check_index(preflight.read(idx))
    weights = port.ferry.verify(lm, source, index)
    check(all(record["weights"][k] == v for k, v in weights.items()), "decoder")
    focus = lm.layers[35]

    def identity():
        check(
            pre.projection(focus, source, index) == record["projection"]
            and capture.old.capture.check_weights(focus, source, index)
            == record["factors"],
            "projection",
        )

    identity()
    seq = part.encode(tok, job)
    check(p.lab_plan.digest(seq) == record["tokens"], "tokens")
    trials = prepare(lm, seq, folder, job, record)
    tick = time.monotonic()
    counts = []
    for i in p.LAYERS:
        layer = lm.layers[i]
        layer.mlp.experts = grid.Fold(st.raw_experts(source, index, i))
        for t in trials:
            replay(layer, t, i)
        fold = layer.mlp.experts
        counts.append([fold.calls, fold.full, fold.audits, fold.fallback])
        del fold
        st.release(layer)
        print(
            "layer",
            i,
            "seconds",
            round(time.monotonic() - tick, 2),
            "calls",
            counts[-1],
            "peakMiB",
            torch.cuda.max_memory_allocated() // 2**20,
            flush=True,
        )
    rows = [
        finish(lm, head, t, record["rows"][i], record["rows"][i ^ 2])
        for i, t in enumerate(trials)
    ]
    identity()
    meta = {k: record[k] for k in ("job", "spec", "tokens", "projection", "factors")}
    meta.update(rows=rows, fold=counts, prefix=seal)
    full.atomic(path, json.dumps(meta, allow_nan=False, separators=(",", ":")) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    run(**vars(port.cli.cli().parse_args()))
