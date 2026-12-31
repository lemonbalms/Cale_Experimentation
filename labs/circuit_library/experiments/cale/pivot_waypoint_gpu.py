"""Replay a mediated 35.7 path while holding all other head inputs fixed."""

import json
import time

import numpy as np
import torch
from safetensors.torch import load_file

from experiments.cale import full, preflight
from experiments.cale import pivot_diction_gpu as old
from experiments.cale import pivot_waypoint as p
from experiments.cale import pivot_waypoint_grid as grid
from experiments.cale import pivot_waypoint_prefix as setup
from experiments.cale import pivot_waypoint_verify as verify
from experiments.cale.causal_stats import check

st, pre, port = setup.st, setup.pre, setup.port
N = len(p.ARMS) * len(p.CUES)
INDEX = {key: i for i, key in enumerate(p.PATCHES, 1)}


def mix(base, changed, route):
    if route == "open":
        return changed
    if route == "closed":
        return old.patch(changed, base, "late")
    check(route == "only", "route")
    return old.patch(base, changed, "late")


def arm(j, arm):
    if arm in ("home", "away"):
        return (j if arm == "home" else j ^ 2), 0, "open"
    layer, site, direction, route = arm.split(".")
    return (j if direction == "put" else j ^ 2), INDEX[int(layer), site], route


def reciprocal(label):
    if label == "home":
        return "away"
    if label == "away":
        return "home"
    return (
        label.replace(".put.", ".back.")
        if ".put." in label
        else label.replace(".back.", ".put.")
    )


def treatment(tapes, j, name):
    a, i, route = arm(j, name)

    def read(b):
        tape = tapes[b]
        return mix(
            {k: v[0] for k, v in tape.items()},
            {k: v[i] for k, v in tape.items()},
            route,
        )

    return read(a), read(a ^ 1)


def check_tape(tape, peer, snap):
    for k, values in tape.items():
        x = values[0]
        check(
            x.dtype == torch.bfloat16
            and x.equal(snap[k])
            and len(values) == 1 + len(p.PATCHES),
            "natural factors",
        )
        for site, sites in p.SITES.items():
            a = values[INDEX[35, site]]
            expected = x if k == "q" else setup.replace(x, peer[k][0], sites)
            check(a.equal(expected), "pointwise boundary replacement")


def signals(layer, rows, op):
    att = layer.self_attn
    snapshots = [old.attn.snapshot(layer, t, op) for t in rows]
    tapes = [t.pop("tape") for t in rows]
    cols = old.base.columns([7]).cuda()
    hashes = {}
    for j, t in enumerate(rows):
        snap = snapshots[j]
        check_tape(tapes[j], tapes[j ^ 2], snap)
        h = t["input"]["heads"].cuda()
        sig = []
        for name in p.ARMS:
            a, b = treatment(tapes, j, name)
            heads = []
            for label, donor in old.corners(a, b):
                if label == "opposite":
                    continue
                check(p.CUES[len(heads)] == label, "cue order")
                result = old.attn.replay(att, snap, donor, 15)
                if label == "same" and name in ("home", "away"):
                    ref = rows[j if name == "home" else j ^ 2]["input"]["heads"]
                    check(ref.equal(result.cpu()), "natural endpoint")
                heads.append(result.index_select(1, cols))
            sig.append(torch.stack(heads))
        v = torch.stack(sig)
        check(
            v.shape == (len(p.ARMS), len(p.CUES), 64, 256)
            and old.attn.replay(att, snap, snap, 0).equal(h),
            "exhaustive head replay",
        )
        if j < 2:
            hashes[j] = pre.digest(v.cpu().contiguous())
        else:
            ix = torch.tensor(
                [p.ARMS.index(reciprocal(k)) for k in p.ARMS], device=v.device
            )
            check(
                hashes[j - 2] == pre.digest(v.index_select(0, ix).cpu().contiguous()),
                "reciprocal postgate",
            )
        t["post"] = hashes[j % 2]
        t["sig"] = v.flatten(0, 1).cpu()
        del sig, v


def before35(layer, t):
    d = t["input"]
    h = d["heads"].cuda()
    start = d["x"][:, -1].cuda()
    gain = d["gain"].cuda()
    w = layer.self_attn.o_proj.weight
    ix = old.base.columns([7]).cuda()
    x = h.index_select(1, ix)
    for chunk in t.pop("sig").split(64):
        batch = h.expand(len(chunk), -1, -1).index_copy(2, ix, chunk.cuda())
        check(
            batch.index_copy(2, ix, x.expand(len(chunk), -1, -1)).equal(
                h.expand_as(batch)
            ),
            "restore head 7",
        )
        out = old.base.project(w, *batch.unbind())
        yield start + (out[:, :, None, :] * gain[None, :, :, None]).flatten(2)


class AtMLP(Exception):
    pass


def before_suffix(layer, t, x, ref):
    # Preserve the exact full prefill shape and stop before the pointwise MLP.
    b = t["b"][0]
    current = x.clone()
    out = []

    def stop(_, args):
        a = args[0]
        check(a[:, :-1].equal(ref[:, :-1]), "changed earlier attention")
        out.append(a[:, -1].contiguous())
        raise AtMLP

    for chunk in t.pop("last").split(64):
        with layer.mlp_hyper_connection.register_forward_pre_hook(stop):
            for point in chunk.cuda().unbind():
                current[:, -1].copy_(point)
                try:
                    st.forward(layer, b, current)
                except AtMLP:
                    continue
                raise ValueError("MLP boundary")
        check(len(out) == len(chunk), "all arms")
        yield torch.stack(out)
        out.clear()


def mlp(layer, points):
    # The checkpoint MLP has no cross-token dependence. Re-form the
    # 4096-token BF16 launch and independently compare with native replays.
    batch = points.new_zeros((64, 64, 8192))
    batch[: len(points)] = points
    u, residual, gain = layer.mlp_hyper_connection(batch)
    v = layer.mlp(u)
    return (residual + (v.unsqueeze(-2) * gain.unsqueeze(-1)).flatten(-2))[
        : len(points)
    ]


def reference(layer, t, x, i, ref, source, point):
    if i != 35:
        return st.forward(layer, t["b"][0], old.shared.prev.old.replace_last(x, source))

    def inject(_, args):
        check(args[0].equal(ref), "pre-MLP recipient")
        return (old.shared.prev.old.replace_last(args[0], point), *args[1:])

    with layer.mlp_hyper_connection.register_forward_pre_hook(inject):
        return st.forward(layer, t["b"][0], x)


def advance(layer, t, i):
    b, rb = t["b"]
    x = t["input"]["x"].cuda() if i == 35 else t.pop("y").cuda()
    captured = []

    def inspect(_, args):
        captured.append(args[0].clone())

    with layer.mlp_hyper_connection.register_forward_pre_hook(inspect):
        native = st.forward(layer, b, x)
    (ref,) = captured
    check(native.roll(17, 0).equal(st.forward(layer, rb, x.roll(17, 0))), "rotation")
    if i == 35:
        check(native[:, -1].cpu().equal(t["input"]["y"]), "original 35")
        chunks = before35(layer, t)
        origin = None
    else:
        origin = t["last"]
        chunks = before_suffix(layer, t, x, ref)
    outputs = []
    offset = 0
    for a in chunks:
        if offset == 0:
            check(a[0].equal(ref[:, -1]), "native point")
        u = mlp(layer, a)
        spot = ((i + offset // 64) * 17) % len(a)
        # Check a full isolated replay, including unchanged earlier positions.
        if i == 35:
            point = reference(layer, t, x, i, ref, None, a[spot])
        else:
            # The boundary hook has already intercepted every attention pass.
            point = reference(
                layer, t, x, i, ref, origin[offset + spot].cuda(), a[spot]
            )
        check(
            point[:, :-1].equal(native[:, :-1]) and point[:, -1].equal(u[spot]),
            "MLP tile equivalence",
        )
        offset += len(a)
        outputs.append(u.cpu())
    check(
        offset == N
        and outputs[0][0].equal(native[:, -1].cpu())
        and native.equal(st.forward(layer, b, x)),
        "complete rollback",
    )
    t.pop("input", None)
    t["y"] = native.cpu()
    t["last"] = torch.cat(outputs)


def read(lm, head, t):
    row = t["record"]
    ids = torch.tensor(row["ids"], device=head.weight.device)
    points = t.pop("last")
    check(points.shape == (N, 64, 8192), "final state count")
    result = []
    for chunk in points.split(64):
        for x in chunk.cuda():
            z = setup.raw(lm, head, x)
            if not result:
                check(pre.digest(z) == row["nativeHash"], "frozen baseline")
            result.append(setup.scores(z, ids))
    scores = torch.stack(result).cpu().numpy()
    check(np.array_equal(scores[0], row["scores"][0]), "original competitor IDs")
    verify.scores(scores, np.asarray(row["ids"]))
    return scores


def inputs(lm, tokens, prefix, folder, job, n):
    b, rb = [port.base.batch(lm, u) for u in (tokens, tokens[-17:] + tokens[:-17])]
    b.pop("initial")
    rb.pop("initial")
    row = prefix["rows"][n]
    x = pre.restore(folder, job, n, row["source"])
    side = folder / f"operands-{job}-{n}.safetensors"
    check(pre.sha(side) == row["operands"], "sealed projections")
    tape = load_file(str(side), device="cuda:0")
    check(set(tape) == set("qkv"), "sealed factors")
    return {"n": n, "b": (b, rb), "input": x, "record": row, "tape": tape}


def quartet(lm, head, source, index, trials, op, tick):
    post = []
    for i in range(35, 40):
        layer = lm.layers[i]
        layer.mlp.experts = grid.Fold(st.raw_experts(source, index, i))
        if i == 35:
            signals(layer, trials, op)
        for t in trials:
            advance(layer, t, i)
        st.release(layer)
        print(
            "layer",
            i,
            "start row",
            trials[0]["n"],
            "seconds",
            round(time.monotonic() - tick),
            "peak",
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
            flush=True,
        )
    out = []
    for t in trials:
        out.append(read(lm, head, t))
        post.append(t["post"])
    check(post[:2] == post[2:], "matched intervention checks")
    return np.stack(out), post


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    part = p.shard(dest)
    path = dest / f"trace-{job}.json"
    check(not path.exists(), "no duplicate run")
    prefix, seal = verify.prefix(p.ROOT, part, job)
    lm, head, tok = port.base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(pre.sha(idx) == prefix["spec"]["index"] and head.bias is None, "checkpoint")
    index = preflight.check_index(preflight.read(idx))
    weights = port.ferry.verify(lm, source, index)
    check(all(prefix["weights"][k] == v for k, v in weights.items()), "decoder")
    layer = lm.layers[35]
    projection = pre.projection(layer, source, index)
    factors = setup.capture.check_weights(layer, source, index)
    check(
        projection == prefix["projection"] and factors == prefix["factors"],
        "layer 35 weights",
    )
    op, packs = old.attn.pack(
        layer.self_attn.q_proj.weight, folder / f"rows-{job}.safetensors"
    )
    tokens = part.encode(tok, job)
    check(p.lab_plan.digest(tokens) == prefix["tokens"], "paired inputs")
    tick = time.monotonic()
    meta = {
        "prefix": seal,
        "spec": prefix["spec"],
        "job": job,
        "tokens": prefix["tokens"],
        "projection": projection,
        "factors": factors,
        "weights": weights,
        "packs": packs,
        "states": N,
        "width": 64,
        "vocabulary": pre.digest(head.weight[33]),
        "groups": [],
    }
    for start in range(0, p.CELLS, 4):
        output = dest / f"live-{job}-{start}.npz"
        check(not output.exists(), "new quartet")
        trials = [
            inputs(lm, tokens[i], prefix, folder, job, i)
            for i in range(start, start + 4)
        ]
        scores, post = quartet(lm, head, source, index, trials, op, tick)
        del trials
        with output.open("xb") as f:
            np.savez_compressed(f, scores=scores)
        meta["groups"].append({"first": start, "hash": pre.sha(output), "post": post})
        print("saved", output.name, flush=True)
    check(
        pre.digest(layer.self_attn.o_proj.weight) == projection
        and setup.capture.check_weights(layer, source, index) == factors,
        "weight rollback",
    )
    full.atomic(path, json.dumps(meta, allow_nan=False, separators=(",", ":")) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    args = vars(port.cli.cli().parse_args())
    torch.set_num_threads(1)
    run(**args)
