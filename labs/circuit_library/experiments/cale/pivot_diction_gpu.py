"""Rebuild each cue pair with a reciprocal wording patch and read the same runner."""

from functools import partial

import torch

from experiments.cale import pivot_diction as p
from experiments.cale import pivot_diction_verify as verify
from experiments.cale import pivot_strait_gpu as core
from experiments.cale.causal_stats import check

attn, base, shared = core.attn, core.base, core.shared


def copy_sites(a, b, sites):
    out = a.clone()
    out[:, sites, :] = b[:, sites, :]
    return out


def patch(x, y, m):
    """Change the wording for the same cue. Keep all unselected factors."""
    if m.startswith("except."):
        return patch(y, x, m[7:])
    if m in p.CUBE:
        mask = p.CUBE.index(m)
        return {
            "q": attn.query_mix(x["q"], y["q"], mask),
            "k": y["k"] if mask & 4 else x["k"],
            "v": y["v"] if mask & 8 else x["v"],
        }
    roles, sites = p.PATCHES[m]
    return {k: copy_sites(x[k], y[k], sites) if k in roles else x[k] for k in "qkv"}


def corners(a, b, back=False):
    # Change the cue while retaining the wording-specific gate.
    q = attn.query_mix(a["q"], b["q"], 1)
    yield "same", a
    yield "opposite", {"q": q, "k": b["k"], "v": b["v"]}
    for dq, dk, site in p.TERMS:
        yield (
            (dq, dk, site),
            {
                "q": q if dq else a["q"],
                "k": b["k"] if dk else a["k"],
                "v": copy_sites(a["v"], b["v"], (site,)),
            },
        )
    if back:
        for name, sites in p.RESTORE.items():
            yield (
                "back." + name,
                {"q": q, "k": b["k"], "v": copy_sites(b["v"], a["v"], sites)},
            )


def states(att, snaps, h, j):
    """Only write post-gate head 7 in the recipient, even for a shared KV edit."""
    cols = base.columns([7]).to(h[j].device)
    out = {}
    for m in p.MASKS:
        a, b = [patch(snaps[r], snaps[r ^ 2], m) for r in (j, j ^ 1)]
        for k, x in corners(a, b, m == "home"):
            after = attn.replay(att, snaps[j], x, 15)
            if k == "same" and m in ("home", p.FULL):
                check(
                    after.equal(h[j if m == "home" else j ^ 2]),
                    "native attention endpoint",
                )
            key = k if isinstance(k, str) and k.startswith("back.") else p.arm(m, k)
            out[key] = after.index_select(1, cols)
    check(
        set(out) == set(p.NAMES)
        and attn.replay(att, snaps[j], snaps[j ^ 1], 0).equal(h[j]),
        "replay undo",
    )
    return torch.stack([out[k] for k in p.NAMES])


def project(w, h, signal):
    cols = base.columns([7]).to(w.device)
    saved = h.index_select(1, cols)
    result = []
    for chunk in signal.split(64):
        batch = h.expand(len(chunk), -1, -1).index_copy(2, cols, chunk)
        check(
            batch.index_copy(2, cols, saved.expand(len(chunk), -1, -1)).equal(
                h.expand_as(batch)
            ),
            "unhook",
        )
        result.extend(base.project(w, *batch.unbind()).unbind())
    return dict(zip(p.NAMES, result, strict=True))


def quartet(layer, rows, operators, head, job, *, part):
    n = rows[0]["n"]
    check(
        n % 4 == 0 and [t["n"] for t in rows] == list(range(n, n + 4)), "quartet order"
    )
    toks = [t["b"][0]["x"] for t in rows]
    for j in range(4):
        for bit, pos in ((1, 23), (2, 18)):
            changed = toks[j] != toks[j ^ bit]
            check(changed[:, pos].all() and int(changed.sum()) == 64, "paired input")
    snapshots = [attn.snapshot(layer, t, operators) for t in rows]
    heads = [t["input"]["heads"].cuda() for t in rows]
    att = layer.self_attn
    w = att.o_proj.weight
    for j, t in enumerate(rows):
        for k in ("k", "v"):
            a = snapshots[j][k]
            check(
                a[:, :18].equal(snapshots[j ^ 2][k][:, :18])
                and a[:, :23].equal(snapshots[j ^ 1][k][:, :23]),
                "causality",
            )
        sig = states(att, snapshots, heads, j)
        axis = (
            core.readout_axis(t, job, head, part)
            @ w.index_select(1, base.columns([7]).to(w.device)).double()
        )
        local = (sig.double() * axis).sum(-1)
        values = project(w, heads[j], sig)
        shared.bridge.layer35(
            layer, t, values, prepare=partial(core.prepare, design=part)
        )
        t["out"].update(post=local.tolist(), relative=j)
        del sig, values


def receive(layer, pair, operators, head, job, *, part, buffer):
    buffer.extend(pair)
    if len(buffer) == 4:
        quartet(layer, buffer, operators, head, job, part=part)
        buffer.clear()


def measure(lm, head, t, job, read, grid):
    scores = t["out"][read]
    native = torch.as_tensor(
        scores["native"], device=head.weight.device, dtype=torch.float64
    )
    frozen = native[:, 3:4].long()
    values = []
    for k in p.NAMES:
        x = lm.hyper_connection_mixer(grid[k].cuda()[:, None])[:, 0]
        logits = head(x[:, None]).squeeze(1)
        runner = logits.gather(1, frozen).squeeze(1).double()
        if k == "native":
            check(runner.equal(native[:, 5]), "frozen original runner")
            top = logits.topk(3).values
            check(top[:, :2].double().equal(native[:, 4:6]), "native top pair")
            t["out"][read + "Tied"] = (top[:, 1] == top[:, 2]).tolist()
        values.append(runner)
    t["out"][read + "Runner"] = torch.stack(values).tolist()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    args = vars(shared.port.cli.cli().parse_args())
    part = p.shard(args["dest"])
    shared.run(
        **args,
        design=part,
        inputs=part.inputs,
        tokens=verify.TOKENS[part.part],
        replay_pair=partial(receive, part=part, buffer=[]),
        measure=measure,
    )
