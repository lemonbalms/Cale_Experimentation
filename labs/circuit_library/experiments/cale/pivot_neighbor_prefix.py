"""Record native layer-34 inputs and the unrestricted effect of each site."""

import json

import torch
from safetensors.torch import save_file

from experiments.cale import full, preflight
from experiments.cale import pivot_neighbor as p
from experiments.cale import pivot_waypoint_prefix as old
from experiments.cale.causal_stats import check
from experiments.cale.pivot_fjord_gpu import endpoint

port, pre, st, grid = old.port, old.pre, old.st, old.grid


def labels(t, job, part):
    x = t["b"][0]["x"]
    e = endpoint(t, job, x.device, part)
    near = x[:, 52 if part.position(t["n"]) else 43]
    return torch.stack((e[:, 0], near, e[:, 1]), 1).long()


def scores(z, ids):
    check(torch.isfinite(z).all(), "logits")
    values, order = z.topk(2)
    fixed = z.gather(1, ids)
    target = fixed[:, :1]
    rank = torch.stack(((z > target).sum(1), (z == target).sum(1)), 1)
    return torch.cat([fixed.float(), order.float(), values.float(), rank.float()], 1)


def direct(layer, t, x, other, y, i):
    paths = t.setdefault("paths", {})
    for name, sites in p.SITES.items():
        first = min(sites)
        if i == 34:
            z = old.replace(x, other, sites)
            check(old.replace(z, x, sites).equal(x), "reinsert native")
        else:
            z = torch.cat((x[:, :first], paths[name].cuda()), 1)
        out = st.forward(layer, t["b"][0], z)
        check(out[:, :first].equal(y[:, :first]), "causal prefix")
        paths[name] = out[:, first:].contiguous().cpu()


def evolve(layer, lm, head, pair, i, folder, job, part):
    inputs = [t["states"]["clean"].cuda() for t in pair]
    a, b = inputs
    check(
        a[:, :18].equal(b[:, :18]) and (a[:, 18] != b[:, 18]).any(-1).all(),
        "wording pair",
    )
    if i == 0:
        check(a[:, 19:].equal(b[:, 19:]), "embedding isolation")
    for j, t in enumerate(pair):
        x, other = inputs[j], inputs[1 - j]
        y = st.forward(layer, t["b"][0], x)
        roll = st.forward(layer, t["b"][1], t["roll"])
        check(y.roll(17, 0).equal(roll), "permutation")
        if i == 34:
            f = folder / f"entry-{job}-{t['n']}.safetensors"
            check(not f.exists() and x.shape == (64, 64, 8192), "new entry")
            save_file({"x": x.contiguous().cpu()}, str(f))
            t["seal"] = pre.sha(f)
        if i >= 34:
            check(
                st.forward(layer, pair[1 - j]["b"][0], x).equal(y),
                "same suffix inputs",
            )
            direct(layer, t, x, other, y, i)
        check(st.forward(layer, t["b"][0], x).equal(y), "unhook")
        t["states"]["clean"] = y.cpu()
        t["roll"] = roll.cpu()
        if i == 39:
            ids = labels(t, job, part)
            z = old.raw(lm, head, y[:, -1].contiguous())
            points = [scores(z, ids)]
            for name in p.SITES:
                last = t["paths"].pop(name)[:, -1].contiguous().cuda()
                points.append(scores(old.raw(lm, head, last), ids))
            t["out"] = {
                "source": t["seal"],
                "nativeHash": pre.digest(z),
                "ids": ids.tolist(),
                "scores": torch.stack(points).tolist(),
            }


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"prefix-{job}.json"
    part = p.shard(dest)
    spec = part.spec()
    check(not path.exists() and spec == preflight.read(p.ROOT / part.inputs), "inputs")
    prev = preflight.read(p.ROOT / f"pivot-638/prefix-{job}.json")
    expected, seal = old.capture.previous_study.previous(p.ROOT)
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    buffer, audits, meta = {}, [], {}
    counter = 0

    def step(layer, lm, head, i, t):
        nonlocal counter
        row = counter % p.CELLS
        check(counter // p.CELLS == i and (layer.ple is not None) == (i == 1), "PLE")
        counter += 1
        if row == 0:
            check(not buffer, "quartets")
            layer.mlp.experts = grid.Fold(layer.mlp.experts.ex)
            if i == 0:
                check(
                    pre.projection(lm.layers[35], source, index) == expected,
                    "projection",
                )
                meta["factors"] = old.capture.check_weights(
                    lm.layers[35], source, index
                )
        t["n"] = row
        if row % 4 < 2:
            buffer[row] = t
        else:
            other = buffer.pop(row - 2)
            change = other["b"][0]["x"] != t["b"][0]["x"]
            check(change[:, 18].all() and int(change.sum()) == 64, "paired words")
            evolve(layer, lm, head, [other, t], i, folder, job, part)
        if row == p.CELLS - 1:
            fold = layer.mlp.experts
            count = p.CELLS * (3 + (i >= 34) * (1 + len(p.SITES)))
            check(
                fold.calls == count and fold.full == 1 and fold.audits == count - 1,
                "expert coverage",
            )
            audits.append([fold.calls, fold.full, fold.audits, fold.fallback])
            if i == 35:
                check(
                    pre.digest(layer.self_attn.o_proj.weight) == expected
                    and old.capture.check_weights(layer, source, index)
                    == meta["factors"],
                    "unchanged factors",
                )

    out = port.compute(
        packed, source, job, step, prompts=lambda tok: part.encode(tok, job)
    )
    check(
        counter == 40 * p.CELLS
        and not buffer
        and all(prev[k] == out[k] for k in ("weights", "prior", "source")),
        "model anchors",
    )
    out.update(
        spec=spec,
        fold=audits,
        ranking=seal,
        projection=expected,
        undo_layers=40,
        **meta,
    )
    full.atomic(path, json.dumps(out, separators=(",", ":"), allow_nan=False) + "\n")
    print("prefix complete", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    run(**vars(port.cli.cli().parse_args()))
