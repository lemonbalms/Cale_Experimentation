"""Intervene on both wordings and propagate the unrestricted residual to the vocabulary."""

import json
from contextlib import ExitStack

import torch
from safetensors.torch import save_file
from torch.nn.functional import linear

from experiments.cale import full, preflight
from experiments.cale import pivot_fjord_prefix as capture
from experiments.cale import pivot_waypoint as p
from experiments.cale import pivot_waypoint_grid as grid
from experiments.cale.causal_stats import check

port, pre = capture.port, capture.pre
st, ledger = port.st, capture.old.prior.ledger


def replace(x, other, sites):
    y = x.clone()
    y[:, sites] = other[:, sites]
    return y


def compact(y, base, site):
    first = min(p.SITES[site])
    check(y[:, :first].equal(base[:, :first]), "earlier residual changed")
    prefix = y[:, first:40]
    check(prefix.equal(prefix[:1].expand_as(prefix)), "shared stem")
    return (prefix[:1].contiguous().cpu(), y[:, max(40, first) :].contiguous().cpu())


def restore(saved, base, site):
    first = min(p.SITES[site])
    a, b = saved
    return torch.cat(
        (
            base[:, :first],
            a.to(base.device).expand(len(base), -1, -1),
            b.to(base.device),
        ),
        1,
    )


def raw(lm, head, last):
    z = lm.hyper_connection_mixer(last[:, None])
    return head(z).squeeze(1)


def scores(z, ids):
    # Both runners are frozen at the unedited states prior to scoring any arm.
    values, order = z.topk(2)
    return torch.cat(
        (
            z.gather(1, ids[:, :2]).float(),
            order.float(),
            values.float(),
            z.gather(1, ids[:, 2:]).float(),
        ),
        1,
    )


def finish(lm, head, pair, job, part):
    from experiments.cale.pivot_fjord_gpu import endpoint

    native = [raw(lm, head, t["states"]["clean"][:, -1].cuda()) for t in pair]
    runner = torch.stack([z.topk(2).indices[:, 1] for z in native], 1)
    for t, z in zip(pair, native, strict=True):
        v = z.topk(3).values
        tie = v[:, 1] == v[:, 2]
        ids = torch.cat([endpoint(t, job, z.device, part), runner], 1)
        results = [scores(z, ids)]
        for key in p.PATCHES:
            last = t["edits"].pop(key)[1][:, -1].cuda()
            results.append(scores(raw(lm, head, last), ids))
        output = torch.stack(results)
        check(torch.isfinite(output).all() and not t["edits"], "unrestricted scores")
        t["out"] = {
            "nativeHash": pre.digest(z),
            "ids": ids.tolist(),
            "tied": tie.tolist(),
            "scores": output.tolist(),
            **t["files"],
        }
        t.pop("states")
        t.pop("roll")


def observe(layer, t, x, original):
    tape = {}

    def note(k):
        def collect(_, args, out):
            check(k not in tape, "single call")
            if k == "projection":
                check(
                    linear(args[0], layer.self_attn.o_proj.weight).equal(out), "o_proj"
                )
                tape["heads"] = args[0].view(64, 64, 4096)[:, -1].contiguous()
                tape["value"] = out.view(64, 64, 2048)[:, -1].contiguous()
            elif k == "gain":
                tape[k] = out[2][:, -1].contiguous()
            else:
                tape[k] = out[:, -1].contiguous() if k == "q" else out

        return collect

    with ExitStack() as stack:
        for k in "qkv":
            module = getattr(layer.self_attn, k + "_proj")
            stack.enter_context(module.register_forward_hook(note(k)))
        if original:
            stack.enter_context(
                layer.self_attn.o_proj.register_forward_hook(note("projection"))
            )
            stack.enter_context(
                layer.attn_hyper_connection.register_forward_hook(note("gain"))
            )
            y, buf = ledger.take(layer, t["b"][0], x, False)
            tape.update(x=x, y=y[:, -1].contiguous(), mlp=buf["mlp"].contiguous())
        else:
            y = st.forward(layer, t["b"][0], x)
    return y, tape


def save(folder, job, n, tape, paths):
    path = folder / f"source-{job}-{n}.safetensors"
    side = folder / f"operands-{job}-{n}.safetensors"
    check(not path.exists() and not side.exists(), "fresh captures")
    data = {k: v.cpu().contiguous() for k, v in tape.items() if k not in "qkv"}
    pre.verify(data)
    check(tuple(paths) == p.PATCHES, "path order")
    save_file(data, str(path))
    save_file(
        {
            k: torch.stack([tape[k].cpu(), *(v[k] for v in paths.values())])
            for k in "qkv"
        },
        str(side),
    )
    return {"source": pre.sha(path), "operands": pre.sha(side)}


def boundary(t, x, donor, i):
    keys = list(t.setdefault("edits", {}))
    if i in p.LAYERS:
        keys.extend((i, site) for site in p.SITES)
    for key in keys:
        start, site = key
        if start == i:
            sites = p.SITES[site]
            edited = replace(x, donor, sites)
            check(
                replace(edited, x, sites).equal(x)
                and edited[:, sites].equal(donor[:, sites]),
                "restore input",
            )
        else:
            edited = restore(t["edits"].pop(key), x, site)
        yield key, edited


def evolve(layer, lm, head, pair, i, folder, job, part):
    parents = [t["states"]["clean"].cuda() for t in pair]
    a, b = parents
    check(
        a[:, :18].equal(b[:, :18]) and (a[:, 18] != b[:, 18]).any(-1).all(),
        "wording pair",
    )
    if i == 0:
        check(a[:, 19:].equal(b[:, 19:]), "embedding isolation")
    for j, t in enumerate(pair):
        x, donor = parents[j], parents[1 - j]
        paths = {}
        if i == 35:
            y, tape = observe(layer, t, x, True)
        else:
            y = st.forward(layer, t["b"][0], x)
        roll = st.forward(layer, t["b"][1], t["roll"])
        check(y.roll(17, 0).equal(roll), "permutation")
        if i >= 2:
            # A reciprocal patch in the opposite run equals a complementary
            # patch in this run only when the remaining runtime inputs agree.
            check(
                layer.ple is None
                and st.forward(layer, pair[1 - j]["b"][0], x).equal(y),
                "complement transport",
            )
        for key, edit in boundary(t, x, donor, i):
            if i == 35:
                z, aux = observe(layer, t, edit, False)
                paths[key] = {}
                for k in "qkv":
                    if k != "q":
                        first = min(p.SITES[key[1]])
                        check(
                            tape[k][:, :first].equal(aux[k][:, :first]),
                            "projection causality",
                        )
                    paths[key][k] = aux[k].cpu()
                del aux
            else:
                z = st.forward(layer, t["b"][0], edit)
            t["edits"][key] = compact(z, y, key[1])
            if key[0] == i:
                check(
                    z.equal(restore(t["edits"][key], y, key[1])), "lossless transport"
                )
            del z, edit
        if i == 35:
            t["files"] = save(folder, job, t["n"], tape, paths)
            del tape, paths
        check(st.forward(layer, t["b"][0], x).equal(y), "unhook")
        t["states"]["clean"] = y.cpu()
        t["roll"] = roll.cpu()
    if i == 39:
        finish(lm, head, pair, job, part)


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"prefix-{job}.json"
    part = p.shard(dest)
    spec = part.spec()
    check(not path.exists() and spec == preflight.read(p.ROOT / part.inputs), "inputs")
    prev = preflight.read(p.ROOT / f"pivot-638/prefix-{job}.json")
    expected, seal = capture.previous_study.previous(p.ROOT)
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    buffer = {}
    audits = []
    meta = {}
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
                    "ranked projection",
                )
                meta["factors"] = capture.check_weights(lm.layers[35], source, index)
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
            expected_calls = p.CELLS * (
                3 + int(i >= 2) + sum(start <= i for start, _ in p.PATCHES)
            )
            check(
                fold.calls == expected_calls
                and fold.full == 1
                and fold.audits == fold.calls - 1,
                "expert coverage",
            )
            audits.append([fold.calls, fold.full, fold.audits, fold.fallback])
            if i == 35:
                check(
                    pre.digest(layer.self_attn.o_proj.weight) == expected
                    and capture.check_weights(layer, source, index) == meta["factors"],
                    "unchanged factors",
                )

    out = port.compute(
        packed, source, job, step, prompts=lambda tok: part.encode(tok, job)
    )
    check(
        counter == 40 * p.CELLS
        and len(audits) == 40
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
    args = vars(port.cli.cli().parse_args())
    torch.set_num_threads(1)
    run(**args)
