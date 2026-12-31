"""Serial transplantation from pre-final head outputs into a later final state."""

import json

import torch

from experiments.cale import full, preflight
from experiments.cale import pivot_neighbor_gpu as bridge
from experiments.cale import pivot_transit as p
from experiments.cale.causal_stats import check

st, pre, port, grid = bridge.st, bridge.pre, bridge.port, bridge.grid
capture = bridge.capture


def bank_source(k, base, source):
    if not k.startswith("early"):
        return source
    # Keep the final token of the recipient. All positions before 58
    # are invariant under the joint swap, so only 58 through 62 can change.
    x, y = base["heads"], source["heads"]
    check(
        x.reshape(-1, 64, 4096)[:, :58].equal(y.reshape(-1, 64, 4096)[:, :58]),
        "upstream",
    )
    mixed = y.clone(memory_format=torch.contiguous_format)
    mixed.view(-1, 64, 4096)[:, 63] = x.reshape(-1, 64, 4096)[:, 63]
    return {"heads": mixed}


def project(layer, b, clean, edited, src, dst):
    for k, name in p.BANKS.items():
        for way, entry, a, z in (
            ("only", clean, src, dst),
            ("closed", edited, dst, src),
        ):
            yield (
                k + "." + way,
                bridge.forward(
                    layer, b, entry, 35, edit=(name, a, bank_source(k, a, z))
                ),
            )


def split(base, branch):
    x = bridge.replace(base, branch, "last")
    y = bridge.replace(branch, base, "last")
    check(
        bridge.replace(y, x, "last").equal(branch)
        and bridge.replace(x, y, "last").equal(base),
        "serial restore",
    )
    return x, y


def evolve(layer, lm, head, i, pair, job):
    inputs = [t["states"]["clean"].cuda() for t in pair]
    a, h = inputs
    check(a[:, :18].equal(h[:, :18]) and (a[:, 18] != h[:, 18]).any(-1).all(), "word")
    if i == 0:
        check(a[:, 19:].equal(h[:, 19:]), "embedding")
    for j, t in enumerate(pair):
        x, other = inputs[j], inputs[1 - j]
        b, rb = t["b"]
        original = {}
        native = (
            bridge.forward(layer, b, x, i, watch=original)
            if i == 35
            else st.forward(layer, b, x)
        )
        roll = st.forward(layer, rb, t["roll"])
        check(native.roll(17, 0).equal(roll), "permutation")
        t["states"]["clean"] = native.cpu()
        t["roll"] = roll.cpu()
        paths = t.setdefault("paths", {})
        out = {}

        def put(k, y, out=out, native=native):
            check(k not in out and y[:, :58].equal(native[:, :58]), "prefix")
            out[k] = y[:, 58:].contiguous().cpu()

        if i == 34:
            for k in ("late", "markers"):
                sites = p.prev.SITES[k]
                v = capture.old.replace(x, other, sites)
                check(capture.old.replace(v, x, sites).equal(x), "input restore")
                put(k, st.forward(layer, b, v))
        elif i > 34:
            for k, tail in paths.items():
                z = torch.cat((x[:, :58], tail.cuda()), 1)
                if i == 35 and k == "late":
                    edited = {}
                    y = bridge.forward(layer, b, z, i, watch=edited)
                    for name, v in project(layer, b, x, z, original, edited):
                        put(name, v)
                else:
                    y = st.forward(layer, b, z)
                put(k, y)
                if i in (37, 38) and (
                    k == "late" or k in (f"{key}.only" for key in p.BANKS)
                ):
                    prefix = k.split(".")[0] + f".{i}."
                    u, v = split(native, y)
                    put(prefix + "only", u)
                    put(prefix + "closed", v)
        check(st.forward(layer, b, x).equal(native), "unhook")
        t["paths"] = out
        if i == 39:
            check(set(out) == set(p.ARMS[1:]), "all arms")
            ctx, n = p.ROWS[t["n"]]
            ids = capture.labels({"b": t["b"], "n": n}, job, p.Panel(ctx))
            z = capture.old.raw(lm, head, native[:, -1].contiguous())
            scores = [capture.scores(z, ids)]
            for k in p.ARMS[1:]:
                last = out[k][:, -1].contiguous().cuda()
                scores.append(capture.scores(capture.old.raw(lm, head, last), ids))
            t["out"] = {
                "ids": ids.tolist(),
                "scores": torch.stack(scores).tolist(),
                "nativeHash": pre.digest(z),
            }


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"chain-{job}.json"
    check(
        dest.name == "pivot-710"
        and not path.exists()
        and folder.is_dir()
        and p.spec() == preflight.read(p.ROOT / "pivot-transit-inputs.json"),
        "new inputs",
    )
    reference = preflight.read(p.ROOT / f"pivot-706/prefix-{job}.json")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    buf, counts = {}, []
    n = 0

    def step(layer, lm, head, i, t):
        nonlocal n
        row = n % p.CELLS
        check(n // p.CELLS == i and (layer.ple is not None) == (i == 1), "layer")
        n += 1
        if not row:
            layer.mlp.experts = grid.Fold(layer.mlp.experts.ex)
            check(not buf, "buffer")
            if i == 0:
                check(
                    pre.projection(lm.layers[35], source, index)
                    == reference["projection"],
                    "weight",
                )
        t["n"] = row
        if row % 4 < 2:
            buf[row] = t
        else:
            peer = buf.pop(row - 2)
            diff = peer["b"][0]["x"] != t["b"][0]["x"]
            check(diff[:, 18].all() and int(diff.sum()) == 64, "one word")
            evolve(layer, lm, head, i, [peer, t], job)
        if row == p.CELLS - 1:
            ex = layer.mlp.experts
            total = p.CELLS * (
                {34: 5, 35: 13, 36: 13, 37: 13, 38: 23, 39: 33}.get(i, 3)
            )
            check(
                ex.calls == total and ex.audits == total - 1 and ex.full == 1,
                "expert audit",
            )
            counts.append([ex.calls, ex.full, ex.audits, ex.fallback])
            if i == 35:
                check(
                    pre.digest(layer.self_attn.o_proj.weight) == reference["projection"]
                    and capture.old.capture.check_weights(layer, source, index)
                    == reference["factors"],
                    "unchanged",
                )

    result = port.compute(
        packed, source, job, step, prompts=lambda tok: p.encode(tok, job)
    )
    check(
        n == 40 * p.CELLS
        and not buf
        and all(result[k] == reference[k] for k in ("weights", "source", "prior")),
        "checkpoint",
    )
    result.update(
        spec=p.spec(),
        fold=counts,
        undo_layers=40,
        projection=reference["projection"],
        factors=reference["factors"],
    )
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    run(**vars(port.cli.cli().parse_args()))
