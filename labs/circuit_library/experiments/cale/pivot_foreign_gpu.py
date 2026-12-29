"""Paired signal exchange in the value channel on two lists with no letters in common."""

import json
import time
from functools import partial

import torch

from experiments.cale import full, preflight
from experiments.cale import lab_stream as st
from experiments.cale import pivot_foreign as p
from experiments.cale import pivot_native_gpu as base
from experiments.cale import pivot_splice_gpu as edge
from experiments.cale.causal_stats import check


def pack(x):
    return x.unflatten(0, (len(p.ARMS), 2, 2))


def sources(x):
    # Order within a condition is list one (first,last), list two (first,last).
    flip = x.flip((0, 1))
    same = x.flip(0)
    d = flip.float() - same.float()
    return {
        "within": x.flip(1),
        "foreign": flip,
        "same": same,
        "delta": (x.float() + d).to(x.dtype),
        "negative": (x.float() - d).to(x.dtype),
    }


def intervene(kernel, kernels, start, y, run):
    def conv(k, a):
        return pack(run(k, a.flatten(0, 2)))

    z = pack(y)
    raw = conv(kernel, z)
    repaired = conv(kernels["restore"], z)
    check(raw.equal(repaired), "kernel mismatch")
    donor = z.clone()
    moved = z.clone()
    for name, new in sources(z[0, :, :, start:, -3]).items():
        if name == "negative":
            donor[p.I[name], :, :, start:, -3] = new
            continue
        swap, move = (p.I[name + "." + k] for k in ("swap", "move"))
        donor[swap, :, :, start:, -3] = new
        if "undo." + name in p.I:
            donor[p.I["undo." + name], :, :, start:, -3] = new
        diff = new.float() - z[swap, :, :, start:, -3].float()
        moved[move, :, :, start:, -4] = (z[move, :, :, start:, -4].float() + diff).to(
            y.dtype
        )
    primary = conv(kernel, donor)
    translated = conv(kernel, moved)
    without = kernels["lag1"]
    check(
        conv(without, donor)[..., -2].equal(conv(without, z)[..., -2]), "lag deletion"
    )
    out = raw.clone()
    change = []
    geometry = []
    for name in p.OPS:
        swap, move, turn = (p.I[name + "." + k] for k in ("swap", "move", "rotate"))
        dst = (slice(None), slice(None), slice(start, None), -2)
        out[swap][dst] = primary[swap][dst]
        delta = primary[swap][dst].float() - raw[swap][dst].float()
        neighbor = translated[move][dst].float() - raw[move][dst].float()
        stats = []
        for row, vector in ((move, neighbor), (turn, edge.rotate(delta))):
            fixed, rec = edge.match(raw[row][dst], vector, delta)
            out[row][dst] = fixed
            stats.append(rec)
        geometry.append(torch.stack(stats))
        change.append(edge.length(delta))
    out[p.I["negative"], :, :, start:, -2] = primary[p.I["negative"], :, :, start:, -2]
    for name in p.REPAIRS:
        i = p.I[name]
        out[i, :, :, start:, -2] = primary[i, :, :, start:, -2]
        change.append(
            edge.length(
                out[i, :, :, start:, -2].float() - raw[i, :, :, start:, -2].float()
            )
        )
        out[i, :, :, start:, -2] = repaired[i, :, :, start:, -2]
        check(out[i].equal(raw[0]), "local repair")
    check(
        out[0].equal(raw[0])
        and out[..., :start, :].equal(raw[..., :start, :])
        and out[..., :-2].equal(raw[..., :-2])
        and out[..., -1].equal(raw[..., -1]),
        "off site",
    )
    return out.flatten(0, 2), torch.stack(change), torch.stack(geometry)


def expand(natural, j):
    h = torch.cat([s[2 * j : 2 * j + 2] for s in natural])
    check(len(h) == 4, "paired rows")
    return h.repeat((len(p.ARMS),) + (1,) * (h.ndim - 1))


def validate(h):
    z = pack(h)
    check(
        z[..., :-2, :].equal(z[0:1, ..., :-2, :].expand_as(z[..., :-2, :])),
        "upstream drift",
    )
    for name in p.REPAIRS:
        check(z[p.I[name]].equal(z[0]), "downstream repair")


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    start = time.monotonic()
    file = dest / f"foreign-{job}.json"
    check(not file.exists(), "refuse overwrite")
    lm, head, tok = base.run.load(packed)
    seqs, meta = p.inputs(tok)
    check(meta == p.frozen() and len(lm.layers) == 40, "token check")
    index = preflight.check_index(
        preflight.read(source / "model.safetensors.index.json")
    )
    receive = partial(
        edge.receive, source=source, index=index, cache={}, intervention=intervene
    )
    spec = p.metadata(job)
    original = []
    for groups in spec["pairs"]:
        for k in p.FORMATS:
            for side in (0, 1):
                seq = [row for pair in groups for row in seqs[k][pair[side]]]
                check(len(seq) == 64 and len(set(map(len, seq))) == 1, "natural batch")
                b = base.run.batch(lm, seq)
                original.append([b, b.pop("initial")])
    records = []
    natural = []
    trials = []
    for i, layer in enumerate(lm.layers):
        layer.mlp.experts = st.raw_experts(source, index, i)
        for item in original:
            b, r = item
            h = st.forward(layer, b, r)
            if i == 39:
                natural.append(base.run.output(lm, head, h, b))
            # Store states only in memory. No precision conversion at the join.
            item[1] = h.cpu()
            del h
        if i == 31:
            for g, groups in enumerate(spec["pairs"]):
                for fmt, k in enumerate(p.FORMATS):
                    n = 2 * (len(p.FORMATS) * g + fmt)
                    branch = original[n : n + 2]
                    for j, pair in enumerate(groups):
                        seq = [row for w in pair for row in seqs[k][w]] * len(p.ARMS)
                        b = base.run.batch(lm, seq)
                        del b["initial"]
                        state = expand([v[1] for v in branch], j)
                        check(
                            b["x"]
                            .cpu()
                            .equal(expand([v[0]["x"].cpu() for v in branch], j)),
                            "input pairing",
                        )
                        trials.append(
                            [b, state, meta["meta"][k]["start"], {"reads": []}]
                        )
            check(sum(v[1].nbytes for v in trials) < 10 * 2**30, "host memory")
        if i >= 32:
            for row in trials:
                b, h, e, audit = row
                nxt = (
                    receive(layer, b, h, e, i, None, audit)
                    if i in p.LAYERS
                    else st.forward(layer, b, h)
                )
                validate(nxt)
                row[1] = nxt.cpu()
                if i == 39:
                    scores = base.run.output(lm, head, nxt, b)
                    for name in p.REPAIRS:
                        u = p.I[name] * 4
                        check(
                            all(v[:4] == v[u : u + 4] for v in scores.values()),
                            "logit replay",
                        )
                    records.append({"scores": scores, **audit})
                del nxt
        st.release(layer)
        st.progress(i, start)
    check(len(records) == 128 and len(natural) == 8, "row count")
    full.atomic(
        file,
        json.dumps(
            spec | {"scores": records, "natural": natural},
            separators=(",", ":"),
            allow_nan=False,
        )
        + "\n",
    )
    print("done", job, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    run(**vars(base.cli().parse_args()))
