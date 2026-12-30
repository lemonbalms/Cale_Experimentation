"""Separate the length and orientation of four incoming coordinates."""

import json

import torch
from safetensors.torch import load_file

from experiments.cale import full, preflight
from experiments.cale import pivot_dill_library as lib
from experiments.cale.causal_stats import check

a, p = lib.a, lib.p
port, s, r, f, m, sha = a.port, a.s, a.r, a.f, a.m, a.sha
REFERENCE = (0, 3, 0, 3, 8, 8, 8, 8, 8, 8)


def prepare(x, y, donors, bank):
    nx, ny = (v.norm(dim=-1, keepdim=True) for v in (x, y))
    radius = bank[0].norm()
    check(
        torch.allclose(bank.norm(dim=1), radius.expand(2), atol=1e-11, rtol=0),
        "bank scalar",
    )
    points = torch.stack(
        [
            x,
            lib.unit(x) * ny,
            lib.unit(y) * nx,
            y,
            *(radius * lib.unit(d) for d in donors),
            *(v.expand_as(x) for v in bank),
        ]
    )
    norms = points.norm(dim=-1)
    check(
        torch.allclose(norms, norms[list(REFERENCE)], atol=1e-11, rtol=0),
        "nominal dose",
    )
    return points


def realize(base, points, bases):
    # Match the two cross cells to the own length and all prior donors to libD.
    q = bases[0][2]
    origin = base.double()
    plan = points @ q
    matched = a.axes.match(
        origin, torch.stack([plan[list(REFERENCE)], plan]), base.dtype
    )[1]
    for j in (0, 3, 8):
        matched[j] = (origin + plan[j]).to(base.dtype)
    delta = matched.double() - origin
    l, h = plan.chunk(2, dim=-1)
    rot = torch.cat((h, -l), dim=-1)
    arms = a.axes.match(
        origin,
        torch.stack([delta, rot, -rot, points @ bases[1][2], points @ bases[2][2]]),
        base.dtype,
    )
    check(arms[0].equal(matched), "rounded treatment")
    x = (arms.double() - origin).permute(1, 2, 0, 3)
    g = x @ x.transpose(-1, -2)
    fidelity = torch.stack(
        [
            (plan * delta).sum(-1),
            plan.square().sum(-1),
            (delta @ q.T - points).square().sum(-1),
        ],
        -1,
    )
    return arms, [
        {
            "gram": g[:, z::2].sum(1).tolist(),
            "actual": fidelity[:, z::2].sum(1).tolist(),
        }
        for z in range(2)
    ]


def read_state(folder, record, job, i, device):
    path = folder / f"bounds-{job}-{i}.safetensors"
    check(sha(path) == record["rows"][i]["sealed"], "sealed states")
    x = load_file(str(path), device=str(device))
    tokens = x.pop("tokens")
    seq = [w for pair in p.words(i // 8, i // 4 % 2)[job::3] for w in pair]
    check(tokens.tolist() == [[ord(c) - 33 for c in w] for w in seq], "pair alignment")
    states = {k: {v: x[k + "/" + v] for v in s.KEEP} for k in ("ref", "rest")}
    return tokens, states


def score_frame(h, bases, restore, states, other, truth, lm, head, bank, donors):
    ref, src = states["ref"], states["rest"]

    def raw(v):
        return f.raw(lm, head, r.old.mix(ref, v, ref))

    def packed(y):
        return m.vocab.pack(y, truth)

    def score(mid):
        return packed(raw(r.old.project(h.down_proj, mid)))

    logits = {k: f.raw(lm, head, row["final"]) for k, row in states.items()}

    def verify():
        for k, row in states.items():
            shared = r.shared(h, row)
            result = r.old.mix(row, shared, row)
            check(
                result.equal(row["final"])
                and shared.equal(row["shared"])
                and f.raw(lm, head, result).equal(logits[k]),
                "all logits and states",
            )

    verify()
    native = packed(logits["ref"])
    start = packed(raw(src["shared"]))

    def displacement(rows):
        return rows["ref"]["x"].double() - rows["rest"]["x"].double()

    q = bases[0][2]
    x, y = displacement(states) @ q.T, displacement(other) @ q.T
    points = prepare(x, y, donors, bank)
    cos = (lib.unit(x) * lib.unit(y)).sum(1)
    result = {
        "baseline": native,
        "start": start,
        "liveR": packed(logits["rest"]),
        "vectors": torch.stack((x.norm(dim=1), y.norm(dim=1), cos), 1).tolist(),
    }
    for op, side, sign in (("add", src, 1), ("cut", ref, -1), ("native", ref, 1)):
        post, geo = realize(side["x"], points * sign, bases)
        scores = []
        for arm in post:
            z = {}
            for k, v in zip(p.CELLS, arm, strict=True):
                mid = s.factors(h, v)[2]
                z[k] = score(mid)
                if k.startswith("lib"):
                    z["fix" + k[-1]] = score(
                        f.switch(mid, side["mid"], list(p.GROUPS[0]))
                    )
            scores.append(z)
        result[op] = {"arms": scores, "diagnostics": geo}
    restore()
    verify()
    return result


def prior_codes(folder):
    lock = folder / "library.json"
    info = preflight.read(lock)
    check(
        info["source"] == p.old.spec()
        and info["donors"] == 1536
        and info["numbers"] == 8,
        "library",
    )
    codes = folder / "codes.safetensors"
    pair = folder / "bank.safetensors"
    check(sha(codes) == info["codes"] and sha(pair) == info["bank"], "sealed prior")
    x = load_file(str(codes))["coordinates"]
    bank = load_file(str(pair))["DB"]
    check(lib.summarize(x).equal(bank), "reconstructed codebook")
    return x, bank, info


def donors_for(codes, i, j):
    panel = i // 8
    alternate = 1 - (i // 2) % 2
    x = codes[panel, alternate, :, :, j::3]
    return x.flatten(0, 1).repeat_interleave(2, dim=1)


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    trace = dest / f"trace-{job}.json"
    out = dest / f"dill-{job}.json"
    record = preflight.read(trace)
    check(
        dest.name == "pivot-577"
        and not out.exists()
        and record["job"] == job
        and record["spec"] == p.spec()
        and len(record["rows"]) == 16,
        "originals",
    )
    codes, bank, library = prior_codes(folder)
    lm, head, _ = port.base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(sha(idx) == p.spec()["index"], "checkpoint")
    index = preflight.check_index(preflight.read(idx))
    weights = port.ferry.verify(lm, source, index)
    check(all(v == record["weights"][k] for k, v in weights.items()), "weights")
    original = port.pack_model.tensor(
        source, index, f"{preflight.PREFIX}38.linear_attn.out_proj.weight"
    )
    saved = load_file(str(folder / f"blocks-{job}.safetensors"))
    check(
        set(saved) == {"4", "5", "6"}
        and all(
            w.dtype == original.dtype and w.equal(original[:, m.columns(int(k))])
            for k, w in saved.items()
        ),
        "saved attention blocks",
    )
    h = lm.layers[39].mlp.shared_expert
    digest = preflight.read(p.ROOT / f"pivot-569/sumac-{job}.json")["bundle"]
    check(library["prior"] == digest, "prior reference")
    bases, restore = a.recovered(h, folder / f"path-{job}.safetensors", digest)
    rows = []
    codes, bank = codes.to(head.weight.device), bank.to(head.weight.device)
    for i in range(16):
        tok, states = read_state(folder, record, job, i, head.weight.device)
        same, other = read_state(folder, record, job, i ^ 1, head.weight.device)
        check(tok.equal(same), "matched opposite question")
        result = score_frame(
            h,
            bases,
            restore,
            states,
            other,
            tok[:, 5 * (i % 2)].long(),
            lm,
            head,
            bank,
            donors_for(codes, i, job),
        )
        check(result["baseline"] == record["rows"][i]["baseline"], "held-out original")
        rows.append(result)
        print("replayed", job, i + 1, flush=True)
    data = {
        "job": job,
        "trace": sha(trace),
        "library": library,
        "seal": sha(folder / "library.json"),
        "weights": weights,
        "prior": digest,
        "rows": rows,
    }
    full.atomic(out, json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
