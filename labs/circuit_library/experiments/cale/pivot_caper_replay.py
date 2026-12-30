"""Test write-path necessity, mixed factors, and late readout backgrounds."""

import json

import torch
from safetensors.torch import load_file

from experiments.cale import full, preflight
from experiments.cale import pivot_caper as p
from experiments.cale import pivot_dill_library as lib
from experiments.cale.causal_stats import check

a = lib.a
port, s, r, f, m, sha = a.port, a.s, a.r, a.f, a.m, a.sha


def realize(base, points, bases):
    # Keep individual path norms. Match bank B to D after quantization.
    q = bases[0][2]
    origin = base.double()
    plan = points @ q
    matched = (origin + plan).to(base.dtype)
    if len(points) == 2:
        matched[1] = a.axes.match(origin, plan, base.dtype)[1]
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


def score_frame(h, bases, restore, states, other, truth, lm, head, bank, cube):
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

    peer = other["ref"]
    directions = (cube.double() - src["x"].double()) @ bases[0][2].T
    writes, geo = realize(src["x"], directions, bases)
    fixed = bank[:, None].expand(-1, len(truth), -1)
    imposed, host_geo = realize(ref["x"], fixed, bases)
    opposite, other_geo = realize(peer["x"], fixed, bases)
    ids = list(p.GROUPS[0])
    result = {
        "baseline": native,
        "start": start,
        "liveR": packed(logits["rest"]),
        "coords": directions.tolist(),
        "paths": geo,
        "host": host_geo,
        "peer": other_geo,
        "arms": [],
        "factors": {},
    }

    def read(background, v, scalar):
        return packed(f.raw(lm, head, r.old.mix(background, v, scalar)))

    for j in range(5):
        arm = {
            k: score(s.factors(h, x)[2])
            for k, x in zip(p.WRITES, writes[j], strict=True)
        }
        for k, x, y in zip("DB", imposed[j], opposite[j], strict=True):
            gx, ux, mid = s.factors(h, x)
            gy, uy, _ = s.factors(h, y)
            arm["full" + k] = score(mid)
            pair = cross(gx[:, ids], ux[:, ids], gy[:, ids], uy[:, ids])
            if j == 0:
                result["factors"][k] = torch.stack(
                    (gx[:, ids], ux[:, ids], gy[:, ids], uy[:, ids]), 1
                ).tolist()
            for name, val in pair.items():
                z = ref["mid"].clone()
                z[:, ids] = val
                v = r.old.project(h.down_proj, z)
                arm[name + k] = read(ref, v, ref)
                if name == "own":
                    check(val.equal(mid[:, ids]), "native pair")
                    gain = dict(ref, mlp_gain=peer["mlp_gain"])
                    arm["outer" + k] = read(ref, v, peer)
                    arm["gain" + k] = read(gain, v, ref)
                    arm["scale" + k] = read(gain, v, peer)
                    edited = r.old.mix(ref, v, ref)
                    arm["late" + k] = packed(
                        f.raw(lm, head, rebase(edited, ref["final"], peer["final"]))
                    )
        check(set(arm) == set(p.ARMS), "scores")
        result["arms"].append(arm)
    restore()
    verify()
    return result


def rebase(edited, original, other):
    return (other.float() + (edited.float() - original.float())).to(other.dtype)


def cross(g, u, h, v):
    return {"own": g * u, "gate": h * u, "up": g * v, "both": h * v}


def get_cube(folder, record, job, i, states):
    path = folder / f"cube-{job}-{i}.safetensors"
    check(sha(path) == record["rows"][i]["cube"], "sealed cube")
    x = load_file(str(path), device=str(states["ref"]["x"].device))
    check(
        set(x) == {"000", *p.WRITES}
        and x["000"].equal(states["rest"]["x"])
        and x["111"].equal(states["ref"]["x"]),
        "native endpoints",
    )
    return torch.stack([x[k] for k in p.WRITES])


def prior_codes(folder):
    lock = folder / "library.json"
    info = preflight.read(lock)
    pair = folder / "bank.safetensors"
    check(
        sha(lock) == p.SEAL
        and info["source"] == p.old.old.spec()
        and info["numbers"] == 8
        and info["donors"] == 1536
        and info["bank"] == sha(pair),
        "unchanged library",
    )
    bank = load_file(str(pair))["DB"]
    check(bank.shape == (2, 4) and bank.dtype == torch.float64, "two four-vectors")
    return bank, info


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    trace = dest / f"trace-{job}.json"
    out = dest / f"caper-{job}.json"
    record = preflight.read(trace)
    check(
        dest.name == "pivot-581"
        and not out.exists()
        and record["job"] == job
        and record["spec"] == p.spec()
        and len(record["rows"]) == 16,
        "originals",
    )
    bank, library = prior_codes(folder)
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
    bank = bank.to(head.weight.device)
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
            get_cube(folder, record, job, i, states),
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
