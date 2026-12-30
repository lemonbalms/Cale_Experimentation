"""Replace only the last shared-expert input on the restored U path."""

import json

import torch
from safetensors.torch import load_file

from experiments.cale import full, preflight
from experiments.cale import pivot_anise_math as axes
from experiments.cale import pivot_anise_strata as strata
from experiments.cale import pivot_sumac_replay as r
from experiments.cale.causal_stats import check

p, s, port, m, f, sha = axes.p, r.s, r.port, r.m, r.f, r.sha


def read_state(folder, record, job, i, device):
    path = folder / f"bounds-{job}-{i}.safetensors"
    check(sha(path) == record["rows"][i]["sealed"], "sealed states")
    x = load_file(str(path), device=str(device))
    tokens = x.pop("tokens")
    seq = [w for pair in p.words(i // 12, i // 4 % 3)[job::3] for w in pair]
    check(tokens.tolist() == [[ord(c) - 33 for c in w] for w in seq], "pair alignment")
    states = {k: {v: x[k + "/" + v] for v in s.KEEP} for k in ("ref", "rest")}
    return tokens, states


def recovered(h, path, digest):
    ids = [v for pair in p.GROUPS for v in pair]
    check(sha(path) == digest, "prior weights")
    saved = load_file(str(path))
    weights = r.matrices(h)
    for k, w in weights.items():
        check(w.dtype == saved[k].dtype and w[ids].cpu().equal(saved[k]), "prior rows")

    def restore():
        check(sha(path) == digest, "read-only archive")
        disk = load_file(str(path))
        for k, w in weights.items():
            w[ids] = disk[k].to(w.device)
            check(w[ids].cpu().equal(saved[k]), "reinstated rows")

    bases = []
    for pair in p.GROUPS:
        w = torch.stack([weights[k][v] for v in pair for k in ("gate", "up")])
        bases.append(axes.axes(w))
    return bases, restore


def score_frame(h, bases, restore, states, other, truth, lm, head):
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

    dx = displacement(states)
    moves, target = axes.project(bases, dx, displacement(other))
    span = moves[0, 6]
    residue = dx - span
    check(
        torch.allclose(
            residue @ bases[0][0].T, torch.zeros_like(target[6]), atol=1e-10, rtol=0
        ),
        "complement",
    )
    energy = torch.stack([x.square().sum(-1) for x in (dx, span, residue)], -1)
    check(
        torch.allclose(energy[:, 0], energy[:, 1] + energy[:, 2], atol=1e-10, rtol=0),
        "orthogonal split",
    )
    result = {
        "native": native,
        "start": start,
        "liveR": packed(logits["rest"]),
        "energy": energy.tolist(),
    }
    for op, side, sign in (("add", src, 1), ("cut", ref, -1)):
        origin = side["x"].double()
        changed = axes.match(origin, sign * moves, side["x"].dtype)
        gram = axes.gram(changed.double() - origin, bases[0][0], sign * target)
        arms = []
        for arm in changed:
            record = {}
            for part, x in zip(p.PARTS, arm, strict=True):
                mid = s.factors(h, x)[2]
                record[part] = score(mid)
                if part == "span":
                    record["clamp"] = score(
                        f.switch(mid, side["mid"], list(p.GROUPS[0]))
                    )
            arms.append(record)
        result[op] = {"arms": arms, "diagnostics": gram}
    restore()
    verify()
    return result


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    out = dest / f"anise-{job}.json"
    freeze = dest / "strata.json"
    records, locked = strata.freeze()
    check(
        dest.name == "pivot-573"
        and not out.exists()
        and preflight.read(freeze) == locked,
        "frozen margin stratum",
    )
    record = records[job]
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
    bases, restore = recovered(h, folder / f"path-{job}.safetensors", digest)
    rows = []
    for i in range(24):
        tok, states = read_state(folder, record, job, i, head.weight.device)
        same, other = read_state(folder, record, job, i ^ 1, head.weight.device)
        check(tok.equal(same), "matched opposite question")
        result = score_frame(
            h, bases, restore, states, other, tok[:, 5 * (i % 2)].long(), lm, head
        )
        check(result["native"] == record["rows"][i]["baseline"], "held-out original")
        rows.append(result)
        print("replayed", job, i + 1, flush=True)
    data = {
        "job": job,
        "strata": sha(freeze),
        "weights": weights,
        "prior": digest,
        "rows": rows,
    }
    full.atomic(out, json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
