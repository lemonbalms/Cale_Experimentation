"""Swap one native factor and separately replay upstream transfers through that factor."""

import json

import torch
from safetensors.torch import load_file

from experiments.cale import full, preflight
from experiments.cale import pivot_caper_replay as old
from experiments.cale import pivot_caraway_single as reader
from experiments.cale import pivot_cassia as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_cassia_gpu import flip

a, port, s, r, f, m, sha = old.a, old.port, old.s, old.r, old.f, old.m, old.sha


def read_state(folder, record, job, i, device):
    path = folder / f"bounds-{job}-{i}.safetensors"
    check(sha(path) == record["rows"][i]["sealed"], "sealed states")
    x = load_file(str(path), device=str(device))
    tokens = x.pop("tokens")
    seq = [w for pair in p.words(i)[job::3] for w in pair]
    check(tokens.tolist() == [[ord(c) - 33 for c in w] for w in seq], "pair alignment")
    states = {k: {v: x[k + "/" + v] for v in s.KEEP} for k in ("ref", "rest")}
    return tokens, states


K = 140


def controls(source, dest, weight, delta):
    # Compute actual displacement in shared output space including both BF16 casts.
    src = source.double()
    moved = dest.double() - src
    left, right = moved.chunk(2, 1)
    rot = torch.cat([right, -left], 1)
    peers = weight[:, [386, 119]].T.double()
    peers = peers / peers.norm(dim=1, keepdim=True)
    size = moved.norm(dim=1) * delta.sign()
    vectors = torch.cat(
        (torch.stack([moved, rot, -rot]), size[None, :, None] * peers[:, None, :])
    )
    arms = a.axes.match(src, vectors, source.dtype)
    check(arms[0].equal(dest), "control endpoint")
    v = (arms.double() - src).transpose(0, 1)
    gram = v @ v.transpose(-1, -2)
    return list(arms), [gram[z::2].sum(0).tolist() for z in (0, 1)]


def swap(ref, peer, mode, same=False):
    gate = ref["act"][:, K]
    up = ref["up"][:, K]

    def donor(key):
        value = peer[key][:, K]
        return flip(value) if same else value

    if mode in ("gate", "both"):
        gate = donor("act")
    if mode in ("up", "both"):
        up = donor("up")
    if mode == "cut":
        up = torch.zeros_like(up)
    return gate * up


def offsets(first, other, peer, key, like):
    def values(t):
        v = torch.tensor(t["paths"][key]["up"], device=like.device, dtype=like.dtype)
        check(v.shape == (4, 64) and torch.isfinite(v).all(), "source edge")
        return v

    isolated = values(first)
    # Complement holds the receiving edge back in the donor. For answer-preserving
    # transfer the relevant donor is the other list in the same pair.
    reverse = values(other)
    reverse[3] = flip(reverse[3])
    base = peer["up"][:, K].expand(4, -1).clone()
    base[3] = flip(base[3])
    return isolated, reverse, base


def score_frame(
    h, restore, states, opposite, record, neighbor, truth, alt, lm, head, predict
):
    ref = states["ref"]
    peer = opposite["ref"]

    def raw(v):
        return f.raw(lm, head, r.old.mix(ref, v, ref))

    def packed(y):
        rows = m.vocab.pack(y, truth)
        return [
            row + [v]
            for row, v in zip(
                rows, y.gather(1, alt[:, None])[:, 0].tolist(), strict=True
            )
        ]

    def project(prod):
        mid = ref["mid"].clone()
        mid[:, K] = prod
        return r.old.project(h.down_proj, mid)

    logits = {k: f.raw(lm, head, x["final"]) for k, x in states.items()}

    def verify():
        for k, x in states.items():
            v = r.shared(h, x)
            y = r.old.mix(x, v, x)
            check(
                v.equal(x["shared"])
                and y.equal(x["final"])
                and f.raw(lm, head, y).equal(logits[k]),
                "all restored logits",
            )

    verify()
    out = {
        "baseline": packed(logits["ref"]),
        "prediction": predict(ref["x"]).tolist(),
        "gate": ref["act"][:, K].tolist(),
        "up": ref["up"][:, K].tolist(),
        "arms": {},
        "gram": {},
        "paths": {},
    }
    for key in p.MOVES:
        value = swap(ref, peer, key)
        dest = project(value)
        arms, geo = controls(
            ref["shared"],
            dest,
            h.down_proj.weight,
            value.double() - ref["mid"][:, K].double(),
        )
        if key == "cut":
            w = h.up_proj.weight
            try:
                w[K].zero_()
                _, u, z = s.factors(h, ref["x"])
                check(
                    not u[:, K].count_nonzero()
                    and z.equal(f.switch(ref["mid"], torch.zeros_like(z), [K]))
                    and r.old.project(h.down_proj, z).equal(dest),
                    "physical up removal",
                )
            finally:
                restore()
            verify()
        else:
            arms.append(project(swap(ref, peer, key, True)))
        out["gram"][key] = geo
        out["arms"][key] = [packed(raw(v)) for v in arms]
    gate = ref["act"][:, K]
    for key in p.EDGES:
        iso, reverse, base = offsets(record, neighbor, peer, key, gate)
        for label, left, right in [
            (key, iso, ref["up"][:, K].expand(4, -1)),
            ("need" + key, base, reverse),
        ]:

            def scores(q):
                return [packed(raw(project(gate * u))) for u in q]

            out["paths"][label] = {
                "lhs": scores(left),
                "rhs": scores(right),
                "delta": (left.double() - right.double()).tolist(),
            }
            q = out["paths"][label]
            if label == key:
                check(all(x == out["baseline"] for x in q["rhs"]), "unchanged host")
            else:
                check(
                    q["lhs"][:3] == [out["arms"]["up"][0]] * 3
                    and q["lhs"][3] == out["arms"]["up"][5],
                    "complete donor",
                )
    verify()
    return out


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    trace = dest / f"trace-{job}.json"
    out = dest / f"cassia-{job}.json"
    record = preflight.read(trace)
    check(
        dest.name == "pivot-593"
        and not out.exists()
        and record["job"] == job
        and record["spec"] == p.spec()
        and len(record["rows"]) == 24,
        "originals",
    )
    _, library = old.prior_codes(folder)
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
    _, restore = a.recovered(h, folder / f"path-{job}.safetensors", digest)
    path = folder / "up140.safetensors"
    predict = reader.restore(path, p.READER)
    check(load_file(str(path))["up"].equal(h.up_proj.weight[K].cpu()), "frozen up row")
    rows = []
    for i in range(24):
        tok, states = read_state(folder, record, job, i, head.weight.device)
        same, opposite = read_state(folder, record, job, i ^ 1, head.weight.device)
        truth = tok[:, p.position(i)].long()
        other = tok[:, p.position(i ^ 1)].long()
        check(
            tok.equal(same)
            and flip(other).equal(truth)
            and ((truth == 33) ^ (other == 33)).all(),
            "donor alignment",
        )
        alt = torch.where(truth == 33, other, truth)
        item = score_frame(
            h,
            restore,
            states,
            opposite,
            record["rows"][i],
            record["rows"][i ^ 1],
            truth,
            alt,
            lm,
            head,
            predict,
        )
        check(
            [v[:9] for v in item["baseline"]] == record["rows"][i]["baseline"],
            "verified host",
        )
        rows.append(item)
        print("replayed", job, i + 1, flush=True)
    data = {
        "job": job,
        "reader": p.READER,
        "trace": sha(trace),
        "weights": weights,
        "prior": digest,
        "rows": rows,
    }
    full.atomic(out, json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
