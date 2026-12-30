"""Replay five fixed substitutions and a projected residual with the native decoder."""

import json

import torch
from safetensors.torch import load_file

from experiments.cale import full, preflight
from experiments.cale import pivot_caper_replay as old
from experiments.cale import pivot_caraway_single as reader
from experiments.cale import pivot_cress as p
from experiments.cale.causal_stats import check
from experiments.cale.pivot_cress_gpu import SEAL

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


def operands(g, u, v, w, other, fixed):
    # No token identity, target, or predicted class is supplied to these edits.
    return {
        "up": g * w,
        "other": g * other,
        "fixed": g * fixed,
        "gate": v * u,
        "both": v * w,
    }


def score_frame(
    h, restore, states, opposite, record, other, fixed, truth, alt, lm, head, predict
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
        "paths": {},
    }
    g = ref["act"][:, K]
    u = ref["up"][:, K]
    v = peer["act"][:, K]
    w = peer["up"][:, K]
    products = operands(g, u, v, w, other, fixed)
    check(
        products["both"].equal(peer["mid"][:, K]) and (g * u).equal(ref["mid"][:, K]),
        "native products",
    )
    out["other"] = other.tolist()
    out["fixed"] = float(fixed.item())
    out["products"] = {k: q.tolist() for k, q in products.items()}

    def score(q):
        return packed(raw(project(q)))

    out["arms"] = {k: score(q) for k, q in products.items()}

    def tensor(x):
        return torch.tensor(x, dtype=g.dtype, device=g.device)

    out["full"] = score(g * tensor(record["full"]))
    for label in p.PATHS:
        out["paths"][label] = [
            score(g * tensor(x)) for x in record["paths"][label]["up"]
        ]
    w0 = h.up_proj.weight
    try:
        w0[K].zero_()
        _, u0, z = s.factors(h, ref["x"])
        check(
            not u0[:, K].count_nonzero()
            and z.equal(f.switch(ref["mid"], torch.zeros_like(z), [K]))
            and r.old.project(h.down_proj, z).equal(project(torch.zeros_like(g))),
            "weight deletion",
        )
    finally:
        restore()
    verify()
    return out


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    trace = dest / f"trace-{job}.json"
    out = dest / f"cress-{job}.json"
    record = preflight.read(trace)
    check(
        dest.name == "pivot-597"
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
    axes = folder / "axes.safetensors"
    check(sha(axes) == record["axis"] == SEAL, "reserved donors")
    bank = load_file(str(axes))["bank"]
    fixed = load_file(str(path))["threshold"].to(
        device=head.weight.device, dtype=torch.bfloat16
    )
    rows = []
    for i in range(24):
        tok, states = read_state(folder, record, job, i, head.weight.device)
        same, opposite = read_state(folder, record, job, i ^ 1, head.weight.device)
        other = bank[i % 4, p.donors(i, job)].to(head.weight.device)
        truth = tok[:, p.position(i)].long()
        alt = torch.tensor(
            [ord(c) - 33 for pair in p.rival(i)[job::3] for c in pair],
            device=head.weight.device,
        )
        check(tok.equal(same) and (alt != truth).all(), "paired order")
        item = score_frame(
            h,
            restore,
            states,
            opposite,
            record["rows"][i],
            other,
            fixed,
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
        "axis": SEAL,
        "trace": sha(trace),
        "weights": weights,
        "prior": digest,
        "rows": rows,
    }
    full.atomic(out, json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
