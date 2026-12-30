"""Block and transplant two responses with host products and decoder fixed."""

import json
from contextlib import contextmanager

import torch
from safetensors.torch import load_file

from experiments.cale import full, preflight
from experiments.cale import pivot_caper_replay as old
from experiments.cale import pivot_chervil as p
from experiments.cale import pivot_chervil_reader as reader
from experiments.cale.causal_stats import check

a, port, s, r, f, m, sha = old.a, old.port, old.s, old.r, old.f, old.m, old.sha
IDS = list(p.GROUPS[0])


def read_state(folder, record, job, i, device):
    path = folder / f"bounds-{job}-{i}.safetensors"
    check(sha(path) == record["rows"][i]["sealed"], "sealed states")
    x = load_file(str(path), device=str(device))
    tokens = x.pop("tokens")
    seq = [w for pair in p.words(i // 8, i // 4 % 2)[job::3] for w in pair]
    check(tokens.tolist() == [[ord(c) - 33 for c in w] for w in seq], "pair alignment")
    states = {k: {v: x[k + "/" + v] for v in s.KEEP} for k in ("ref", "rest")}
    return tokens, states


def score_frame(h, bases, restore, states, other, truth, lm, head, bank, feature):
    ref = states["ref"]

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
    peer = other["ref"]
    fixed = bank[:, None].expand(-1, len(truth), -1)
    imposed, host_geo = old.realize(ref["x"], fixed, bases)
    opposite, other_geo = old.realize(peer["x"], fixed, bases)
    w, _, q = bases[0]
    shift = (bank.cpu() @ q.cpu()) @ w[:2].cpu().T
    x = ref["x"].cpu()
    prediction = reader.predict(x, *feature)
    comparator = reader.predict(x, w[:2].cpu(), shift)
    out = {
        "baseline": native,
        "liveR": packed(logits["rest"]),
        "host": host_geo,
        "peer": other_geo,
        "prediction": torch.cat((prediction, comparator[:, :1]), 1).tolist(),
        "arms": [],
        "products": {},
    }

    def operands(row):
        return torch.stack([row["act"][:, IDS], row["up"][:, IDS]])

    def shifted(v):
        g, u, _ = s.factors(h, v)
        return torch.stack([g[:, IDS], u[:, IDS]])

    host, donor = operands(ref), operands(peer)
    check(
        (host[0] * host[1]).equal(ref["mid"][:, IDS])
        and (donor[0] * donor[1]).equal(peer["mid"][:, IDS]),
        "recorded products",
    )
    out["base"] = torch.stack([host, donor]).tolist()
    blocks = []
    for j in range(5):
        arm = {}
        cache = {}
        for k, x1, x2 in zip("DB", imposed[j], opposite[j], strict=True):
            first, second = shifted(x1), shifted(x2)
            cells = conditions(host, donor, first, second)
            if j == 0:
                out["products"][k] = {
                    "operands": torch.stack([first, second]).tolist(),
                    "mid": {name: value.tolist() for name, value in cells.items()},
                }
            for name, val in cells.items():
                z = ref["mid"].clone()
                z[:, IDS] = val
                arm[name + k] = score(z)
                if name in ("HH", "OO"):
                    cache[name + k] = z
        blocks.append(cache)
        out["arms"].append(arm)
    for name, channel in zip("AB", IDS, strict=True):
        with removed(h.down_proj.weight, channel, restore):
            for arm, cache in zip(out["arms"], blocks, strict=True):
                for key, value in cache.items():
                    arm["cut" + name + "_" + key[1:]] = score(value)
            probe = blocks[0]["OOD"]
            alt = probe.clone()
            alt[:, channel] = 0
            check(
                r.old.project(h.down_proj, probe).equal(
                    r.old.project(h.down_proj, alt)
                ),
                "physical block",
            )
        verify()
    check(all(set(arm) == set(p.ARMS) for arm in out["arms"]), "cell coverage")
    return out


@contextmanager
def removed(matrix, channel, restore):
    native = matrix.clone()
    try:
        check(matrix[:, channel].count_nonzero().item() > 0, "nonempty column")
        matrix[:, channel].zero_()
        check(matrix[:, channel].count_nonzero().item() == 0, "removed column")
        yield
    finally:
        restore()
        check(matrix.equal(native), "exact column recovery")


def anchored(base, y, origin):
    return (base.double() + (y.double() - origin.double())).to(base.dtype)


def conditions(host, other, x, y):
    def prod(t):
        return t[0] * t[1]

    h, o = prod(host), prod(other)
    a, b = prod(x), prod(y)
    z = {"H": a, "O": anchored(h, b, o), "Z": h}
    cells = {
        k: torch.stack([z[c][:, i] for i, c in enumerate(k)], 1) for k in p.CELLS[:8]
    }
    cells.update(abs=b, base=anchored(o, a, h))
    for mode in ("Base", "Step"):
        for tag, idx in (("g", [0]), ("u", [1]), ("gu", [0, 1])):
            origin = host.clone()
            shifted = x.clone()
            if mode == "Base":
                origin[idx] = other[idx]
                shifted[idx] = anchored(other[idx], x[idx], host[idx])
            else:
                shifted[idx] = anchored(host[idx], y[idx], other[idx])
            cells[tag + mode] = anchored(h, prod(shifted), prod(origin))
    return cells


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    trace = dest / f"trace-{job}.json"
    out = dest / f"chervil-{job}.json"
    record = preflight.read(trace)
    check(
        dest.name == "pivot-585"
        and not out.exists()
        and record["job"] == job
        and record["spec"] == p.spec()
        and len(record["rows"]) == 16,
        "originals",
    )
    bank, library = old.prior_codes(folder)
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
    path = folder / f"reader-{job}.safetensors"
    w, _, q = bases[0]
    digest_reader = reader.extract(path, w, bank, q)
    feature = reader.read(path, digest_reader)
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
            feature,
        )
        check(result["baseline"] == record["rows"][i]["baseline"], "held-out original")
        rows.append(result)
        print("replayed", job, i + 1, flush=True)
    data = {
        "job": job,
        "reader": digest_reader,
        "bytes": path.stat().st_size,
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
