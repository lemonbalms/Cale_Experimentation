"""Intervene on SiLU and up inputs and physically exchange checkpoint rows/columns."""

import json
from contextlib import contextmanager

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import full, preflight
from experiments.cale import pivot_sumac_gpu as s
from experiments.cale.causal_stats import check

p, m, port, f = s.p, s.m, s.g.port, s.f
old = f.old
sha = port.capture.file_hash
ROUTES = [(k, 0) for k in p.DEST] + [("ref", 1), ("ref", 2)]


def matrices(h):
    return {
        "gate": h.gate_proj.weight,
        "up": h.up_proj.weight,
        "output": h.down_proj.weight.T,
    }


def archive(h, folder, job):
    weights = matrices(h)
    ids = [a for pair in p.GROUPS for a in pair]
    path = folder / f"path-{job}.safetensors"
    check(not path.exists() and len(set(ids)) == 6, "fresh private bundle")
    saved = {k: w[ids].cpu().contiguous() for k, w in weights.items()}
    origin = {k: m.digest(w.contiguous()) for k, w in weights.items()}
    save_file(saved, str(path))
    ref = sha(path)

    def restore():
        check(sha(path) == ref, "intact bundle")
        disk = load_file(str(path))
        for k, w in weights.items():
            back = disk[k]
            check(back.dtype == w.dtype and back.equal(saved[k]), "on-disk weights")
            w[ids] = back.to(w.device)
            check(m.digest(w.contiguous()) == origin[k], "complete matrix restoration")

    return ref, restore


def changed(k, op):
    return (
        op in (k, "all")
        or (k != "output" and op == "inputs")
        or (k == "output" and op.startswith("off"))
    )


@contextmanager
def swap(h, pair, op, restore):
    check(op in p.ALTER, "edit")
    ids = list(pair)
    try:
        norm = 0.0
        for k, w in matrices(h).items():
            if not changed(k, op):
                continue
            orig = w[ids]
            if op.startswith("off"):
                new = orig.clone()
                for letter in op[3:]:
                    new["ab".index(letter)] = 0
            else:
                new = orig.flip(0)
            w[ids] = new
            check(w[ids].equal(new), "physical edit")
            norm += (new.double() - orig.double()).square().sum().item()
        yield norm**0.5
    finally:
        restore()


def injections(src, tgt, pair):
    a, b = pair
    for key, ids in zip(p.MASKS, ([a], [b], list(pair)), strict=True):
        yield key, f.switch(src["mid"], tgt["mid"], ids)
        yield "hold" + key, f.switch(tgt["mid"], src["mid"], ids)
    for letter, j in zip("ab", pair, strict=True):
        for code, u, v in (("g", tgt, src), ("u", src, tgt)):
            yield code + letter, f.switch(src["mid"], u["act"] * v["up"], [j])


def unpack(path, seal, job, i, device):
    check(sha(path) == seal, "sealed state")
    x = load_file(str(path), device=str(device))
    tokens = x.pop("tokens")
    seq = [w for pair in p.words(i // 12, i // 4 % 3)[job::3] for w in pair]
    check(
        tokens.tolist() == [[ord(c) - 33 for c in w] for w in seq],
        "boundaries and middles",
    )
    r = {k: {key: x.pop(k + "/" + key) for key in s.KEEP} for k in s.MODES}
    check(not x, "known states")
    return tokens[:, 5 * (i % 2)].long(), r


def shared(h, row, pair=(), op=""):
    act, up, mid = s.factors(h, row["x"])
    for k, value, name in (("act", act, "gate"), ("up", up, "up")):
        target = row[k]
        if changed(name, op):
            target = target.clone()
            target[:, list(pair)] = row[k][:, list(reversed(pair))]
        check(value.equal(target), "input factor")
    if not pair:
        check(mid.equal(row["mid"]), "identical product")
    return old.project(h.down_proj, mid)


def measure(lm, head, h, restore, truth, r):
    def packed(y):
        return m.vocab.pack(y, truth)

    def score(v, row):
        return packed(f.raw(lm, head, old.mix(row, v, row)))

    refs = {}

    def verify():
        for k, row in r.items():
            v = shared(h, row)
            z = old.mix(row, v, row)
            y = f.raw(lm, head, z)
            check(
                v.equal(row["shared"])
                and z.equal(row["final"])
                and y.equal(refs.setdefault(k, y)),
                "restore all logits",
            )

    verify()
    src = r["rest"]
    live = {k: packed(y) for k, y in refs.items()}
    start = {k: score(src["shared"], r[k]) for k in p.DEST}
    arms = []
    for k, j in ROUTES:
        arms.append(
            {
                key: score(old.project(h.down_proj, x), r[k])
                for key, x in injections(src, r[k], p.GROUPS[j])
            }
        )
    norms = []
    residual = []
    for j, pair in enumerate(p.GROUPS):
        sizes = {}
        errors = {}
        for op in p.ALTER:
            with swap(h, pair, op, restore) as sizes[op]:
                vals = {
                    k: shared(h, row, pair, op)
                    for k, row in r.items()
                    if j == 0 or k in ("rest", "ref")
                }
                for entry, (k, g) in zip(arms, ROUTES, strict=True):
                    if j == g:
                        entry[op] = [score(vals[u], r[k]) for u in ("rest", k)]
                if op == "all":
                    for k, v in vals.items():
                        z = old.mix(r[k], v, r[k])
                        delta = (f.raw(lm, head, z).float() - refs[k].float()).abs()
                        errors[k] = [delta.max().item(), delta.count_nonzero().item()]
        verify()
        norms.append(sizes)
        residual.append(errors)
    factors = {
        k: {
            key: row[key][:, list(p.GROUPS[0])].tolist() for key in ("act", "up", "mid")
        }
        for k, row in r.items()
    }
    return {
        "live": live,
        "start": start,
        "arms": arms,
        "norms": norms,
        "permutation": residual,
        "factors": factors,
    }


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    out = dest / f"sumac-{job}.json"
    trace = dest / f"trace-{job}.json"
    record = preflight.read(trace)
    check(
        dest.name == "pivot-569"
        and not out.exists()
        and record["spec"] == p.spec()
        and len(record["rows"]) == 24,
        "fresh replay",
    )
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
    prior = folder / "shared-223-140.safetensors"
    write = load_file(str(prior))["write"]
    check(
        write.equal(h.down_proj.weight[:, list(p.GROUPS[0])].cpu())
        and write.dtype == h.down_proj.weight.dtype,
        "prior columns",
    )
    ref, restore = archive(h, folder, job)
    rows = []
    for i, t in enumerate(record["rows"]):
        truth, r = unpack(
            folder / f"bounds-{job}-{i}.safetensors",
            t["sealed"],
            job,
            i,
            head.weight.device,
        )
        rows.append(measure(lm, head, h, restore, truth, r))
        print("replayed", job, i + 1, flush=True)
    data = {
        "job": job,
        "trace": sha(trace),
        "weights": weights,
        "prior": sha(prior),
        "bundle": ref,
        "rows": rows,
    }
    full.atomic(out, json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
