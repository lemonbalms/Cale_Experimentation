"""Open only a committed screen, change actual projection columns and replay all logits."""

import json

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import full, preflight
from experiments.cale import pivot_fennel_gpu as f
from experiments.cale import pivot_fennel_select as ranking
from experiments.cale.causal_stats import check

p, m, port, old = f.p, f.m, f.g.port, f.old
sha = port.capture.file_hash


def perturb(base, target, order):
    # Use a common permutation at the source and destination for a paired deletion.
    delta = (target.float() - base.float()).gather(1, order).reshape(len(base), -1, 2)
    rot = torch.stack((delta[:, :, 1], -delta[:, :, 0]), dim=2).flatten(1)
    move = torch.empty_like(rot).scatter_(1, order, rot)
    return [target, *[(base.float() + q * move).to(base.dtype) for q in (1, -1)]]


def geometry(base, vs, masks):
    delta = [v.float() - base.float() for v in vs]
    return [m.gram(*(v[t] for v in delta)) for t in masks]


def archive(proj, folder, job, groups):
    w = proj.weight
    path = folder / f"columns-{job}.safetensors"
    ids = [i for group in groups for i in group]
    check(len(set(ids)) == len(ids) == 96 and not path.exists(), "unique new archive")
    data = w[:, ids].cpu().contiguous()
    save_file({"columns": data}, str(path))
    ref = sha(path)
    origin = m.digest(w)

    def restore():
        back = load_file(str(path))["columns"]
        check(
            sha(path) == ref and back.dtype == w.dtype and back.equal(data),
            "saved block",
        )
        w[:, ids] = back.to(w.device)
        check(m.digest(w) == origin, "restored full down projection")

    return ref, restore


def erase(proj, states, ids, restore):
    try:
        proj.weight[:, ids] = 0
        check(not proj.weight[:, ids].any(), "removed columns")
        return {
            k: old.project(proj, r["mid"]) for k, r in states.items() if k in p.ENDS
        }
    finally:
        restore()


def unpack(path, seal, job, i, device):
    check(sha(path) == seal, "sealed terminal state")
    x = load_file(str(path), device=str(device))
    rows = p.pairs()[(i // 4) * 96 + job : (i // 4 + 1) * 96 : 3]
    words = [a for pair in rows for a in pair]
    for j, k in ((0, "first"), (-1, "last")):
        check(x[k].tolist() == [ord(w[j]) - 33 for w in words], "frame alignment")
    first = x.pop("first")
    last = x.pop("last")
    r = {k: {v: x.pop(k + "/" + v) for v in f.KEEP} for k in p.MODES}
    check(not x, "known state")
    masks = [last == j for j in ((32, 34) if i < 8 else (33, 35))]
    check(all(t.sum() == 32 for t in masks), "balanced")
    return first, masks, r


def measure(lm, head, proj, restore, first, masks, r, groups):
    host = r["ref"]
    V = host["shared"]
    order = V.abs().argsort(dim=1, stable=True)

    def packed(y):
        return m.vocab.pack(y, first)

    def score(v, state=host):
        return packed(f.raw(lm, head, old.mix(state, v, state)))

    refs = {}
    for k, row in r.items():
        z = old.mix(row, old.project(proj, row["mid"]), row)
        check(
            z.equal(row["final"])
            and old.project(proj, row["mid"]).equal(row["shared"]),
            "native endpoint",
        )
        refs[k] = f.raw(lm, head, z)
    live = {k: packed(y) for k, y in refs.items()}

    def verify():
        for k in p.ENDS:
            row = r[k]
            v = old.project(proj, row["mid"])
            z = old.mix(row, v, row)
            check(
                v.equal(row["shared"])
                and z.equal(row["final"])
                and f.raw(lm, head, z).equal(refs[k]),
                "exact replay after reloading",
            )

    # Clamp source V in each recipient, including both 38 rotations.
    start = {
        e: {
            k: score(r[key]["shared"], r[k]) for k in ("ref", e + ".plus", e + ".minus")
        }
        for e, key in p.EDGES.items()
    }
    sizes = {}
    for size in p.SIZES:
        arms = []
        for j, group in enumerate(groups):
            ids = group[:size]
            erased = erase(proj, r, ids, restore)
            verify()

            def pack_change(base, new, shared_order=order, j=j):
                arms = perturb(base, new, shared_order) if j == 0 else [new]
                return {
                    "scores": [score(x) for x in arms],
                    "grams": geometry(base, arms if j == 0 else [new] * 3, masks),
                }

            v = {"ref": pack_change(V, erased["ref"])}
            for e, key in p.EDGES.items():
                src = r[key]["mid"]
                a = r[key]["shared"]
                v[e] = {
                    "insert": pack_change(
                        a,
                        old.project(proj, f.switch(src, host["mid"], ids)),
                        a.abs().argsort(dim=1, stable=True),
                    ),
                    "block": pack_change(
                        V, old.project(proj, f.switch(host["mid"], src, ids))
                    ),
                    "erase": pack_change(a, erased[key]),
                }
            arms.append(v)
        sizes[str(size)] = arms
    return {"live": live, "start": start, "sizes": sizes}


@torch.inference_mode()
def run(dest, packed, source, folder, job, verify_ties=False):
    out = dest / f"fennel-{job}.json"
    frozen = dest / "ranking.json"
    check(out.is_file() == verify_ties and frozen.is_file(), "new validation")
    records, choose = ranking.select()
    check(choose == preflight.read(frozen), "frozen rank")
    if verify_ties:
        exact = ranking.canonical(records)
        ranking.check_sets(choose, exact)
        groups = exact["groups"]
        previous = preflight.read(out)
        check(
            previous["ranking"] == sha(frozen)
            and previous["groups"] == choose["groups"],
            "original grouping",
        )
    else:
        groups = choose["groups"]
    lm, head, _ = port.base.load(packed)
    idx = source / "model.safetensors.index.json"
    check(sha(idx) == p.spec()["index"], "checkpoint")
    index = preflight.check_index(preflight.read(idx))
    weights = port.ferry.verify(lm, source, index)
    record = records[job]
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
    proj = lm.layers[39].mlp.shared_expert.down_proj
    target = folder
    if verify_ties:
        target = folder / f"recheck-{job}"
        target.mkdir()
    ref, restore = archive(proj, target, job, groups)
    rows = []
    for i in range(16):
        x = unpack(
            folder / f"terminal-{job}-{i}.safetensors",
            record["rows"][2 + i]["sealed"],
            job,
            i,
            head.weight.device,
        )
        rows.append(measure(lm, head, proj, restore, *x, groups))
        print("replayed", job, i + 1, flush=True)
    if verify_ties:
        check(previous["rows"] == rows, "all scores and geometry exactly reproduced")
        print("identical", job, len(rows), sha(out), flush=True)
        return
    full.atomic(
        out,
        json.dumps(
            {
                "job": job,
                "ranking": sha(frozen),
                "groups": groups,
                "columns": ref,
                "weights": weights,
                "rows": rows,
            },
            allow_nan=False,
            separators=(",", ":"),
        )
        + "\n",
    )


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    parser = port.cli.cli()
    parser.add_argument("--verify-ties", action="store_true")
    run(**vars(parser.parse_args()))
