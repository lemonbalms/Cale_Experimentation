"""Independent trial ledger, replay contrasts, six-domain masks and WSP search."""

import argparse
from pathlib import Path

import numpy as np

from experiments.cale import (
    cross_masks,
    full,
    lab_adapt,
    lab_report,
    preflight,
    protocol,
    replay,
    replication_report,
    wsp_harness,
)
from experiments.cale import lab_plan as lab
from experiments.cale import replication as rep

DOMAINS = (*lab.DOMAINS, "parity")
PHASES = {"practice": 10, "dev": 10, "test": 20}
CANDIDATES = ("energy", "geometry", "combined", "layers", "experts", "adaptive")
CUTS = {"cut75": 1310720, "cut875": 655360, "cut95": 262144}


def panel():
    rng = np.random.default_rng(170028)
    rows = []
    for phase, n in PHASES.items():
        old = lab.generate(seed=9817231)
        for g in DOMAINS:
            if g == "parity":
                for i in range(n):
                    a, b, c, d = map(
                        int, rng.choice(np.arange(105, 999, 2), 4, replace=False)
                    )
                    opts = [str(a), str(b), str(c), str(d)]
                    k = int(rng.integers(4))
                    opts[k] = str(int(opts[k]) + 1)
                    rows.append(
                        {
                            "panel": phase,
                            "id": f"{phase}-parity-{i:03}",
                            "question": "Which of these integers is even?",
                            "options": opts,
                            "group": g,
                            "gold": k,
                        }
                    )
                continue
            sub = [r for r in old if r["panel"] == phase and r["group"] == g][:n]
            for r in sub:
                gold = r["options"].pop(r["gold"])
                rng.shuffle(r["options"])
                r["options"].insert(r["gold"], gold)
                rows.append(r)
    if len({lab.text(r) for r in rows}) != len(rows):
        raise ValueError("overlap")
    return rows


def freeze(root):
    rows = panel()
    contract = {
        "rows": lab.digest(rows),
        "revision": preflight.REVISION,
        "candidates": list(CANDIDATES),
        "cuts": CUTS,
        "domains": list(DOMAINS),
        "objectives": "Rank candidates on development accuracy, then mean answer log probability. Report every condition. Original and packed are controls.",
        "ablation": "Highest-energy channel per layer, pooled top 1 percent within each layer, adjacent five-layer blocks and matched core removals.",
        "registry": "Use specialist if its development count is no worse than parent. Unknown requests fall back.",
    }
    root.mkdir(exist_ok=True, parents=True)
    if (root / "study.json").exists() and preflight.read(
        root / "study.json"
    ) != contract:
        raise ValueError("different trial")
    full.dump(root / "study.json", contract)
    print("PLAN", lab.digest(contract), len(rows))


def read_panel(root, phase):
    rows = panel()
    if preflight.read(root / "study.json")["rows"] != lab.digest(rows):
        raise ValueError("changed prompts")
    return [r for r in rows if r["panel"] == phase]


def ranks(v):
    x = np.asarray(v)
    return np.array([(np.sum(x < a) + 0.5 * np.sum(x == a)) for a in x])


def stage17(root, old, new):
    rows, _, sig = replay.contract(old, new)
    preds, details = replication_report.merge(root / "replay", rows, sig)
    test = [r for r in rows if r["panel"] == "test"]
    ref = preflight.read(old / "export/library-choices.json")
    prev = preflight.read(new / "export/replication-report.json")["analysis"]
    choices = {
        k: "".join(lab.LETTERS[p[r["id"]]] for r in test) for k, p in preds.items()
    }
    scores = {k: lab_report.totals(test, p) for k, p in preds.items()}
    scores = {k: v | {"total": sum(v.values())} for k, v in scores.items()}
    agreement = {
        k: sum(
            a == b
            for a, b in zip(
                choices[k], ref["rand_task" if k == "previous" else k], strict=True
            )
        )
        for k in rep.NAMES[:4]
    }
    result = {}
    for metric in (*lab.DOMAINS, "total"):
        a, b = [
            np.array([s[k][metric] for k in rep.NAMES[4:]])
            for s in [scores, prev["scores"]]
        ]
        result[metric] = {
            "old_mean": float(a.mean()),
            "new_mean": float(b.mean()),
            "range": [int(a.min()), int(a.max())],
            "rank_corr": round(float(np.corrcoef(ranks(a), ranks(b))[0, 1]), 5)
            if a.std() and b.std()
            else None,
            "at_least_old_seed": int((a >= scores["previous"][metric]).sum()),
        }
    out = {
        "revision": preflight.REVISION,
        "signature": sig,
        "shards": details,
        "summary": result,
        "scores": scores,
        "agreement": agreement,
    }
    full.dump(root / "replay.json", out)
    full.dump(root / "replay-choices.json", choices)
    print(agreement, result["total"], flush=True)


def save_masks(root, masks):
    folder = root / "maps"
    folder.mkdir(exist_ok=True)
    info = {}
    for name, m in masks.items():
        if m.dtype != bool or m.shape != protocol.SHAPE:
            raise ValueError("wrong mask")
        data = cross_masks.packed(m)
        info[name] = {"sha": rep.sha(data), "kept": int(m.sum())}
        (folder / (name + ".bits")).write_bytes(data)
    full.dump(root / "maps.json", info)
    return info


def masks(root):
    result = {}
    for name, meta in preflight.read(root / "maps.json").items():
        data = (root / "maps" / (name + ".bits")).read_bytes()
        if rep.sha(data) != meta["sha"]:
            raise ValueError("changed mask")
        result[name] = cross_masks.unpack(data, protocol.SHAPE)
    return result


def objective(logits, rows):
    x = np.array([logits[r["id"]] for r in rows], np.float64)
    if x.shape != (len(rows), 4) or not np.isfinite(x).all():
        raise ValueError("invalid choices")
    gold = np.array([r["gold"] for r in rows])
    lp = x[np.arange(len(rows)), gold] - np.logaddexp.reduce(x, axis=1)
    return {
        "correct": int((x.argmax(1) == gold).sum()),
        "n": len(rows),
        "logp": float(lp.mean()),
        "p": float(np.exp(lp).mean()),
    }


def importance(old):
    with np.load(old / "energy.npz", allow_pickle=False) as archive:
        energies = [archive[k] for k in lab.DOMAINS]
    return np.maximum.reduce(energies)


def affected(layer, mode, energy, packed):
    order = np.flatnonzero(packed)
    n = 1 if mode == "one" else max(1, round(len(order) * 0.01))
    select = order[np.argpartition(-energy.ravel()[order], n - 1)[:n]]
    m = packed.copy()
    m.ravel()[select] = False
    return m


def interventions():
    return (
        ["packed", "core", "remove_core", "remove_random", "only_random"]
        + [f"{op}{i}" for op in ("one", "top") for i in range(40)]
        + [f"block{i}" for i in range(8)]
        + [f"pair{i}" for i in range(7)]
    )


def changes(name, i):
    for op in ("one", "top", "block", "pair"):
        if name.startswith(op):
            j = int(name[len(op) :])
            if (
                (op in ("one", "top") and i == j)
                or (op == "block" and i // 5 == j)
                or (op == "pair" and i // 5 in (j, j + 1))
            ):
                return "one" if op == "one" else "top"
    return "packed"


def characterize(root):
    rows = read_panel(root, "practice")
    results = {}
    for j in range(3):
        shard = preflight.read(root / f"ablate-{j}.json")
        if set(shard["scores"]) != set(interventions()[j::3]):
            raise ValueError("bad partition")
        for name, data in shard["scores"].items():
            if set(data) != {r["id"] for r in rows}:
                raise ValueError("incomplete ablation")
            results[name] = objective(data, rows)
    base = results["packed"]["p"]
    dp = {k: 100 * (base - v["p"]) for k, v in results.items()}
    synergy = [dp[f"pair{i}"] - dp[f"block{i}"] - dp[f"block{i + 1}"] for i in range(7)]
    full.dump(
        root / "causal.json",
        {
            "scores": results,
            "drop_pp": dp,
            "interaction_pp": synergy,
            "geometry": preflight.read(root / "geometry.json"),
        },
    )
    return dp


def per_expert(scores, packed, budget):
    k = np.asarray(budget)
    priority = np.where(packed, scores, -np.inf)
    order = np.argsort(-priority, axis=-1, kind="stable")
    ranks = np.argsort(order, axis=-1)
    return (ranks < k[..., None]) & packed


def allocate(root, old):
    dp = characterize(root)
    base = lab.masks(old)
    parent = base["packed"]
    count = round(0.85 * parent.sum())
    with np.load(root / "activities.npz") as archive:
        energy = {g: archive[g] for g in DOMAINS}
        norm = archive["norm"]
    pooled = np.maximum.reduce(list(energy.values()))
    act = np.sqrt(pooled)
    geo = act * norm
    layer = np.array([max(0, dp[f"top{i}"]) for i in range(40)], np.float32)
    layer = 1 + layer / max(float(layer.max()), 1e-6)
    combined = geo * layer[:, None, None]
    # Use activation as an independent tie-breaker on unobserved rows.
    ref = importance(old)
    combined += np.sqrt(ref) * 1e-5
    top = lab_adapt.top
    m = {
        "packed": parent,
        "core": base["core"],
        "energy": top(act, parent, count),
        "geometry": top(geo, parent, count),
        "combined": top(combined, parent, count),
    }
    cap = parent.sum(2)
    # Hold expert counts fixed while changing channel identity.
    m["experts"] = per_expert(combined, parent, base["math"].sum(-1))
    m["layers"] = np.stack(
        [top(combined[i], parent[i], int(base["math"][i].sum())) for i in range(40)]
    )
    # Give more of the available rows to sensitive layers, and to high-use experts within them.
    load = pooled.sum(-1)
    coef = 1 + np.sqrt(load / np.maximum(load.max(1, keepdims=True), 1e-15))
    prior = combined * coef[:, :, None]
    m["adaptive"] = top(prior, parent, count)
    for name, n in CUTS.items():
        m[name] = top(prior, parent, n)
    m["uniform64"] = per_expert(prior, parent, np.minimum(64, cap))
    for g in DOMAINS:
        scale = np.sqrt(energy[g]) * norm
        m[g] = top(scale + geo * 0.05, parent, count)
    votes = np.stack([m[g] for g in DOMAINS]).sum(0)
    m["union"] = votes > 0
    m["intersection"] = votes == len(DOMAINS)
    m["vote"] = top(votes + prior / (1 + prior.max()), parent, count)
    if any((v & ~parent).any() for v in m.values()):
        raise ValueError("unpacked channel")
    if any(m[k].sum() != count for k in CANDIDATES):
        raise ValueError("unequal budget")
    info = save_masks(root, m)
    np.save(root / "rank.npy", prior)
    print("MASKS", len(m), info["uniform64"], flush=True)
    reserve(root)


def collate(root, phase):
    rows = read_panel(root, phase)
    records = {}
    for j in range(3):
        data = preflight.read(root / f"{phase}-{j}.json")
        for k, v in data["scores"].items():
            if k in records or set(v) != {r["id"] for r in rows}:
                raise ValueError("invalid panel")
            records[k] = v
    if set(records) != (set(masks(root)) | {"original"}):
        raise ValueError("missing arms")
    return rows, records


def reserve(root):
    dev = read_panel(root, "dev")
    # Charge each evaluation on the held-back development panel, never on the final panel.
    plan = lab.digest([preflight.read(root / "maps.json"), dev])
    ledger = root / "search.json"
    if (root / "policy.json").exists():
        return
    book = wsp_harness.PassBook(ledger, plan, {"search": len(CANDIDATES) * 3})
    for k in CANDIDATES:
        for start in range(0, len(dev), 20):
            op = f"{k}/{start}"
            if not any(rec["operation"] == op for rec in book.load_state()["log"]):
                book.reserve("search", op, len(dev[start : start + 20]))


def select(root):
    dev, records = collate(root, "dev")
    plan = lab.digest([preflight.read(root / "maps.json"), dev])
    ledger = preflight.read(root / "search.json")
    if ledger["plan"] != plan or ledger["runs_used"] != {"search": len(CANDIDATES) * 3}:
        raise ValueError("missing budget")
    scores = {k: objective(x, dev) for k, x in records.items()}
    best = max(CANDIDATES, key=lambda k: (scores[k]["correct"], scores[k]["logp"]))
    routes = {}
    for g in DOMAINS:
        rows = [r for r in dev if r["group"] == g]
        routes[g] = (
            g
            if objective(records[g], rows)["correct"]
            >= objective(records["packed"], rows)["correct"]
            else "packed"
        )
    full.dump(
        root / "policy.json",
        {"plan": plan, "search": best, "routes": routes, "dev": scores},
    )
    print("SELECTED", best, routes, flush=True)


def finish(root):
    policy = preflight.read(root / "policy.json")
    rows, records = collate(root, "test")
    all_scores = {k: objective(v, rows) for k, v in records.items()}
    test = {g: [r for r in rows if r["group"] == g] for g in DOMAINS}
    each = {
        k: {g: objective(v, sub)["correct"] for g, sub in test.items()}
        for k, v in records.items()
    }
    full.dump(
        root / "comparison.json",
        {"policy": policy, "totals": all_scores, "per_domain": each},
    )
    print("TEST", [(k, v["correct"]) for k, v in all_scores.items()])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("op", choices=["freeze", "replay", "allocate", "select", "finish"])
    p.add_argument("root", type=Path)
    p.add_argument("--old", type=Path)
    p.add_argument("--new", type=Path)
    a = p.parse_args()
    if a.op == "replay":
        stage17(a.root, a.old, a.new)
    elif a.op == "allocate":
        allocate(a.root, a.old)
    else:
        {"freeze": freeze, "select": select, "finish": finish}[a.op](a.root)
