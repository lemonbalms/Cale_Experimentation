"""Verify native additions and replay the first 73 writes in BF16 with frozen successors."""

import json

import torch
from safetensors.torch import save_file

from experiments.cale import full, preflight
from experiments.cale import pivot_clary_gpu as prev
from experiments.cale import pivot_ledger_gpu as ledger
from experiments.cale import pivot_senna as p
from experiments.cale.causal_stats import check

port = prev.port
sha = prev.pre.sha


def replay(start, host, donor):
    # Rows: one donor, one host, donor through i, unaltered, all donor.
    n = len(host)
    check(
        n > 0 and host.shape == donor.shape and start.shape == host.shape[1:],
        "write shape",
    )
    states = start.expand(3 * n + 2, *start.shape).clone()
    for i, (a, b) in enumerate(zip(host, donor, strict=True)):
        solo = states[i] + b
        omit = states[n + i] + a
        states[:n].add_(a)
        states[n : 2 * n].add_(b)
        states[i], states[n + i] = solo, omit
        states[2 * n : 2 * n + i].add_(a)
        states[2 * n + i : 3 * n].add_(b)
        states[-2].add_(a)
        states[-1].add_(b)
    check(
        states[0].equal(states[2 * n]) and states[-3].equal(states[-1]), "prefix bounds"
    )
    return states


def compare(t, other, v):
    check(
        t["start"].equal(other["start"])
        and t["b"][0]["x"][:, 40:56:3].equal(other["b"][0]["x"][:, 40:56:3]),
        "paired start",
    )
    x, y = [torch.stack(item["writes"]).to(v.device) for item in (t, other)]
    check(len(x) == len(p.WRITES), "write coverage")
    s = replay(t["start"].to(v.device), x, y)
    check(
        s[-2].equal(t["y35"].to(v.device)) and s[-1].equal(other["y35"].to(v.device)),
        "Y35 endpoints",
    )
    for write in t["bridge"]:
        s.add_(write.to(v.device))
    a = t["final"][0].to(v.device)
    check(len(t["bridge"]) == 5 and a.equal(s[-2]), "native A38")
    alpha = torch.stack([(row.double() - a.double()) @ v for row in s])
    check(
        torch.isfinite(alpha).all()
        and not alpha[-2].any()
        and alpha[-3].equal(alpha[-1]),
        "projected endpoints",
    )
    return alpha.cpu()


def forward(layer, t, i, counters):
    grid = layer.mlp.experts
    fold = prev.old.PrefixFold(grid, audit=counters[i][0] // 2 == i % 24)
    layer.mlp.experts = fold
    try:
        y, buf = ledger.take(layer, t["b"][0], t["states"]["clean"], False)
        rolled = ledger.st.forward(layer, t["b"][1], t["roll"])
        check(rolled.equal(y.roll(17, 0)) and fold.calls == 2, "permutation")
        for j, k in enumerate((fold.calls, fold.reference, fold.fallback)):
            counters[i][j] += k
        t["states"]["clean"] = y.cpu()
        t["roll"] = rolled.cpu()
        return y, buf
    finally:
        layer.mlp.experts = grid


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    path = dest / f"prefix-{job}.json"
    check(
        dest.name == "pivot-625"
        and not path.exists()
        and p.spec() == preflight.read(p.ROOT / "pivot-senna-inputs.json"),
        "inputs",
    )
    prior = preflight.read(p.ROOT / f"pivot-621/prefix-{job}.json")
    v = prev.old.prev.direction(folder)[0].cuda()
    check(sha(folder / "axes.safetensors") == p.AXIS, "axis")
    counters = [[0, 0, 0] for _ in range(40)]
    pair = []
    rows = []

    def step(layer, lm, head, i, t):
        if i == 0:
            t.update(start=t["states"]["clean"][:, -1].clone(), writes=[], bridge=[])
        y, r = forward(layer, t, i, counters)
        check(("ple" in r) == (i == 1), "PLE index")
        if i <= 35:
            t["writes"].extend(
                r[k].cpu() for k in ("ple", "attention", "mlp") if k in r
            )
            if i == 35:
                t["y35"] = y[:, -1].cpu()
        elif i <= 38:
            t["bridge"].append(r["attention"].cpu())
            if i < 38:
                t["bridge"].append(r["mlp"].cpu())
                return
            t["final"] = [r["before"].cpu(), r["mlp"].cpu()]
            pair.append(t)
            if len(pair) == 2:
                for j, row in enumerate(pair):
                    row["alpha"] = compare(row, pair[1 - j], v)
                for row in pair:
                    for key in ("writes", "start", "bridge", "y35"):
                        del row[key]
                pair.clear()
        else:
            t["final"].extend([r["attention"].cpu(), r["mlp"].cpu()])
            logits = prev.f.raw(lm, head, y[:, -1])
            check(
                prev.f.raw(lm, head, t.pop("roll")[:, -1].cuda()).equal(
                    logits.roll(17, 0)
                ),
                "permuted logits",
            )
            data = folder / f"terminal-{job}-{len(rows)}.safetensors"
            check(not data.exists(), "fresh terminal")
            save_file({"final": torch.stack(t.pop("final"))}, str(data))
            t["out"] = {
                "sealed": sha(data),
                "logits": port.ferry.edit.digest(logits),
                "alpha": t.pop("alpha").tolist(),
            }
            rows.append(t["out"])
            t.pop("states")

    out = port.compute(
        packed, source, job, step, prompts=lambda tok: p.encode(tok, job)
    )
    check(
        out["weights"] == prior["weights"]
        and not pair
        and len(rows) == 24
        and rows == out["rows"],
        "coverage",
    )
    out.update(spec=p.spec(), axis=p.AXIS, fold=counters, undo_layers=0)
    full.atomic(path, json.dumps(out, allow_nan=False, separators=(",", ":")) + "\n")
    print("prefix ready", job, flush=True)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(port.cli.cli().parse_args()))
