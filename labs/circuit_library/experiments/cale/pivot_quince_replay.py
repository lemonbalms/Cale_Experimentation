"""Replay only the two old high-error examples in their original 64-row batches."""

import hashlib
import json
from unittest.mock import patch

import torch
from torch.nn import functional as F

from experiments.cale import lab_plan
from experiments.cale import pivot_cocoa as old
from experiments.cale import pivot_quince_gpu as gpu
from experiments.cale.causal_stats import check

path, prior = gpu.path, gpu.prior
base = prior.g.base
# Worker, frame, row, old endpoint type. Never used to choose new prompts.
CASES = {1: (6, 57, "scale"), 2: (11, 2, "direct")}


def indices(x):
    return x.flatten().nonzero().flatten().tolist()


def replay(r, switched, mat, weights, rows, n, kind, record):
    start = r["mid"].clone()
    start[:, 116] = switched[:, 116]
    inputs = start, r["mid"]
    actual = [path.column.project(v, mat) for v in inputs]
    fp64 = [F.linear(v.double(), mat.double()) for v in inputs]
    fp32 = [F.linear(v.float(), mat.float()) for v in inputs]
    tiled = [F.linear(v.float().repeat(64, 1), mat.float())[:64] for v in inputs]
    # Take the difference in double, never in model precision.
    inc = inputs[1][:, 116].double() - inputs[0][:, 116].double()
    estimated = [fp64[0], fp64[0] + inc[:, None] * mat[:, 116].double()]
    rounded = [v.to(mat.dtype) for v in estimated]

    def evaluate(pair):
        z = [path.prev.mango.write(r, h) for h in pair]
        a, b = [gpu.mix.parts(x, weights) for x in z]
        mixed = [gpu.mix.cross(a, b, weights[0], m) for m in (1, 3)]
        gap = path.old.gap(torch.stack(mixed, 1), rows)
        direct = gap[n, 1] - gap[n, 0]
        scale = b[1][n, 0, 1, 0].double() - a[1][n, 0, 1, 0].double()
        return {"scale": scale.item(), "direct": direct.item()}, z, (a, b), mixed

    y, states, parts, mixes = evaluate(actual)
    pred, reconstructed, est_parts, est_mixes = evaluate(rounded)
    norms = record["norms"][n][1]
    grid = record["rows"][n]
    check(
        y == {"scale": norms[4] - norms[3], "direct": grid[1] - grid[0]}
        and pred == {"scale": norms[10], "direct": record["forecast"][n][5][1]},
        "replay original scores",
    )
    events = []
    corrected = [z.clone() for z in rounded]
    for j, (a, b) in enumerate(zip(actual, rounded, strict=True)):
        coords = indices(a[n] != b[n])
        delta = indices(states[j][n] != reconstructed[j][n])
        check(len(delta) == record["misses"][n][10 + j], "state mismatch inventory")
        check(all(t % 2048 in coords for t in delta), "coordinate locality")
        for c in coords:
            one = [z.clone() for z in rounded]
            one[j][n, c] = a[n, c]
            corrected[j][n, c] = a[n, c]
            alone = evaluate(one)[0][kind]
            reverse = [z.clone() for z in actual]
            reverse[j][n, c] = b[n, c]
            introduced = evaluate(reverse)[0][kind]
            events.append(
                {
                    "end": j,
                    "coord": c,
                    "streams": [t // 2048 for t in delta if t % 2048 == c],
                    "native": a[n, c].item(),
                    "rounded": b[n, c].item(),
                    "full64": fp64[j][n, c].item(),
                    "increment64": estimated[j][n, c].item(),
                    "full32": fp32[j][n, c].item(),
                    "batch32": tiled[j][n, c].item(),
                    "correct_one": alone,
                    "inject_one": introduced,
                }
            )
    restored, rs, rp, rm = evaluate(corrected)
    check(
        restored == y
        and all(
            v[n].equal(w[n]) for v, w in zip([*rs, *rm], [*states, *mixes], strict=True)
        )
        and all(
            v[n].equal(w[n])
            for left, right in zip(rp, parts, strict=True)
            for v, w in zip(left, right, strict=True)
        ),
        "repair through mixer",
    )
    check(evaluate(rounded)[0] == pred, "undo repair")

    def misses(pair):
        return [
            len(indices(v[n].to(mat.dtype) != w[n]))
            for v, w in zip(pair, actual, strict=True)
        ]

    return {
        "kind": kind,
        "native": y,
        "predicted": pred,
        "repaired": restored,
        "events": events,
        "misses": {
            k: misses(z)
            for k, z in (
                ("full32", fp32),
                ("batch32", tiled),
                ("full64", fp64),
                ("increment64", estimated),
            )
        },
        "scale_streams": [
            indices(a[1][n] != b[1][n]) for a, b in zip(parts, est_parts, strict=True)
        ],
        "mixed_coords": [
            indices(a[n] != b[n]) for a, b in zip(mixes, est_mixes, strict=True)
        ],
        "gate_count": [
            len(indices(a[2][n] != b[2][n]))
            for a, b in zip(parts, est_parts, strict=True)
        ],
    }


class Audit(gpu.old.Experiment):
    def measure(self, layer, mixer, i, refs, pack, logits, raw, initial):
        frame, n, kind = CASES[self.job]
        check(
            i == frame
            and self.previous["routes"]["c116"]["scores"]["host"] == pack(initial),
            "entire original batch",
        )
        W = layer.mlp.shared_expert.down_proj.weight
        rows = self.rows[[1, 3]]
        d = rows[1].double() - rows[0].double()
        mats, _ = path.column.edits(W, d / d.norm(), [116], "axis")
        weights = gpu.mix.parameters(mixer)[0]
        r = refs[0]
        rec = self.previous["routes"]["c116"]["records"]["raw_own"]
        check(
            path.prev.scalars(r, refs[1]["mid"], 116).tolist() == rec["values"],
            "original pair",
        )
        self.details = replay(
            r, refs[1]["mid"], mats["edit"], weights, rows, n, kind, rec
        )
        return {}


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    frame, n, _ = CASES[job]
    path_out = dest / f"replay-{job}.json"
    check(not path_out.exists(), "new trace")
    worker = old.ROOT / f"pivot-525/cocoa-{job}.json"
    buf = worker.read_bytes()
    item = json.loads(buf)
    check(item["job"] == job and item["spec"] == old.spec(), "old worker")
    study = Audit(source, prior.g.iris.r.data()["AC"], dest, job)
    study.previous = item["rows"][frame]
    study.next = frame

    def prompts(tok):
        batch = base.encode(tok, job, old.pairs(), groups=4)
        check(lab_plan.digest(batch) == item["tokens"], "old input order")
        return [batch[frame]]

    def build(x, ids, i):
        return {old.NATIVE: x, old.FULL: prior.peer(x)}, {}

    counters = [[0, 0, 0] for _ in range(38)]

    def step(layer, lm, head, i, t):
        if i < 38:
            base.fold.step(base.g, layer, lm, head, i, t, counters)
        elif i == 38:
            base.verify(layer)
            base.cube.prepare(layer, t)
            prior.g.s.early(layer, t, frame, old, build)
            t["frame"] = frame
            base.verify(layer)
        else:
            study.matrices = prior.pine.trial.verify(layer, source)
            study.hashes = prior.pine.fir.oak.fit.digest(layer.mlp.experts.ex.down)
            study.late(layer, lm, head, t)

    with patch.object(base.fold, "Fold", prior.g.PrefixFold):
        observed = base.g.port.compute(packed, source, job, step, prompts=prompts)
    check(
        observed["weights"] == item["weights"]
        and observed["rows"][0]["native"] == study.previous["native"],
        "network",
    )
    result = {
        "worker": job,
        "frame": frame,
        "row": n,
        "sha256": hashlib.sha256(buf).hexdigest(),
        **study.details,
    }
    with path_out.open("x") as f:
        print(json.dumps(result, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    run(**vars(prior.g.iris.g.cli.cli().parse_args()))
