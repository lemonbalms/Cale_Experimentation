"""Install a saved eight-channel expert into a complementary projection."""

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from experiments.cale import pivot_olive as p
from experiments.cale import pivot_teak_replay as replay
from experiments.cale import pivot_teak_unit as unit
from experiments.cale.causal_stats import check


def artifact(folder, job, kind, expert, ids):
    check(kind in ("AC", "BD") and ids == sorted(ids), "artifact identity")
    path = folder / f"{kind.lower()}-{job}.safetensors"
    source = replay.extract(expert, ids)
    if kind == "BD":
        check(not path.exists(), "fresh BD")
        save_file(source, path)
    sha = replay.digest(path)
    check(kind == "BD" or sha == p.MODULE, "prior AC digest")
    weights = load_file(path)
    check(
        set(weights) == set(source)
        and all(
            t.dtype == torch.bfloat16 and t.equal(source[k]) for k, t in weights.items()
        ),
        "artifact and source",
    )
    return sha, {k: t.to(expert.down_proj.weight.device) for k, t in weights.items()}


class Split(torch.nn.Module):
    """Only the saved unit has access to the eight held-out rows."""

    def __init__(self, expert, ids, weights):
        super().__init__()
        self.ids, self.weights = ids, weights
        self.gate = expert.gate_proj.weight.detach().clone()
        self.up = expert.up_proj.weight.detach().clone()
        self.down = expert.down_proj.weight.detach().clone()
        self.gate[ids] = 0
        self.up[ids] = 0
        self.down[:, ids] = 0
        self.mode = None

    def forward(self, x):
        check(self.mode in p.MOUNTS, "mount type")
        features = x.reshape(-1, 2048)
        rest = F.silu(F.linear(features, self.gate)) * F.linear(features, self.up)
        if self.mode == "cut":
            return F.linear(rest, self.down).reshape_as(x)
        branch = unit.forward(self.weights, features, self.ids)
        if self.mode == "sum":
            result = F.linear(rest, self.down) + branch["output"]
        else:
            rest[:, self.ids] = branch["mid"]
            down = self.down.clone()
            down[:, self.ids] = self.weights["down"].T
            result = F.linear(rest, down)
        return result.reshape_as(x)


def compare(clean, out, original, scores):
    check(
        original.shape == scores.shape
        and clean.shape == out.shape
        and len(clean) == len(scores)
        and torch.isfinite(scores).all()
        and torch.isfinite(out).all(),
        "finite replug",
    )
    diff = (original.float() - scores.float()).abs().amax(1)
    return {
        "width": scores.shape[1],
        "states": (clean == out).flatten(1).all(1).tolist(),
        "last": (clean[:, -1] == out[:, -1]).flatten(1).all(1).tolist(),
        "scores": (scores == original).all(1).tolist(),
        "changed": (scores.argmax(1) != original.argmax(1)).tolist(),
        "error": diff.tolist(),
    }


def measure(mlp, split, run, clean, initial, logits, pack):
    reference = mlp.shared_expert
    records = {}
    mlp.shared_expert = split
    try:
        for mode in p.MOUNTS:
            split.mode = mode
            out = run()
            scores = logits(out[:, -1])
            records[mode] = compare(clean, out, initial, scores)
            records[mode]["packed"] = pack(scores)
    finally:
        mlp.shared_expert = reference
        split.mode = None
    return records
