"""Offline inputs, channel scoring and mask selection for the Qwen4 pilot."""

import argparse
import json
from pathlib import Path

import numpy as np

SHAPE = (40, 256, 512)
CUTS = (50, 75, 87.5, 95)
SEED = 20261227
CAPITALS = (
    ("Japan", "Tokyo"),
    ("Italy", "Rome"),
    ("France", "Paris"),
    ("Spain", "Madrid"),
    ("Canada", "Ottawa"),
    ("Australia", "Canberra"),
    ("Brazil", "Brasilia"),
    ("Germany", "Berlin"),
    ("South Korea", "Seoul"),
    ("Portugal", "Lisbon"),
    ("Vietnam", "Hanoi"),
    ("Norway", "Oslo"),
    ("Austria", "Vienna"),
    ("Poland", "Warsaw"),
    ("Kenya", "Nairobi"),
    ("Sweden", "Stockholm"),
    ("Greece", "Athens"),
    ("Thailand", "Bangkok"),
    ("Peru", "Lima"),
    ("Finland", "Helsinki"),
)


def items():
    """Freeze the five calibration and forty evaluation examples independently."""
    import random

    for split, n, seed in (("trace", 5, SEED), ("math", 20, SEED + 1)):
        rng = random.Random(seed)
        for i in range(n):
            a, b, c = (rng.randrange(11, 100) for _ in range(3))
            m = rng.choice((17, 19, 23, 29, 31))
            yield {
                "id": f"{split}-{i + 1:02d}",
                "split": split,
                "prompt": f"What is the remainder of ({a} * {b} + {c}) divided by {m}? "
                "Put only the integer on the last line.",
                "gold": str((a * b + c) % m),
            }
    for i, (country, city) in enumerate(CAPITALS):
        yield {
            "id": f"capital-{i + 1:02d}",
            "split": "capital",
            "prompt": f"What is the capital of {country}? "
            "Put only the English city name on the last line.",
            "gold": city,
        }


class TraceMeter:
    """One prompt, unpadded generated tokens only. Call before the down projection."""

    def __init__(self, shape=SHAPE, top_k=8):
        self.shape = shape
        self.top_k = top_k
        self.totals = {}
        self.rows = [0] * shape[0]

    def add(self, layer, expert, activation, route_weight):
        """Take an [N,C] SwiGLU slice and the N matching top-k weights."""
        import torch

        if (
            activation.ndim != 2
            or activation.shape[1] != self.shape[2]
            or route_weight.numel() != activation.shape[0]
            or not 0 <= layer < self.shape[0]
            or (isinstance(expert, int) and not 0 <= expert < self.shape[1])
        ):
            raise ValueError("invalid expert activation or weight shape")
        with torch.no_grad():
            if layer not in self.totals:
                self.totals[layer] = torch.zeros(
                    self.shape[1:], dtype=torch.float32, device=activation.device
                )
            scaled = activation.float() * route_weight.float().reshape(-1, 1)
            self.totals[layer][expert] += scaled.square().sum(dim=0)
            self.rows[layer] += activation.shape[0]

    def finish(self, token_count):
        if not 1 <= token_count <= 512 or any(
            n != self.top_k * token_count for n in self.rows
        ):
            raise ValueError("missing or duplicated routes, or invalid token count")
        result = np.stack([self.totals[i].cpu().numpy() for i in range(self.shape[0])])
        return result / token_count


def masks(scores, seed=SEED):
    """Order once, globally. Randomize exact ties only, with a reproducible seed."""
    if scores.ndim != 3 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("expected finite [layers, experts, channels] scores")
    if (scores < 0).any() or (scores.max(axis=(1, 2)) == 0).any():
        raise ValueError("negative scores or entirely silent layer")
    perm = np.random.default_rng(seed).permutation(scores.size)
    order = perm[np.argsort(-scores.ravel()[perm].astype(np.float64), kind="stable")]
    for cut in CUTS:
        n = round(scores.size * (100 - cut) / 100)
        keep = np.zeros(scores.size, dtype=bool)
        keep[order[:n]] = True
        yield cut, keep.reshape(scores.shape)


def concentration(keep):
    """HHI over (layer, expert) pairs. Report per-layer counts separately."""
    counts = keep.sum(axis=-1)
    n = int(counts.sum())
    if not n:
        raise ValueError("empty mask")
    share = counts / n
    return {
        "kept": n,
        "live_expert_pairs": int(np.count_nonzero(counts)),
        "empty_layers": int(np.sum(counts.sum(axis=1) == 0)),
        "hhi": float(np.square(share).sum()),
        "top_1pct_share": float(
            np.sort(share.ravel())[-int(np.ceil(share.size / 100)) :].sum()
        ),
    }


def smoke():
    """Exercise real score dimensions with synthetic CPU data only."""
    import torch

    meter = TraceMeter()
    for layer in range(SHAPE[0]):
        for expert in range(8):
            z = torch.full((2, 512), expert + 1, dtype=torch.bfloat16, device="cpu")
            meter.add(layer, expert, z, torch.tensor([0.125, 0.125], device="cpu"))
    scores = meter.finish(2)
    assert scores.dtype == np.float32 and scores.shape == SHAPE
    assert (scores[:, 0] == 1 / 64).all() and (scores[:, 7] == 1).all()
    assert not scores[:, 8:].any()
    previous = np.ones(SHAPE, dtype=bool)
    for (cut, keep), count in zip(
        masks(scores), [2621440, 1310720, 655360, 262144], strict=True
    ):
        assert keep.sum() == count and not (keep & ~previous).any()
        assert keep[:, :8].all()
        print("synthetic CPU", cut, concentration(keep))
        previous = keep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--scores", type=Path, help="mean FP32 scores (.npy)")
    parser.add_argument("--out", type=Path, help="new mask directory")
    args = parser.parse_args()
    if args.self_test:
        smoke()
        return
    if args.scores is None and args.out is None:
        for item in items():
            print(json.dumps(item))
        return
    if not args.scores or not args.out:
        parser.error("provide both --scores and --out")
    scores = np.load(args.scores, allow_pickle=False)
    if scores.shape != SHAPE or scores.dtype != np.float32:
        parser.error(f"expected FP32 array of shape {SHAPE}")
    for cut, keep in masks(scores):
        if cut == CUTS[0]:
            args.out.mkdir(parents=True, exist_ok=False)
        np.savez_compressed(
            args.out / f"prune-{cut}.npz", keep=keep, counts=keep.sum(axis=2)
        )
        row = {"cut": cut, "kept_zero_scores": int(np.sum(keep & (scores == 0)))}
        print(json.dumps({**row, **concentration(keep)}))


if __name__ == "__main__":
    main()
