"""Post-hoc same-token control. Predictions from single edits are not two-site interventions."""

import hashlib
import json

import numpy as np

from experiments.cale import pivot_littoral as p
from experiments.cale import pivot_littoral_basis as basis
from experiments.cale import pivot_littoral_screen as screen
from experiments.cale.causal_stats import check

LINES = (34, 38, 58, 61)


def verify_tokens(tokenizer):
    encode = p.last.caraway.prompts.prev.prev.prev.p.task.encode
    for frame in p.FRAMES:
        for cue in ("first", "last"):
            seq = encode(tokenizer, "ABCDEF", ((frame, (cue, "last")),))[0]
            check(
                tokenizer.decode([198]) == "\n"
                and tuple(i for i in range(23, 64) if seq[i] == 198) == LINES,
                "line positions",
            )


def describe(values, whole):
    check(values.shape == whole.shape + (41,) and np.isfinite(values).all(), "singles")

    def predict(pair):
        return basis.errors(sum(values[..., i - 23] for i in pair), whole)

    return {
        "means": {str(i): float(values[..., i - 23].mean()) for i in (*LINES, 59, 60)},
        "early": predict((34, 38)),
        "markers": predict((59, 60)),
        "late": predict((58, 61)),
    }


def run(root=p.ROOT):
    ref = json.loads((root / "pivot-littoral-screen.json").read_bytes())
    ab = []
    for j in range(3):
        f = root / "pivot-658" / f"probe-{j}.npz"
        check(
            hashlib.sha256(f.read_bytes()).hexdigest() == ref["probes"][f.name],
            "probe digest",
        )
        data = screen.load(f, j, ref["hashes"][f"trace-{j}.json"])
        # Keep both placements of every stem. Report only post-gate head 7.
        f0 = data["anchor"][:, :, p.HEADS.index(7), 1]
        qdiff = f0[:, :, ::2] - f0[:, :, 1::2]
        total = qdiff[:, :, 3] - qdiff[:, :, 2] - qdiff[:, :, 1] + qdiff[:, :, 0]
        value = data["single"][:, :, p.HEADS.index(7), 1, p.MODES.index("value"), 0]
        ab.append((value, total))
    values, whole = [np.stack(a, axis=2) for a in zip(*ab, strict=True)]
    panels = []
    for c in range(3):
        index = [i for i in range(p.CELLS) if p.indices(i)[1] == c]
        all_items = describe(values[index], whole[index])
        by_frame = []
        for w in (0, 1):
            ix = [i for i in index if p.indices(i)[2] == w]
            by_frame.append(describe(values[ix], whole[ix]))
        check(
            abs(
                all_items["late"]["observed"]
                - ref["screens"][1]["panels"][c]["whole"]["observed"]
            )
            < 1e-8
            and (ref["screens"][1]["head"], ref["screens"][1]["stage"])
            == ("7", "post"),
            "head",
        )
        panels.append({"all": all_items, "frames": by_frame})
    return screen.core.old.stable(panels)


if __name__ == "__main__":
    print(json.dumps(run(), allow_nan=False, sort_keys=True, indent=2))
