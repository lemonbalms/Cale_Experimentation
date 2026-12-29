"""CPU feasibility check. Vary token boundaries with identical decoded prompts and lengths."""

import itertools
import json
import sys
from collections import Counter
from pathlib import Path

from experiments.cale import lab_plan, legend_plan, preflight
from experiments.cale import span_plan as p
from experiments.cale.causal_stats import check

LABELS = (-40, -33, -26, -19)
SEED = 280350


def one(tok, text):
    ids = tok.encode(text, add_special_tokens=False)
    check(len(ids) == 1 and tok.decode(ids) == text, "not a single token")
    return ids[0]


def forms(tok):
    out = {}
    for label in "ABCD":
        plain = [one(tok, " ["), one(tok, label)]
        fused = [one(tok, " "), one(tok, "[" + label)]
        check(tok.decode(plain) == tok.decode(fused) == " [" + label, "text mismatch")
        out[label] = [plain, fused]
    return out


def change(ids, letters, options, mask):
    check(
        len(ids) == 95 and 0 <= mask < 16 and sorted(letters) == list("ABCD"),
        "bad layout",
    )
    out = ids.copy()
    affected = []
    for j, k in enumerate(LABELS):
        separate, fused = options[letters[j]]
        check(ids[k - 1 : k + 1] == separate, "not the canonical tokens")
        if mask & (1 << j):
            out[k - 1 : k + 1] = fused
            affected.extend((k - 1, k))
    check(
        [i - 95 for i, (a, b) in enumerate(zip(ids, out, strict=True)) if a != b]
        == affected,
        "unexpected change",
    )
    return out


def run(tok):
    table = forms(tok)
    original = p.generate(SEED)
    frames = []
    counts = Counter()
    for block in range(48):
        for cue in (0, 1):
            row = original[block * 32 + 4 * cue]
            for perm in itertools.permutations("ABCD"):
                letters = "".join(perm)
                text = legend_plan.render(row | {"letters": letters}, "tag")
                check(text.count("\n[") == 1, "first boundary")
                text = text.replace("\n[", "\n [")
                tokens = tok.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=True,
                    add_generation_prompt=True,
                    reasoning_effort="off",
                    return_dict=False,
                )
                decoded = tok.decode(tokens)
                check(
                    text in decoded and tokens[-4:] == legend_plan.TAIL, "chat wrapper"
                )
                layouts = []
                for mask in range(16):
                    adjusted = change(tokens, letters, table, mask)
                    check(tok.decode(adjusted) == decoded, "altered visible prompt")
                    layouts.append(adjusted)
                    counts[mask] += 1
                check(len({tuple(x) for x in layouts}) == 16, "duplicate encoding")
                frames.append(lab_plan.digest(layouts))
    check(len(frames) == 2304 and set(counts.values()) == {2304}, "coverage")
    return {
        "revision": preflight.REVISION,
        "seed": SEED,
        "lists": 48,
        "cue_count": 2,
        "label_orders": 24,
        "frames": len(frames),
        "masks": 16,
        "unique_per_frame": 16,
        "equal_text_and_length": sum(counts.values()),
        "tokens_per_frame": 95,
        "positions": list(LABELS),
        "canonical_and_fused_ids": table,
        "token_digest": lab_plan.digest(frames),
        "scope": "Calibration on 210a, first layout only, single leading space before the first option. No decoder inference. Token boundary changes two IDs per location and can also affect contextual lookup tables.",
    }


if __name__ == "__main__":
    tok = preflight.check_tokenizer(Path(sys.argv[1]))
    print(json.dumps(run(tok), sort_keys=True, allow_nan=False))
