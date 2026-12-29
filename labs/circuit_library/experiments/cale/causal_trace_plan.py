"""Build a paired index probe and verify token alignment before any scoring."""

import argparse
import json
import random
from pathlib import Path

from experiments.cale import lab_plan, preflight
from experiments.cale.causal_stats import check

GROUPS = ("code", "position", "ignored")
SEED = 280034


def prompts():
    rng = random.Random(SEED)
    rows = []
    for block in range(96):
        confirm = block >= 48
        values = rng.sample(range(10, 100), 4)
        name = "items" if confirm else "v"
        options = list(map(str, values))
        rng.shuffle(options)
        # Balance both answer letters separately within each panel.
        a = block % 4
        b = (a + 1 + (block // 4) % 3) % 4
        for label, val in ((a, values[-1]), (b, values[-2])):
            pos = options.index(str(val))
            options[pos], options[label] = options[label], options[pos]
        for group in GROUPS:
            for i in (1, 2):
                if group == "position":
                    q = (
                        f"Counting from the right starting at 1, select number {i} in {values}."
                        if confirm
                        else f"오른쪽 끝을 1번째로 세면 {values} 중 오른쪽에서 {i}번째 수는?"
                    )
                else:
                    k = 3 if group == "ignored" else i
                    unused = i if group == "ignored" else 3
                    prefix = f"{name} = {values}\nunused = {unused}\n"
                    q = prefix + (
                        f"result = {name}[-{k}]\nprint(result)"
                        if confirm
                        else f"print({name}[-{k}])"
                    )
                target = values[-3 if group == "ignored" else -i]
                rows.append(
                    {
                        "id": f"pair-{block:02}-{group}-{i}",
                        "phase": "confirm" if confirm else "search",
                        "block": block,
                        "group": group,
                        "question": q,
                        "options": options,
                        "gold": options.index(str(target)),
                    }
                )
    return rows


def alignment(rows, encode):
    check(len(rows) % 2 == 0, "missing partner")
    result = []
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        check(
            (a["block"], a["group"], a["options"])
            == (b["block"], b["group"], b["options"]),
            "different item",
        )
        check((a["gold"] == b["gold"]) == (a["group"] == "ignored"), "wrong contrast")
        x, y = [
            encode({k: r[k] for k in ("id", "question", "options")}) for r in (a, b)
        ]
        check(len(x) == len(y), "different token counts")
        diff = [j for j, (l, r) in enumerate(zip(x, y, strict=True)) if l != r]
        check(len(diff) == 1, "expected a single changed token")
        result.append([a["id"], b["id"], len(x), diff[0], x[diff[0]], y[diff[0]]])
    return result


if __name__ == "__main__":
    from experiments.cale import lab_stream

    parser = argparse.ArgumentParser()
    parser.add_argument("packed", type=Path)
    tok = preflight.check_tokenizer(parser.parse_args().packed)
    rows = prompts()
    pairs = alignment(rows, lambda r: lab_stream.encode(tok, r))
    print(
        json.dumps(
            {
                "rows": lab_plan.digest(rows),
                "alignment": lab_plan.digest(pairs),
                "pairs": len(pairs),
                "changed_token_ids": sorted({tuple(p[-2:]) for p in pairs}),
                "min_length": min(p[2] for p in pairs),
                "max_length": max(p[2] for p in pairs),
            }
        )
    )
