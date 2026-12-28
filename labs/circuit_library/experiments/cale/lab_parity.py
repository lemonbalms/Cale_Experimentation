"""Compare the readers with the original batch layout. Run beside the bundle."""

import json
import sys
import time
from pathlib import Path

import torch


def matched_batches(rows, tok, runtime):
    def size(r):
        return len(
            tok.apply_chat_template(
                [{"role": "user", "content": runtime.router.text(r)}],
                tokenize=True,
                add_generation_prompt=True,
                reasoning_effort="off",
                return_dict=False,
            )
        )

    for j in range(3):
        part = sorted(rows[j::3], key=size)
        for i in range(0, len(part), 24):
            yield part[i : i + 24]


@torch.inference_mode()
def main():
    import lab_runtime as runtime

    root = Path.cwd()
    outputs = root.parent
    aligned = "--aligned" in sys.argv
    m, t, c = runtime.load(root, split=not aligned)
    five = runtime.read(outputs / "sample.json")
    rows = runtime.read(outputs / "ordered-inputs.json")
    samples = runtime.batch(m, t, c, five)
    print("sample", [(r["id"], r["answer"]) for r in samples], flush=True)
    assert len(rows) == 1100 and all(
        set(r) == {"id", "question", "options"} for r in rows
    )
    batches = list(matched_batches(rows, t, runtime))

    def score(always):
        start = time.monotonic()
        result = {}
        for b in batches:
            batch = runtime.batch(m, t, c, b, always=always)
            result.update(
                {r["id"]: r["answer"] for r in batch if r["id"].startswith("test-")}
            )
        print(
            "PASS matched",
            always,
            len(result),
            round(time.monotonic() - start, 2),
            flush=True,
        )
        return result

    data = {"sample": samples}
    if not aligned:
        data["all"] = score(True)
    data["routed"] = score(False)
    name = "aligned-parity.json" if aligned else "parity.json"
    with (outputs / name).open("x") as f:
        json.dump(data, f)


if __name__ == "__main__":
    main()
