"""Set up the self-contained deployment and a question-only challenge."""

import argparse
import os
import shutil
from pathlib import Path

from experiments.cale import (
    cross_masks,
    full,
    pack_model,
    preflight,
)
from experiments.cale import lab_adapt as adapt
from experiments.cale import lab_plan as plan

# Do not ship evaluation answers in the standalone directory.
PROBES = [
    ("math", "Find the value of 71 + 48 - 36.", "83"),
    (
        "math",
        "Compute the remainder when 138 times 14 plus 25 is divided by 19.",
        str((138 * 14 + 25) % 19),
    ),
    ("capital", "What is the capital city of Ukraine?", "Kyiv"),
    ("capital", "Lusaka is the capital of which country?", "Zambia"),
    ("sort", "Sort in ascending order: 83, 57, 72, 21. Use commas.", "21, 57, 72, 83"),
    (
        "sort",
        "Order the numbers from smallest to largest: 44, 73, 29, 12, 60. Use commas.",
        "12, 29, 44, 60, 73",
    ),
    (
        "logic",
        "June is taller than Max. Max is taller than Emma. Eve is taller than June. Who is the tallest?",
        "Eve",
    ),
    (
        "logic",
        "Kim is shorter than Fay. Jo is shorter than Kim. Kay is taller than Fay. Who is second shortest?",
        "Kim",
    ),
    (
        "code",
        "In Python, x = [12, 37, 74, 60, 58]. What does print(x[-2]) output?",
        "60",
    ),
    ("code", "Given Python list x = [44, 38, 21, 66, 75], what is x[::-1][3]?", "38"),
]


def challenge(rows):
    fixed = [
        {k: r[k] for k in ("id", "question", "options")}
        for r in rows
        if r["panel"] == "test"
    ]
    free = [
        {"question": q, "id": f"probe-{i:02}"} for i, (_, q, _) in enumerate(PROBES)
    ]
    if len({r["question"] for r in fixed + free}) != 1010:
        raise ValueError("duplicate probe")
    return fixed + free


def copy(src, target):
    if target.exists():
        if pack_model.digest(src) != pack_model.digest(target):
            raise ValueError("target file differs " + target.name)
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    tmp = target.with_suffix(target.suffix + ".partial")
    shutil.copyfile(src, tmp)
    if pack_model.digest(src) != pack_model.digest(tmp):
        raise ValueError("bad copy")
    tmp.replace(target)


def prepare(root, packed):
    from safetensors.torch import load_file, save_file

    rows = plan.check(root)
    dest = root / "standalone"
    dest.mkdir(mode=0o700, exist_ok=True)
    info = preflight.read(packed / "packed.json")
    if info["revision"] != preflight.REVISION or info["mask"] != "55-blend":
        raise ValueError("wrong model")
    inputs = challenge(rows)
    full.dump(root / "challenge.json", inputs)
    full.dump(root / "sample.json", [inputs[i * 200] for i in range(5)])
    for name in ("lookup.i8", "lookup.f32", "lookup.json"):
        copy(root / "table" / name, dest / name)
    for name in (
        "LICENSE",
        "config.json",
        "generation_config.json",
        *(n for n in info["files"] if n.startswith("tokenizer-compat/")),
    ):
        copy(packed / name, dest / name)
    target = dest / "shared.safetensors"
    if not target.exists():
        state = {}
        for name in info["common"]:
            for k, v in load_file(packed / name).items():
                if not k.startswith(("model.visual.", "mtp.")):
                    if k in state:
                        raise ValueError("duplicate tensor")
                    state[k] = v
        temp = target.with_suffix(".partial")
        save_file(state, temp)
        temp.replace(target)
    print("prepared", dest, flush=True)


def finish(root):
    rows = plan.check(root)
    dest = root / "standalone"
    cfg, masks = adapt.verify(root)
    policy = preflight.read(root / "policy.json")
    if policy["plan"] != plan.digest(cfg):
        raise ValueError("broken routing provenance")
    for name in ("lab_quant.py", "lab_router.py", "lab_runtime.py"):
        copy(Path(__file__).with_name(name), dest / name)
    files = sorted(dest.glob("experts-*.safetensors"))
    if [x.name for x in files] != [f"experts-{i:02}.safetensors" for i in range(40)]:
        raise ValueError("incomplete across layers")
    (dest / "routes.bits").write_bytes(
        b"".join(cross_masks.packed(masks[g]) for g in ["packed", *plan.DOMAINS])
    )
    full.dump(
        dest / "runtime.json",
        {
            "policy": policy["fallback"],
            "examples": {
                g: [
                    r["question"]
                    for r in rows
                    if r["panel"] == "practice" and r["group"] == g
                ]
                for g in plan.DOMAINS
            },
        },
    )
    artifacts = {}
    for path in sorted(dest.rglob("*")):
        if path.is_symlink():
            raise ValueError("external dependency")
        if (
            not path.is_file()
            or path.name == "manifest.json"
            or "__pycache__" in path.parts
        ):
            continue
        if path.stat().st_nlink > 1 or path.suffix == ".partial":
            raise ValueError("not self-contained")
        artifacts[str(path.relative_to(dest))] = pack_model.digest(path)
    info = {
        "format": "mixed-circuits-v1",
        "revision": preflight.REVISION,
        "files": artifacts,
        "bytes": sum((dest / f).stat().st_size for f in artifacts),
        "expert_bytes": sum(p.stat().st_size for p in files),
        "lookup_bytes": sum(
            (dest / f).stat().st_size for f in ["lookup.i8", "lookup.f32"]
        ),
    }
    full.dump(dest / "manifest.json", info)
    print("standalone bytes", info["bytes"], "files", len(artifacts))


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--packed", type=Path)
    a = p.parse_args()
    if a.packed:
        prepare(a.root, a.packed)
    else:
        finish(a.root)
