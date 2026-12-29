"""Run the frozen Google IFEval set. Generated text stays on the evaluation host."""

import argparse
import hashlib
import os
import random
import time
from pathlib import Path

from experiments.cale import full, lab_plan, preflight

REV = "e6890f85757dd84e27ca6df2dd30651dafad28e0"
DATA = "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49"
LIMIT = 1024
LIBRARY = {
    "evaluation_lib.py": "35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c",
    "instructions.py": "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    "instructions_util.py": "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b",
    "instructions_registry.py": "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
    "data/input_data.jsonl": DATA,
}


def verify_source(path):
    for filename, digest in LIBRARY.items():
        if hashlib.sha256((path / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected IFEval file {filename}")


def prepare_source(folder):
    import urllib.request

    from experiments.cale.full import atomic

    target = folder / "vendor/instruction_following_eval"
    for filename, digest in LIBRARY.items():
        path = target / filename
        if not path.exists():
            url = f"https://raw.githubusercontent.com/google-research/google-research/{REV}/instruction_following_eval/{filename}"
            with urllib.request.urlopen(url, timeout=60) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("unexpected IFEval download")
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic(path, data.decode("utf-8"))
    verify_source(target)


def examples(folder):
    source = (folder / "vendor/instruction_following_eval").resolve()
    verify_source(source)
    from instruction_following_eval import evaluation_lib as lib

    if Path(lib.__file__).resolve().parent != source:
        raise ValueError("incorrect scoring library")
    p = source / "data/input_data.jsonl"
    rows = lib.read_prompt_list(str(p))
    if len({r.key for r in rows}) != 541 or len({r.prompt for r in rows}) != 541:
        raise ValueError("duplicate prompts")
    return rows


def check_outputs(rows, replies):
    if len(replies) != len(rows) or {r["key"] for r in replies} != {
        r.key for r in rows
    }:
        raise ValueError("unpaired IFEval")
    byid = {r["key"]: r for r in replies}
    result = {}
    for row in rows:
        v = byid[row.key]
        if v["prompt"] != row.prompt or not isinstance(v["response"], str):
            raise ValueError("wrong prompt")
        result[row.prompt] = v["response"]
    return result


def evaluate(rows, replies):
    from instruction_following_eval import evaluation_lib as lib
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
    random.seed(9041)
    data = check_outputs(rows, replies)
    out = {
        "keys": [r.key for r in rows],
        "constraints": [r.instruction_id_list for r in rows],
        "source": REV,
        "sha": DATA,
        "limit": LIMIT,
        "truncated": sum(x["capped"] for x in replies),
        "empty": sum(not v.strip() for v in data.values()),
        "unique": len(set(data.values())),
        "answer_hash": lab_plan.digest([data[r.prompt] for r in rows]),
    }
    for name, fn in [
        ("strict", lib.test_instruction_following_strict),
        ("loose", lib.test_instruction_following_loose),
    ]:
        values = [fn(row, data) for row in rows]
        hits = [
            "".join("1" if x else "0" for x in v.follow_instruction_list)
            for v in values
        ]
        out[name] = {
            "prompts": sum("0" not in h for h in hits),
            "instructions": sum(h.count("1") for h in hits),
            "hits": hits,
        }
    return out


def finish(root, name, rows):
    folder = root / "ifeval"
    records = []
    for p in sorted((folder / name).glob("batch-*.json")):
        records.extend(preflight.read(p)["answers"])
    score = evaluate(rows, records)
    score["name"] = name
    full.dump(folder / (name + ".json"), score)
    print(
        "PASS",
        name,
        len(rows),
        score["truncated"],
        [
            (k, score[k]["prompts"], score[k]["instructions"])
            for k in ("strict", "loose")
        ],
        flush=True,
    )


def parts(rows, size=40):
    items = sorted(rows, key=lambda r: len(r.prompt))
    for i in range(0, len(items), size):
        yield items[i : i + size]


DENSE = ("q3", "q3-target", "q3-random")
COMPACT = ("q4-mixed", "q4-ivy")


def coverage(rows):
    """One distinct prompt per instruction type, rarest first. Never inspect responses."""
    rng = random.Random(4013)
    pool = {}
    for row in rows:
        for kind in set(row.instruction_id_list):
            pool.setdefault(kind, []).append(row)
    selected = set()
    for kind in sorted(pool, key=lambda k: (len(pool[k]), k)):
        choices = [r.key for r in pool[kind] if r.key not in selected]
        if not choices:
            raise ValueError("insufficient prompts")
        selected.add(rng.choice(choices))
    return [r for r in rows if r.key in selected]


def panel(folder, name):
    rows = examples(folder)
    return coverage(rows) if name in COMPACT else rows


def run(root, assets, name):
    import torch

    from experiments.cale import study_router

    folder = root / "ifeval"
    out = folder / name
    out.mkdir(exist_ok=True)
    rows = panel(folder, name)
    if name in COMPACT:
        from experiments.cale import mini_runtime

        m, t, _ = mini_runtime.load(assets / "mini" / name[3:], limit=12.7)
        t.padding_side = "left"
        render = mini_runtime.prompt
    else:
        torch.cuda.set_per_process_memory_fraction(
            11.8 * 2**30 / torch.cuda.mem_get_info()[1]
        )
        m, t = study_router.dense(assets)
        render = study_router.q3_prompt
        if name != "q3":
            from experiments.cale import causal_dense

            causal_dense.intervene(m, root, name)
    eos = m.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    start = time.monotonic()

    @torch.inference_mode()
    def decode(group):
        texts = [render(t, r.prompt) for r in group]
        x = t(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(
            "cuda"
        )
        ids = m.generate(
            **x,
            do_sample=False,
            use_cache=True,
            max_new_tokens=LIMIT,
            pad_token_id=t.pad_token_id,
            num_beams=1,
        )[:, x.input_ids.shape[1] :].cpu()
        texts = t.batch_decode(ids, skip_special_tokens=True)
        return [
            {
                "key": r.key,
                "prompt": r.prompt,
                "response": v,
                "capped": not any(k in seq for k in eos),
            }
            for r, v, seq in zip(group, texts, ids.tolist(), strict=True)
        ]

    groups = list(parts(rows, 40))
    if name in COMPACT:
        ordered = groups[0]
        groups = [ordered[:14], ordered[14:]]
        print(
            "sample",
            len(rows),
            [max(len(o.prompt) for o in g) for g in groups],
            flush=True,
        )
    for i, group in enumerate(groups):
        path = out / f"batch-{i:03}.json"
        sig = lab_plan.digest([DATA, name, [r.key for r in group], LIMIT])
        if not path.exists():
            answers = decode(group)
            full.dump(path, {"signature": sig, "answers": answers})
        if preflight.read(path)["signature"] != sig:
            raise ValueError("unexpected generation")
        print(
            name,
            "batch",
            i,
            len(group),
            round(time.monotonic() - start, 2),
            round(torch.cuda.max_memory_allocated() / 2**30, 3),
            flush=True,
        )
    finish(root, name, rows)


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("assets", type=Path)
    p.add_argument("name", choices=DENSE + COMPACT + ("prepare",))
    p.add_argument("--score", action="store_true")
    a = p.parse_args()
    if a.name == "prepare":
        prepare_source(a.root / "ifeval")
    elif a.score:
        finish(a.root, a.name, panel(a.root / "ifeval", a.name))
    else:
        run(a.root, a.assets, a.name)
