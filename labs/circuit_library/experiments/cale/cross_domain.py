"""Fresh, disjoint two-way transfer tests on the private BF16 model."""

import argparse
import itertools
import random
import time
from pathlib import Path

import numpy as np

from experiments.cale import (
    allocation,
    full,
    geometry,
    heldout,
    paired,
    pilot,
    preflight,
    protocol,
)
from experiments.cale import cross_masks as masks
from experiments.cale.routed import native

CALIBRATION = (
    ("Qatar", "Doha"),
    ("Estonia", "Tallinn"),
    ("Jamaica", "Kingston"),
    ("Georgia", "Tbilisi"),
    ("Bahrain", "Manama"),
    ("Latvia", "Riga"),
    ("Zambia", "Lusaka"),
    ("Oman", "Muscat"),
    ("Venezuela", "Caracas"),
    ("Laos", "Vientiane"),
)
CAPITALS = (
    ("Armenia", "Yerevan"),
    ("Azerbaijan", "Baku"),
    ("Paraguay", "Asuncion"),
    ("Angola", "Luanda"),
    ("Cambodia", "Phnom Penh"),
    ("Madagascar", "Antananarivo"),
    ("Tanzania", "Dodoma"),
    ("Malta", "Valletta"),
    ("Lebanon", "Beirut"),
    ("Algeria", "Algiers"),
    ("Honduras", "Tegucigalpa"),
    ("Panama", "Panama City"),
    ("Belarus", "Minsk"),
    ("Cyprus", "Nicosia"),
    ("Slovenia", "Ljubljana"),
    ("Nicaragua", "Managua"),
    ("Mali", "Bamako"),
    ("Somalia", "Mogadishu"),
    ("Cameroon", "Yaounde"),
    ("Fiji", "Suva"),
)


def questions():
    used = {
        r["prompt"].split("?")[0]
        for r in itertools.chain(protocol.items(), heldout.tasks(), allocation.tasks())
    }
    rng = random.Random(20261230)
    rows = []
    for split in masks.DOMAINS:
        slots = list(range(4)) * 5
        rng.shuffle(slots)
        for i in range(30):
            if split == "math":
                a, b, c = (rng.randrange(11, 100) for _ in range(3))
                m = rng.choice((17, 19, 23, 29, 31))
                q = f"What is the remainder of ({a} * {b} + {c}) divided by {m}"
                gold = str((a * b + c) % m)
                pool = [str(j) for j in range(m)]
                suffix = "Put only the integer on the last line."
            else:
                country, gold = (CALIBRATION + CAPITALS)[i]
                q = f"What is the capital of {country}"
                pool = [city for _, city in CAPITALS]
                suffix = "Put only the English city name on the last line."
            if q in used:
                raise ValueError("reused question")
            used.add(q)
            series = "a" if i < 5 else "b" if i < 10 else "test"
            j = i % 5 + 1 if i < 10 else i - 9
            row = {
                "id": f"{series}-{split}-{j:02}",
                "series": series,
                "split": split,
                "gold": gold,
                "prompt": f"{q}? {suffix}",
            }
            if series == "test":
                pool.remove(gold)
                options = rng.sample(pool, 3)
                options.insert(slots[i - 10], gold)
                row["options"] = options
            rows.append(row)
    return rows


def plan():
    sources = (
        "allocation",
        "cross_domain",
        "cross_masks",
        "geometry",
        "heldout",
        "paired",
        "paired_audit",
        "report",
    )
    rows = questions()
    return {
        "source": full.fingerprint(),
        "files": {
            s: geometry.digest(Path(__file__).with_name(s + ".py")) for s in sources
        },
        "revision": preflight.REVISION,
        "tasks": [r for r in rows if r["series"] == "test"],
        "observations": [r for r in rows if r["series"] != "test"],
        "jobs": list(map(list, masks.jobs())),
        "totals": masks.TOTALS,
        "primary_cut": masks.PRIMARY,
        "secondary_cut": masks.SECONDARY,
        "primary": "A: content(main mask) - content(other mask) for each subject",
        "replicate": "B: same test questions, disjoint observation sets",
        "equal": "A: pairwise minimum generated-token prefixes",
        "controls": "same expert budgets, same within-expert random ordering for both domains",
        "blend": "intersection of both masks, plus half of each exclusive set by source rank",
        "rotations": [0, 1],
    }


def check(root):
    out = root / "results" / masks.STUDY
    frozen = preflight.read(out / "plan.json")
    if frozen != plan():
        raise ValueError("frozen plan differs")
    return frozen


def observe(model, experts, x, generated):
    import torch

    replay = torch.cat((x, generated[None].to(x.device)), dim=1)
    meter = protocol.TraceMeter()
    with native(experts, meter=meter, prefix=x.size(1)):
        model(
            input_ids=replay,
            attention_mask=torch.ones_like(replay),
            use_cache=False,
            logits_to_keep=1,
        )
    return meter.finish(generated.numel())


def observation_pairs(rows):
    for series in ("a", "b"):
        parts = [
            [r for r in rows if r["series"] == series and r["split"] == g]
            for g in masks.DOMAINS
        ]
        if any(len(p) != 5 for p in parts):
            raise ValueError("five observations per series and domain required")
        yield from zip(*parts, strict=True)


def collect(model, tok, experts, out, rows):
    folder = out / "scores"
    folder.mkdir(exist_ok=True)
    records = {}
    for pair in observation_pairs(rows):
        values = []
        for row in pair:
            with native(experts):
                x, g, ended = pilot.generate(model, tok, row["prompt"])
            if not 0 < g.numel() <= 512:
                raise ValueError("bad trace length")
            values.append((x, g, ended))
        n = min(v[1].numel() for v in values)
        for row, (x, g, ended) in zip(pair, values, strict=True):
            rid = row["id"]
            score = observe(model, experts, x, g)
            np.save(folder / f"{rid}.npy", score)
            record = {"tokens": g.numel(), "eos": ended}
            if row["series"] == "a":
                short = score if n == g.numel() else observe(model, experts, x, g[:n])
                np.save(folder / f"equal-{rid}.npy", short)
                record["prefix"] = n
            records[rid] = record
            print("observer", rid, record, flush=True)
        full.dump(out / "trace-progress.json", records)
    full.dump(out / "traces.json", records)


def average(out, rows, verify=False):
    folder = out / "scores"
    traces = preflight.read(out / "traces.json")
    if set(traces) != {r["id"] for r in rows}:
        raise ValueError("trace set mismatch")
    for pair in observation_pairs(rows):
        vals = [traces[r["id"]] for r in pair]
        if any(
            not 1 <= v["tokens"] <= 512 or (not v["eos"] and v["tokens"] != 512)
            for v in vals
        ):
            raise ValueError("invalid lengths")
        if pair[0]["series"] == "a" and any(
            v.get("prefix") != min(w["tokens"] for w in vals) for v in vals
        ):
            raise ValueError("prefix budget mismatch")
    files = {}
    for series in masks.SOURCES:
        source = "a" if series == "equal" else series
        for domain in masks.DOMAINS:
            acc = np.zeros(protocol.SHAPE, np.float32)
            for r in rows:
                if r["split"] != domain or r["series"] != source:
                    continue
                stem = ("equal-" if series == "equal" else "") + r["id"]
                path = folder / (stem + ".npy")
                files[stem] = geometry.digest(path)
                x = np.load(path, allow_pickle=False)
                if (
                    x.shape != acc.shape
                    or x.dtype != np.float32
                    or not np.isfinite(x).all()
                    or x.min() < 0
                ):
                    raise ValueError("invalid scores")
                acc += x
            acc /= 5
            name = f"{series}-{domain}"
            target = folder / (name + ".npy")
            if not verify:
                np.save(target, acc)
            if not np.array_equal(acc, np.load(target, allow_pickle=False)):
                raise ValueError("observation average mismatch")
            files[name] = geometry.digest(target)
    return files


def prepare_library(model, tok, experts, out, rows):
    marker = out / "library.json"
    if marker.exists():
        library = preflight.read(marker)
        if library["scores"] != average(out, rows, verify=True) or library[
            "masks"
        ] != masks.measure(out, verify=True):
            raise ValueError("library changed")
    else:
        collect(model, tok, experts, out, rows)
        files = average(out, rows)
        library = {
            "scores": files,
            "masks": masks.measure(out),
            "traces": geometry.digest(out / "traces.json"),
        }
        full.dump(marker, library)
    if library["traces"] != geometry.digest(out / "traces.json"):
        raise ValueError("trace manifest changed")
    return library


def run_case(model, tok, experts, prepared, out, name, generate, keep):
    free, fixed = prepared
    folder = out / name
    folder.mkdir(exist_ok=True)
    with native(experts, keep=keep):
        dest = folder / "choice.json"
        if not dest.exists():
            scores = [r for batch in fixed for r in paired.choice_batch(model, *batch)]
            full.dump(dest, scores)
        nc = len(preflight.read(dest))
        nf = 0
        if generate:
            for k, batch in enumerate(free):
                dest = folder / f"free-{k}.json"
                if not dest.exists():
                    full.dump(dest, full.generate_batch(model, tok, batch))
                vals = preflight.read(dest)
                if [r["id"] for r in vals] != [rid for rid, _ in batch]:
                    raise ValueError("invalid free batch")
                if name == "baseline" and not any(r["status"] == "ok" for r in vals):
                    raise RuntimeError("baseline failed")
                nf += len(vals)
    if nc != 80 or nf != 40 * generate:
        raise ValueError("incomplete condition")
    return nc, nf


def run(model, tok, out, manifest, prepared):
    import torch

    experts = [layer.mlp.experts for layer in model.model.language_model.layers]
    if model.training or len(experts) != protocol.SHAPE[0]:
        raise ValueError("incomplete model")
    totals = dict.fromkeys(masks.TOTALS, 0)
    with torch.inference_mode():
        allocation.parity(model, experts, tok, prepared[1][0])
        for i, (name, generate) in enumerate(manifest["jobs"], 1):
            if name == "baseline":
                keep = None
            else:
                if i == 2:
                    library = prepare_library(
                        model, tok, experts, out, manifest["observations"]
                    )
                    print("PASS saved library", len(library["masks"]), flush=True)
                keep = masks.read_mask(out, name, library["masks"][name])
            print("condition", i, name, flush=True)
            start = time.monotonic()
            nc, nf = run_case(model, tok, experts, prepared, out, name, generate, keep)
            totals["finished"] = i
            totals["choice"] += nc
            totals["free"] += nf
            full.dump(out / "progress.json", totals)
            print(
                "done",
                name,
                totals,
                round(time.monotonic() - start, 2),
                "s",
                flush=True,
            )
    if totals != masks.TOTALS:
        raise ValueError("wrong result totals")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    out = root / "results" / masks.STUDY
    start = time.monotonic()
    if not (root / "logs/full.ok").is_file() or (out / "complete.json").exists():
        raise RuntimeError("unverified checkpoint or run complete")
    tok = preflight.check_tokenizer(
        root / "models" / "Qwen4-35B-A3B" / preflight.REVISION
    )
    if args.freeze:
        manifest = plan()
        paired.prepare(tok, manifest)
        out.mkdir(exist_ok=True)
        if (out / "plan.json").exists() and manifest != preflight.read(
            out / "plan.json"
        ):
            raise RuntimeError("plan already frozen")
        full.dump(out / "plan.json", manifest)
        check(root)
        print("PASS frozen plan", geometry.digest(out / "plan.json"))
        return
    manifest = check(root)
    prepared = paired.prepare(tok, manifest)
    import torch
    import transformers

    model = paired.load_model(root)
    print("loaded", round(time.monotonic() - start, 1), "seconds", flush=True)
    run(model, tok, out, manifest, prepared)
    full.dump(
        out / "complete.json",
        {
            **masks.TOTALS,
            "elapsed_s": time.monotonic() - start,
            "peak_reserved_gib": [
                torch.cuda.max_memory_reserved(i) / 2**30 for i in range(4)
            ],
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "plan": geometry.digest(out / "plan.json"),
            "library": geometry.digest(out / "library.json"),
        },
    )
    print("PASS complete", masks.TOTALS, flush=True)


if __name__ == "__main__":
    main()
