"""Third study. Vary the granularity of matched budgets with shared random draws."""

import argparse
import itertools
import random
import time
from pathlib import Path

import numpy as np

from experiments.cale import full, geometry, heldout, paired, pilot, preflight, protocol
from experiments.cale.routed import native

STUDY = "allocation-3"
PRIMARY = 65
SECONDARY = 55
CUTS = geometry.CUTS
SEEDS = geometry.SEEDS
GROUPS = ("global", "layer", "shuffled", "expert")
COUNTRIES = (
    ("Iran", "Tehran"),
    ("Iraq", "Baghdad"),
    ("Nepal", "Kathmandu"),
    ("Philippines", "Manila"),
    ("Serbia", "Belgrade"),
    ("Slovakia", "Bratislava"),
    ("Bulgaria", "Sofia"),
    ("Lithuania", "Vilnius"),
    ("Ghana", "Accra"),
    ("Nigeria", "Abuja"),
    ("Uganda", "Kampala"),
    ("Ethiopia", "Addis Ababa"),
    ("Morocco", "Rabat"),
    ("Tunisia", "Tunis"),
    ("Jordan", "Amman"),
    ("Afghanistan", "Kabul"),
    ("Zimbabwe", "Harare"),
    ("Turkey", "Ankara"),
    ("Albania", "Tirana"),
    ("Rwanda", "Kigali"),
)
TOTALS = {"finished": 79, "free": 760, "choice": 6320}
SCORE_SHA = "18cedfcd78d8e3306fe60606a18590c704f8422a339658455af368103cc88e29"


def tasks():
    excluded = {
        r["prompt"].split("?")[0]
        for r in itertools.chain(protocol.items(), heldout.tasks())
    }
    rng = random.Random(20261229)
    for split in ("math", "capital"):
        targets = list(range(4)) * 5
        rng.shuffle(targets)
        for i, index in enumerate(targets):
            if split == "math":
                a, b, c = (rng.randrange(11, 100) for _ in range(3))
                m = rng.choice((17, 19, 23, 29, 31))
                q = f"What is the remainder of ({a} * {b} + {c}) divided by {m}"
                gold = str((a * b + c) % m)
                pool = [str(j) for j in range(m)]
                suffix = "Put only the integer on the last line."
            else:
                country, gold = COUNTRIES[i]
                q = f"What is the capital of {country}"
                pool = [city for _, city in COUNTRIES]
                suffix = "Put only the English city name on the last line."
            if q in excluded:
                raise ValueError("held-out prompt collision")
            excluded.add(q)
            pool.remove(gold)
            options = rng.sample(pool, 3)
            options.insert(index, gold)
            yield {
                "id": f"alloc-{split}-{i + 1:02}",
                "split": split,
                "gold": gold,
                "prompt": f"{q}? {suffix}",
                "options": options,
            }


def jobs():
    yield "baseline", 0, True
    for cut in (PRIMARY, SECONDARY, 50, 60, 70, 75):
        yield "activation", cut, cut in (PRIMARY, SECONDARY)
        for seed in SEEDS:
            for group in GROUPS:
                yield (
                    f"{group}-{seed}",
                    cut,
                    cut == PRIMARY or (cut == SECONDARY and seed == SEEDS[0]),
                )


def controls(budgets, seed):
    """Within a seed all four controls use the very same per-channel random keys."""
    shape = next(iter(budgets.values())).shape
    layers, experts, _ = shape
    keys = np.random.default_rng(seed).random(shape)
    global_rank = geometry.ranks(keys.ravel()).reshape(shape)
    layer_rank = geometry.ranks(keys.reshape(layers, -1)).reshape(shape)
    expert_rank = geometry.ranks(keys)
    rng = np.random.default_rng([seed, 20261229])
    permutation = np.stack([rng.permutation(experts) for _ in range(layers)])
    for cut, base in budgets.items():
        counts = base.sum(axis=-1, keepdims=True)
        shuffled = np.take_along_axis(counts, permutation[..., None], axis=1)
        yield cut, "global", global_rank < base.sum()
        yield cut, "layer", layer_rank < counts.sum(axis=1, keepdims=True)
        yield cut, "shuffled", expert_rank < shuffled
        yield cut, "expert", expert_rank < counts


def validate(keep, base, group):
    if keep.dtype != np.bool_ or keep.shape != base.shape or keep.sum() != base.sum():
        raise ValueError("different total budget")
    a, b = keep.sum(axis=2), base.sum(axis=2)
    if group != "global" and not np.array_equal(a.sum(axis=1), b.sum(axis=1)):
        raise ValueError("different layer budgets")
    if group == "shuffled" and not np.array_equal(
        np.sort(a, axis=1), np.sort(b, axis=1)
    ):
        raise ValueError("expert histogram changed")
    if group in ("activation", "expert") and not np.array_equal(a, b):
        raise ValueError("expert allocation changed")


def build(root, verify=False):
    out = root / "results" / STUDY
    previous = root / "results" / geometry.STUDY
    if not verify:
        (out / "masks").mkdir(parents=True, exist_ok=True)
    path = root / "results/full-1000/t5.npy"
    if geometry.digest(path) != SCORE_SHA:
        raise ValueError("wrong calibration scores")
    scores = np.load(path, allow_pickle=False)
    refs = preflight.read(previous / "masks.json")["masks"]
    budgets = {
        cut: np.load(
            geometry.mask_path(previous, cut, "activation"), allow_pickle=False
        )
        for cut in CUTS
    }
    if scores.shape != protocol.SHAPE or not np.isfinite(scores).all():
        raise ValueError("bad score file")
    total = scores.sum(dtype=np.float64)
    stats = {}

    def save(cut, method, keep):
        base = budgets[cut]
        group = method.split("-")[0]
        validate(keep, base, group)
        name = f"{cut}-{method}"
        expected = round(base.size * (100 - cut) / 100)
        if int(keep.sum()) != expected:
            raise ValueError("wrong number kept")
        dest = geometry.mask_path(out, cut, method)
        if not verify:
            np.save(dest, keep)
        check = np.load(dest, allow_pickle=False)
        if check.dtype != bool or not np.array_equal(check, keep):
            raise ValueError("mask replay differs")
        digest = geometry.digest(dest)
        if group in ("activation", "expert"):
            ref = name.replace("-expert-", "-random-")
            if digest != refs[ref]["hash"]:
                raise ValueError("previous mask differs")
        stats[name] = {
            "hash": digest,
            "retained": expected,
            "overlap": int((base & keep).sum()),
            "live_experts": int(keep.any(axis=2).sum()),
            "score_fraction": float(scores[keep].sum(dtype=np.float64) / total),
        }

    for cut, base in budgets.items():
        save(cut, "activation", base)
    for seed in SEEDS:
        prior = {}
        for cut, group, keep in controls(budgets, seed):
            if group in prior and np.any(keep & ~prior[group]):
                raise ValueError("non-nested masks")
            prior[group] = keep
            save(cut, f"{group}-{seed}", keep)
    if len(stats) != 78:
        raise ValueError("missing masks")
    return stats


def plan(root):
    out = root / "results" / STUDY
    sources = ("allocation", "geometry", "paired", "heldout", "report", "paired_audit")
    return {
        "source": full.fingerprint(),
        "files": {
            s: geometry.digest(Path(__file__).with_name(s + ".py")) for s in sources
        },
        "revision": preflight.REVISION,
        "scores": SCORE_SHA,
        "masks": geometry.digest(out / "masks.json"),
        "tasks": list(tasks()),
        "jobs": list(map(list, jobs())),
        "primary_cut": PRIMARY,
        "secondary_cut": SECONDARY,
        "primary": "math content",
        "contrasts": [
            "layer-global",
            "shuffled-layer",
            "expert-shuffled",
            "activation-expert",
        ],
        "rotations": [0, 1],
        "totals": TOTALS,
    }


def check(root):
    out = root / "results" / STUDY
    frozen = preflight.read(out / "plan.json")
    if frozen != plan(root):
        raise ValueError("plan changed")
    meta = preflight.read(out / "masks.json")
    if set(meta) != {f"{c}-{m}" for m, c, _ in jobs() if c}:
        raise ValueError("missing conditions")
    for name, stat in meta.items():
        if geometry.digest(out / "masks" / (name + ".npy")) != stat["hash"]:
            raise ValueError("mask changed")
    return frozen


def parity(model, experts, tok, group):
    import torch

    def sample(keep):
        with native(experts, keep=keep):
            _, generated, ended = pilot.generate(model, tok, "Return the word ready.")
            return generated, ended, paired.choice_batch(model, *group)

    a, e, x = sample(None)
    b, f, y = sample(np.ones(protocol.SHAPE, dtype=bool))
    if not torch.equal(a, b) or e != f or x != y:
        raise ValueError("all-keep mismatch")
    print("PASS all-keep", a.numel(), "tokens", len(x), "choice rows", flush=True)


def run(model, tok, out, prepared):
    import torch

    free, fixed = prepared
    experts = [layer.mlp.experts for layer in model.model.language_model.layers]
    if model.training or len(experts) != protocol.SHAPE[0]:
        raise RuntimeError("unexpected model")
    counts = dict.fromkeys(TOTALS, 0)
    with torch.inference_mode():
        parity(model, experts, tok, fixed[0])
        for i, (method, cut, generate) in enumerate(jobs(), 1):
            key = f"{cut}-{method}"
            folder = out / key
            folder.mkdir(exist_ok=True)
            start = time.monotonic()
            print("condition", i, "of", TOTALS["finished"], key, flush=True)
            keep = (
                np.load(geometry.mask_path(out, cut, method), allow_pickle=False)
                if cut
                else None
            )
            with native(experts, keep=keep):
                target = folder / "choice.json"
                if not target.exists():
                    result = [
                        r for batch in fixed for r in paired.choice_batch(model, *batch)
                    ]
                    full.dump(target, result)
                counts["choice"] += len(preflight.read(target))
                if generate:
                    for n, batch in enumerate(free):
                        target = folder / f"free-{n}.json"
                        if not target.exists():
                            full.dump(target, full.generate_batch(model, tok, batch))
                        values = preflight.read(target)
                        if [r["id"] for r in values] != [k for k, _ in batch]:
                            raise ValueError("incomplete batch")
                        if not cut and not any(r["status"] == "ok" for r in values):
                            raise RuntimeError("failed baseline")
                        counts["free"] += len(values)
            counts["finished"] = i
            full.dump(out / "progress.json", counts)
            print(
                "done", key, counts, round(time.monotonic() - start, 2), "s", flush=True
            )
    if counts != TOTALS:
        raise ValueError("bad row totals")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    args = parser.parse_args()
    root = Path.cwd()
    out = root / "results" / STUDY
    start = time.monotonic()
    if not (root / "logs/full.ok").exists() or (out / "complete.json").exists():
        raise RuntimeError("checkpoint not verified or study complete")
    tok = preflight.check_tokenizer(
        root / "models" / "Qwen4-35B-A3B" / preflight.REVISION
    )
    if args.freeze and not (out / "plan.json").exists():
        stats = build(root)
        full.dump(out / "masks.json", stats)
        if stats != build(root, verify=True):
            raise ValueError("mask regeneration failure")
        full.dump(out / "plan.json", plan(root))
    manifest = check(root)
    prepared = paired.prepare(tok, manifest)
    if args.freeze:
        print(
            "PASS frozen allocation",
            len(manifest["jobs"]),
            geometry.digest(out / "plan.json"),
        )
        return
    import torch
    import transformers

    model = paired.load_model(root)
    print("loaded", round(time.monotonic() - start, 1), "seconds", flush=True)
    run(model, tok, out, prepared)
    full.dump(
        out / "complete.json",
        {
            **TOTALS,
            "elapsed_s": time.monotonic() - start,
            "peak_reserved_gib": [
                torch.cuda.max_memory_reserved(i) / 2**30 for i in range(4)
            ],
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "plan": geometry.digest(out / "plan.json"),
        },
    )
    print("PASS complete", TOTALS, flush=True)


if __name__ == "__main__":
    main()
