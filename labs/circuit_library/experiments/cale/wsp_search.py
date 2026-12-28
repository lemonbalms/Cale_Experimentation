"""Select edits, specialists and blends on development items only."""

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from experiments.cale import (
    full,
    preflight,
    wsp_harness,
)
from experiments.cale import wsp_edit as edit
from experiments.cale import wsp_plan as plan


def save_mask(folder, label, mask):
    path = folder / (label + ".bits")
    path.write_bytes(np.packbits(mask, bitorder="little").tobytes())
    return {"name": path.name, "sha": edit.packed_id(mask), "kept": int(mask.sum())}


def fetch(folder, entry, valid):
    path = folder / entry["name"]
    if (
        path.parent != folder
        or path.name != entry["name"]
        or edit.fingerprint(path) != entry["sha"]
    ):
        raise ValueError("invalid artifact")
    if path.suffix == ".safetensors":
        return load_file(path)
    if path.suffix != ".bits":
        raise ValueError("wrong artifact")
    mask = (
        np.unpackbits(
            np.frombuffer(path.read_bytes(), np.uint8),
            count=valid.size,
            bitorder="little",
        )
        .reshape(valid.shape)
        .astype(bool)
    )
    if (
        edit.packed_id(mask) != entry["sha"]
        or int(mask.sum()) != entry["kept"]
        or (mask & ~valid).any()
    ):
        raise ValueError("wrong overlay")
    return mask


def run(w, phase, rows, label, recipe, assets, valid):
    config = {k: assets[v] for k, v in recipe.items() if k != "mode"}
    args = {k: fetch(w.root / "library", v, valid) for k, v in config.items()}
    version = plan.digest(config) if args else "base"
    with edit.apply(w, **args):
        _data, scores = w.run(phase, label, rows, recipe["mode"], version)
    return scores


def compare(base, sc):
    return {
        "passes": plan.passed(base, sc),
        "totals": plan.totals(sc),
        "lengths": wsp_harness.paired_lengths(base, sc),
    }


def seal(root, selection):
    key = plan.digest(selection)
    path = root / "selection.json"
    if path.exists() and plan.digest(preflight.read(path)) != key:
        raise ValueError("selection is frozen")
    if not path.exists():
        full.dump(path, selection)
    seal = root / "selection.sha256"
    if seal.exists() and seal.read_text().strip() != key:
        raise ValueError("mismatched selection")
    if not seal.exists():
        with seal.open("x") as f:
            f.write(key + "\n")
    return key


def selected(root):
    obj = preflight.read(root / "selection.json")
    if (root / "selection.sha256").read_text().strip() != plan.digest(obj) or obj[
        "plan"
    ] != plan.digest(preflight.read(root / "plan.json")):
        raise ValueError("selection changed")
    return obj


def specialist_ok(base, sc, group):
    rows = [x for x in sc if x["group"] == group]
    return (
        bool(rows)
        and plan.passed(base, sc, group)
        and sum(x["content"] for x in rows) >= 0.75 * len(rows)
    )


def choose(scores, names, reference="base"):
    return min(
        (k for k in names if plan.passed(scores[reference], scores[k])),
        key=lambda k: plan.rank(scores[k]),
        default=None,
    )


def smoke(w, folder, entry, valid, prompt):
    path = folder / (entry["name"] + ".smoke.json")
    if path.exists() and preflight.read(path).get("sha") == entry["sha"]:
        return
    with edit.apply(w, patch=fetch(folder, entry, valid)):
        x = torch.tensor([preflight.encode(w.tok, prompt)], device=w.device)
        w.reserve("search", "smoke-" + entry["name"], 1)
        out = w.model(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            use_cache=False,
            logits_to_keep=1,
        )
        if not torch.isfinite(out.logits).all():
            raise RuntimeError("smoke failed")
    full.dump(path, {"sha": entry["sha"], "finite": True})


def search(w):
    if (w.root / "selection.sha256").exists():
        selected(w.root)
        print("already sealed")
        return
    if (w.root / "guard").exists():
        raise ValueError("guard opened")
    dev = plan.panel(w.root, "dev")
    folder = w.root / "library"
    folder.mkdir(exist_ok=True)
    valid = edit.parent(w)
    scores, recipes, assets = {}, {}, {}

    def test(label, mode="normal", **kwargs):
        recipes[label] = {"mode": mode, **kwargs}
        scores[label] = run(w, "search", dev, label, recipes[label], assets, valid)

    def patch(label, alpha, random=False):
        path = folder / (label + ".safetensors")
        save_file(edit.build(w, directions, alpha, random), path)
        assets[label] = {
            "name": path.name,
            "sha": edit.fingerprint(path),
            "strength": alpha,
            "random": random,
        }

    test("base")
    test("off", "off")
    test("brief", "brief")
    directions = edit.propose(w)
    for name, alpha in zip(("weak", "strong"), plan.RULES["edits"], strict=True):
        patch(name, alpha)
        smoke(w, folder, assets[name], valid, dev[0]["prompt"])
        test(name, patch=name)
    best = choose(scores, ["weak", "strong"]) or min(
        ("weak", "strong"), key=lambda k: plan.rank(scores[k])
    )
    patch("random", assets[best]["strength"], True)
    smoke(w, folder, assets["random"], valid, dev[0]["prompt"])
    test("random", patch="random")
    test("combined", "brief", patch=best)
    # Random controls are never eligible. Reject patches that do not beat either simpler counterfactual.
    allow = ["base", "brief", "off"]
    if plan.rank(scores[best]) < plan.rank(scores["random"]):
        allow.append(best)
    if plan.rank(scores["combined"]) < plan.rank(scores["brief"]):
        allow.append("combined")
    winner = choose(scores, allow)
    ref = scores[winner]
    recipe = recipes[winner]
    print("FIXED POLICY", winner, flush=True)
    energies = []
    specialists = {}
    for group in plan.DOMAINS:
        energy = np.load(w.root / "observe" / (group + ".npy"), allow_pickle=False)
        energies.append(energy)
        for keep in plan.RULES["specialist_keep"]:
            key = f"{group}-{round(keep * 100)}"
            assets[key] = save_mask(folder, key, edit.pick(energy, valid, keep))
            test(key, **recipe, mask=key)
            if specialist_ok(ref, scores[key], group):
                specialists[group] = key
                break
    blends = []
    if len(specialists) == len(plan.DOMAINS):
        sources = [fetch(folder, assets[key], valid) for key in specialists.values()]
        for keep in plan.RULES["blend_keep"]:
            key = f"blend-{round(keep * 100)}"
            assets[key] = save_mask(
                folder, key, edit.compose(sources, energies, valid, keep)
            )
            test(key, **recipe, mask=key)
            if plan.passed(scores["base"], scores[key]) and plan.passed(
                ref, scores[key]
            ):
                blends.append(key)
        fallback = blends or [k for k in recipes if k.startswith("blend-")]
        probe = min(fallback, key=lambda k: plan.rank(scores[k]))
        # Controls for an identical overlay size and generation policy.
        keep = assets[probe]["kept"] / int(valid.sum())
        rng = np.random.default_rng(plan.RULES["seed"] + 1)
        assets["shuffle"] = save_mask(
            folder,
            "shuffle",
            edit.pick(rng.random(valid.shape, dtype=np.float32), valid, keep),
        )
        test("shuffle", **recipe, mask="shuffle")
    else:
        probe = None
    selection = {
        "plan": plan.digest(preflight.read(w.root / "plan.json")),
        "parent": edit.packed_id(valid),
        "assets": assets,
        "recipes": recipes,
        "best_edit": best,
        "layers": [i for _, i, _, _ in directions],
        "policy": winner,
        "specialists": specialists,
        "blend": probe,
        "eligible": probe in blends,
        "dev": {k: compare(scores["base"], v) for k, v in scores.items()},
        "choice": wsp_harness.choice_stats(
            scores["base"], [({"with_edit": k}, scores[k]) for k in allow]
        ),
    }
    print("SEALED", seal(w.root, selection), winner, specialists, probe, flush=True)
