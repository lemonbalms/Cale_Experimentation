"""Separate, predeclared follow-up. Force a task cue, then let the model choose digits."""

import argparse
import os
from pathlib import Path

import torch

from experiments.cale import (
    full,
    preflight,
    wsp_harness,
)
from experiments.cale import wsp_edit as edit
from experiments.cale import wsp_guard as guard
from experiments.cale import wsp_plan as plan
from experiments.cale import wsp_report as report
from experiments.cale import wsp_search as search
from experiments.cale import wsp_worker as worker

PREFIX = "\n\nFinal answer (remainder):\n"
BUDGET = {"cue": 8}
RULES = {
    "version": "cue-1",
    "prefix": PREFIX,
    "budget": BUDGET,
    "policy": "math: low reasoning, fixed prefix after close, 1-2 digits. Others: off.",
    "tests": ["unmodified packed run", "development-selected channel overlay alone"],
    "selection": "no tuning or guard reselection; compare both against existing base and brief",
    "targets": plan.RULES["targets"],
}


class Cue(worker.DecimalAnswer):
    def __init__(self, tok, mask, device, stop):
        super().__init__(tok, mask, device, stop)
        self.cue = torch.tensor(
            tok.encode(PREFIX, add_special_tokens=False), device=device
        )
        if self.cue.numel() == 0 or any(c.isdigit() for c in PREFIX):
            raise ValueError("cue cannot contain digits")

    def __call__(self, input_ids, scores):
        # Pause the decimal automaton until every fixed prefix token has been emitted.
        last = input_ids[:, -1]
        n = len(self.cue)
        self.stage = torch.where(
            (last == self.close[0]) & self.math, 1, self.stage + (self.stage > 0)
        )
        prefix = (self.stage > 0) & (self.stage <= n)
        token = self.cue[(self.stage - 1).clamp(0, n - 1)]
        after = self.stage > n
        digits = scores.index_select(1, self.ids)
        stop = (self.stage >= n + 3) | (
            (self.stage >= n + 2) & (scores.amax(dim=1) > digits.amax(dim=1))
        )
        scores.masked_fill_((self.stage > 0)[:, None], -torch.inf)
        scores[:, self.ids] = torch.where(
            (after & ~stop)[:, None], digits, scores[:, self.ids]
        )
        scores[:, self.stop] = torch.where(stop, 0.0, scores[:, self.stop])
        old = scores.gather(1, token[:, None])
        scores.scatter_(1, token[:, None], torch.where(prefix[:, None], 0.0, old))
        return scores


class CueWorker(worker.Worker):
    decoder = Cue


def register(root):
    folder = root / "followup"
    target = folder / "registered.json"
    proposal = {"plan": plan.digest(preflight.read(root / "plan.json")), "rules": RULES}
    if target.exists():
        if preflight.read(target) != proposal:
            raise ValueError("study changed")
        return plan.digest(proposal)
    if (root / "opened.json").exists() or (root / "guard").exists():
        raise ValueError("must register before guard")
    folder.mkdir(exist_ok=True)
    full.dump(target, proposal)
    return plan.digest(proposal)


def followup(root, packed):
    fingerprint = register(root)
    sel = search.selected(root)
    if preflight.read(root / "complete.json")["selection"] != plan.digest(sel):
        raise ValueError("finish main study first")
    w = CueWorker(root, packed)
    # Leave service allocations untouched. Mixed 1/18/20-row batches can fragment
    # the recurrent prefill allocator. The worker has already checked free VRAM.
    for i in range(3):
        total = torch.cuda.mem_get_info(i)[1]
        torch.cuda.set_per_process_memory_fraction(12.80 * 2**30 / total, i)
    folder = root / "followup"
    w.root = folder
    w.ledger = wsp_harness.PassBook(folder / "budget.json", fingerprint, BUDGET)
    rows = guard.legacy()
    test = plan.panel(root, "guard")
    valid = edit.parent(w)
    if edit.packed_id(valid) != sel["parent"]:
        raise ValueError("invalid packed source")
    # Warm the kernels, using a development prompt only. The time is not part of the 40 legacy items.
    w.run("cue", "warmup", plan.panel(root, "dev")[:1], "brief", fingerprint)
    for name, asset in (("cue", None), ("overlay", sel["blend"])):
        if name == "overlay" and not asset:
            continue
        item = sel["assets"][asset] if asset else None
        mask = search.fetch(root / "library", item, valid) if item else None
        version = plan.digest([fingerprint, item])
        with edit.apply(w, mask=mask):
            torch.cuda.empty_cache()
            w.run("cue", name, test, "brief", version)
            for g in plan.DOMAINS[:2]:
                torch.cuda.empty_cache()
                w.run(
                    "cue",
                    name + "-" + g,
                    [r for r in rows if r["split"] == g],
                    "brief",
                    version,
                )
    full.dump(
        folder / "complete.json",
        {"registration": fingerprint, "selection": plan.digest(sel)},
    )


def evidence(root, base):
    folder = root / "followup"
    fingerprint = register(root)
    sel = search.selected(root)
    if preflight.read(folder / "complete.json") != {
        "registration": fingerprint,
        "selection": plan.digest(sel),
    }:
        raise ValueError("unmatched followup")
    legacy = guard.legacy()
    test = plan.panel(root, "guard")
    out = {
        "registration": fingerprint,
        "budget": wsp_harness.PassBook(
            folder / "budget.json", fingerprint, BUDGET
        ).load_state()["runs_used"],
        "results": {},
    }
    for name, asset in (("cue", None), ("overlay", sel["blend"])):
        if name == "overlay" and not asset:
            continue
        item = sel["assets"][asset] if asset else None
        version = plan.digest([fingerprint, item])

        def get(label, rows, version=version):
            key = plan.digest(
                [
                    preflight.read(root / "plan.json")["snapshot"],
                    "cue",
                    label,
                    rows,
                    "brief",
                    version,
                ]
            )
            data = preflight.read(folder / "cue" / (label + ".json"))
            if data["key"] != key or data["version"] != version:
                raise ValueError("mismatched run")
            return plan.score(data["records"], rows), data["seconds"]

        a, seconds = get(name, test)
        b = []
        elapsed = 0
        for g in plan.DOMAINS[:2]:
            r, t = get(name + "-" + g, [x for x in legacy if x["split"] == g])
            b += r
            elapsed += t
        result = {
            "guard": report.measurements(a, base["guard"]["base"], seconds),
            "regression": report.measurements(b, base["regression"]["base"], elapsed),
            "targets": report.targets(b, elapsed),
        }
        result["passed"] = (
            result["guard"]["passed"]
            and result["regression"]["passed"]
            and all(result["targets"].values())
        )
        out["results"][name] = result
        base["guard"][name] = a
        base["regression"][name] = b
        base["times"]["guard"][name] = seconds
        base["times"]["regression"][name] = elapsed
    return out


@torch.inference_mode()
def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("--packed", type=Path)
    p.add_argument("--audit", type=Path)
    args = p.parse_args()
    if args.audit:
        dest = args.audit
        bundle = preflight.read(dest / "wsp-items.json")
        out = evidence(args.study, bundle)
        full.dump(dest / "wsp-cue.json", out)
        full.dump(
            dest / "wsp-cue-items.json",
            {
                k: {n: bundle[k][n] for n in out["results"]}
                for k in ("guard", "regression")
            },
        )
        print(out)
    elif args.packed:
        with worker.lock(args.study):
            followup(args.study, args.packed)
    else:
        print("REGISTER", register(args.study))


if __name__ == "__main__":
    main()
