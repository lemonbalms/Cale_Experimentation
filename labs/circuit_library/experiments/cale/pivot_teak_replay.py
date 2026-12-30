"""Prepare a private 39th-layer branch and check a fresh process on real inputs."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import load_file, save_file

from experiments.cale import full, lab_plan
from experiments.cale import pivot_teak as p
from experiments.cale import pivot_teak_gpu as study
from experiments.cale.causal_stats import check

g = study.g
FRAMES = (8, 9, 16, 17, 24, 25, 32, 33)
PLAN = {
    "source": 489,
    "frames": FRAMES,
    "set": "eight",
    "input": "real last-token shared feature after normalization",
    "rule": "Use all four confirmation panels with copy/Reply and both cues. Recheck every unedited packed score. Export exactly eight rows from each shared input matrix and the same eight output columns sorted by source index. Compare all isolated CPU and CUDA projections to a full-grid BF16 reference using a dense product with the other 504 positions zeroed. Report exact rows, maximum absolute error, aggregate relative L2 and worst row. Exact iff every value matches. Do not infer task sufficiency.",
}


def extract(expert, ids):
    check(
        len(ids) == 8 and len(set(ids)) == 8 and min(ids) >= 0 and max(ids) < 512,
        "candidate ids",
    )
    return {
        name: W.detach().cpu().contiguous()
        for name, W in (
            ("gate", expert.gate_proj.weight[ids]),
            ("up", expert.up_proj.weight[ids]),
            ("down", expert.down_proj.weight[:, ids].T),
        )
    }


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(ref, out):
    check(
        ref.shape == out.shape
        and ref.dtype == out.dtype == torch.bfloat16
        and torch.isfinite(ref).all()
        and torch.isfinite(out).all(),
        "finite projection",
    )
    d = out.double() - ref.double()
    n = ref.double().norm(dim=1)
    err = d.norm(dim=1)
    check(n.sum() > 0 and (err[n == 0] == 0).all(), "relative error on nonzero rows")
    return {
        "exact": int((d == 0).all(dim=1).sum()),
        "rows": len(d),
        "relative": float(d.norm() / n.norm()),
        "worst": float((err[n > 0] / n[n > 0]).max()),
        "maxAbs": float(abs(d).max()),
    }


def audit(work, device):
    path = work / f"{device}.safetensors"
    expected = load_file(work / "reference.safetensors")
    result = load_file(path)
    check(set(result) == set(expected) == {"act", "up", "mid", "output"}, "all edges")
    rec = json.loads((work / "manifest.json").read_bytes())
    for file, key in (
        ("unit.safetensors", "weights"),
        ("x.safetensors", "features"),
        ("reference.safetensors", "reference"),
    ):
        check(digest(work / file) == rec[key], "unmodified input")
    check(rec["plan"] == lab_plan.digest(PLAN), "same measurement")

    def compare(sl):
        return {k: metrics(expected[k][sl], result[k][sl]) for k in sorted(result)}

    return {
        **rec,
        "device": device,
        "result": digest(path),
        "all": compare(slice(None)),
        "frames": {
            str(i): compare(slice(64 * j, 64 * j + 64)) for j, i in enumerate(FRAMES)
        },
    }


@torch.inference_mode()
def prepare(dest, packed, source, folder, job):
    check(
        p.spec() == json.loads((p.ROOT / "pivot-teak-inputs.json").read_bytes()), "plan"
    )
    initial = dest / f"teak-{job}.json"
    doc = json.loads(initial.read_bytes())
    check(
        doc["job"] == job and doc["spec"] == p.spec() and len(doc["rows"]) == 40,
        "reference job",
    )
    ids = sorted(doc["rows"][8]["selected"]["eight"])
    check(
        all(sorted(doc["rows"][i]["selected"]["eight"]) == ids for i in FRAMES),
        "one candidate",
    )
    work = folder / str(job)
    work.mkdir(mode=0o700)
    counters = [[0, 0, 0] for _ in range(38)]
    frames = []

    def prompts(tok):
        batches = g.base.encode(tok, job, p.pairs(), groups=5)
        check(lab_plan.digest(batches) == doc["tokens"], "same inputs")
        return [batches[i] for i in FRAMES]

    def step(layer, lm, head, i, t):
        if i < 38:
            g.base.fold.step(g.base.g, layer, lm, head, i, t, counters)
            return
        batch = t["b"][0]
        h = t["states"]["clean"]
        if i == 38:
            out = g.base.g.st.forward(layer, batch, h)
            rolled = g.base.g.st.forward(layer, t["b"][1], t["roll"])
            check(rolled.equal(out.roll(17, 0)), "permuted final input")
            t["states"]["clean"] = out.cpu()
            t["roll"] = rolled.cpu()
            return
        index = FRAMES[len(frames)]
        expert = layer.mlp.shared_expert
        if not frames:
            check(
                study.pine.trial.verify(layer, source)
                == doc["rows"][index]["matrices"],
                "source matrices",
            )
            save_file(extract(expert, ids), work / "unit.safetensors")
        seen = []

        def read(_, args):
            seen.append(args[0].reshape(64, 64, -1)[:, -1].contiguous())

        with expert.gate_proj.register_forward_pre_hook(read):
            y, state = study.pine.trial.capture(layer, batch, h, None)
        rolled = g.base.g.st.forward(layer, t["b"][1], t["roll"])
        check(len(seen) == 1 and y.roll(17, 0).equal(rolled), "permuted output")
        first = batch["x"][:, 40].to(head.weight.device).long()
        logits = study.pine.old.alder.a.raw(
            head, lm.hyper_connection_mixer(y[:, -1:])[:, 0]
        )
        check(
            study.yew.pack(logits, first) == doc["rows"][index]["native"],
            "full native replay",
        )
        mid = torch.zeros_like(state["mid"])
        mid[:, ids] = state["mid"][:, ids]
        ref = study.pine.old.alder.s.project(expert.down_proj, mid)
        W = expert.down_proj.weight.detach().clone()
        W.zero_()
        W[:, ids] = expert.down_proj.weight[:, ids]
        check(study.edges.project(state["mid"], W).equal(ref), "mask and columns")
        frames.append(
            {
                "x": seen[0].cpu(),
                "output": ref.cpu(),
                **{k: state[k][:, ids].cpu() for k in ("up", "act", "mid")},
            }
        )
        t["out"] = index

    with patch.object(g.base.fold, "Fold", g.PrefixFold):
        result = g.base.g.port.compute(packed, source, job, step, prompts=prompts)
    check(
        tuple(result["rows"]) == FRAMES and result["weights"] == doc["weights"],
        "eight native frames",
    )
    batch = {key: torch.cat([rec[key] for rec in frames]) for key in frames[0]}
    save_file({"x": batch.pop("x")}, work / "x.safetensors")
    save_file(batch, work / "reference.safetensors")
    full.dump(
        work / "manifest.json",
        {
            "weights": digest(work / "unit.safetensors"),
            "features": digest(work / "x.safetensors"),
            "reference": digest(work / "reference.safetensors"),
            "source": digest(initial),
            "plan": lab_plan.digest(PLAN),
            "job": job,
            "ids": ids,
            "tokens": result["tokens"],
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("prepare", "cpu", "cuda"))
    args, rest = parser.parse_known_args()
    if args.operation == "prepare":
        prepare(**vars(g.iris.g.cli.cli().parse_args(rest)))
    else:
        check(len(rest) == 1, "private directory")
        print(json.dumps(audit(Path(rest[0]), args.operation), allow_nan=False))
