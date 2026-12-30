"""Reconnect just the three calibration coordinates after physical knockout."""

import json
import time

import torch
from safetensors.torch import load_file

from experiments.cale import full, lab_plan, preflight
from experiments.cale import pivot_gpu as base
from experiments.cale import pivot_native_gpu as cli
from experiments.cale import pivot_plane_gpu as plane
from experiments.cale import pivot_quill_edit_gpu as e
from experiments.cale import pivot_quill_gpu as capture
from experiments.cale import pivot_quill_path as plan
from experiments.cale.causal_stats import check

p = plan.p


def bridge(z, cut, pair, q, u):
    delta = z.double() - cut.double()
    parallel = (delta @ q) @ q.T
    unrelated = (delta @ u) @ u.T
    plus = (cut.double() + parallel).to(z.dtype)
    rest = (z.double() - parallel).to(z.dtype)
    equal, a = plane.match(z, cut, pair.float() - z.float())
    cross, b = plane.match(cut, plus, unrelated.float())
    other, c = plane.match(z, rest, -unrelated.float())
    check(
        torch.allclose(
            ((delta - parallel) @ q), torch.zeros_like(delta @ q), atol=1e-8
        ),
        "orthogonal remainder",
    )
    return [z, cut, pair, equal, plus, cross, rest, other, z.clone()], {
        "dose": torch.stack([a, b, c]).tolist(),
        "parallel": parallel.norm(dim=-1).tolist(),
        "total": delta.norm(dim=-1).tolist(),
    }


@torch.inference_mode()
def run(dest, packed, source, folder, job):
    tick = time.monotonic()
    path = dest / f"quill_path-{job}.json"
    original = dest.parent / f"pivot-380/quill-{job}.json"
    last = dest.parent / f"pivot-381/quill_edit-{job}.json"
    private = folder / f"quill-{job}.safetensors"
    check(dest.name == "pivot-382" and not path.exists(), "destination")
    ref, prior = map(preflight.read, [original, last])
    spec = p.spec()
    check(
        ref["job"] == prior["job"] == job
        and ref["spec"] == prior["spec"] == spec
        and ref["tokens"] == plan.edit.TOKENS[job]
        and capture.file_hash(private) == ref["cache"]
        and prior["source"] == capture.file_hash(original)
        and prior["secondary"] == lab_plan.digest(plan.edit.PLAN),
        "source identity",
    )
    lm, head, tok = base.load(packed)
    layout = p.layout(job)
    check(lab_plan.digest(p.encode(tok, layout)) == ref["tokens"], "tokens")
    idx = source / "model.safetensors.index.json"
    check(capture.file_hash(idx) == spec["index"], "checkpoint")
    index = preflight.check_index(preflight.read(idx))
    check(
        capture.check_source(lm.layers[39], source, index) == ref["weight"],
        "down projection",
    )
    raw = lm.layers[39].mlp.shared_expert.down_proj.weight
    cache = load_file(private, device="cuda:0")
    fits = e.calibrate(layout, cache, raw)
    records = []
    for i, here in enumerate(fits):
        edits, info = e.weight_bank(raw, here, fits[1 - i])
        check({**here["summary"], **info} == prior["banks"][i], "training")
        for record in prior["records"]:
            j = record["batch"]
            if layout[j]["group"] // 2 != i:
                continue
            data = {k: v[j] for k, v in cache.items()}
            z = data["shared"]
            x = data["input"]
            cut, pair = [e.project(x, edits[k]) for k in ("columns", "matched")]
            outputs, meta = bridge(
                z, cut, pair, here["q"].to(z.device), fits[1 - i]["q"].to(z.device)
            )
            scores = {}
            for name, v in zip(plan.ARMS, outputs, strict=True):
                state = plane.states(data, v)
                b = {"last": torch.zeros(64, device=v.device, dtype=torch.long)}
                scores[name] = base.output(lm, head, state[:, None], b)
                if name in ("clean", "restore"):
                    check(state.equal(data["final"]), "state")
                if name in record["scores"]:
                    check(scores[name] == record["scores"][name], "readout")
            records.append({"batch": j, "scores": scores, **meta})
    check(len(records) == 24 and e.digest(raw) == ref["weight"], "complete")
    result = {
        "job": job,
        "spec": spec,
        "path": lab_plan.digest(plan.PLAN),
        "source": capture.file_hash(last),
        "records": records,
    }
    full.atomic(path, json.dumps(result, separators=(",", ":"), allow_nan=False) + "\n")
    print("done", job, round(time.monotonic() - tick, 2), flush=True)


if __name__ == "__main__":
    run(**vars(cli.cli().parse_args()))
