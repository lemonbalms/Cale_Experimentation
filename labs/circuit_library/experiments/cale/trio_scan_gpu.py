"""Trace real K/V groups through query channels and restrict the destination writes."""

import json
import time

import torch

from experiments.cale import (
    atlas_calib,
    duet_probe,
    full,
    lab_plan,
    limb_gpu,
    trio_data,
)
from experiments.cale import duet_head as head
from experiments.cale import duet_ops as op
from experiments.cale import lab_stream as st
from experiments.cale import trio_scan as scan
from experiments.cale.causal_stats import check


def restrict(key, x, y):
    if key == "all":
        return y
    if key == "none":
        return x
    kind, zone = key.split(".")
    check(
        kind in ("only", "except") and x.shape == y.shape == (1, 94, 4096),
        "receiver mask",
    )
    base, donor = (x, y) if kind == "only" else (y, x)
    z = base.clone()
    if zone not in scan.REGIONS:
        check(zone.startswith("head") and zone[4:].isdigit(), "query name")
        i = int(zone[4:])
        check(0 <= i < 16, "query")
        z[:, :, 256 * i : 256 * (i + 1)] = donor[:, :, 256 * i : 256 * (i + 1)]
    else:
        ix = list(scan.REGIONS[zone])
        z[:, ix] = donor[:, ix]
    return z


def kv_slice(g):
    return slice(g * 256, (g + 1) * 256)


def project_group(x, y, g):
    check(g in (0, 1), "group")
    values = {}
    for k in ("k", "v"):
        check(x[k].shape == y[k].shape == (1, 512), "KV groups")
        z = x[k].clone()
        z[:, kv_slice(g)] = y[k][:, kv_slice(g)]
        values[k] = z
    return values


def projected_output(x, y, g):
    check(x.shape == y.shape == (1, 94, 4096), "query groups")
    z = x.clone()
    z[:, :, g * 2048 : (g + 1) * 2048] = y[:, :, g * 2048 : (g + 1) * 2048]
    return z


def changes(layer, info, h, source, options, baseline):
    origin, x = head.run_layer(layer, info, h)
    target, y = head.run_layer(layer, info, op.splice(h, source))

    def send(z):
        return head.run_layer(layer, info, h, replace=(scan.POST, z))[0]

    def compare(a, b):
        check(torch.equal(a[:, 56:], b[:, 56:]), "downstream replay")

    out = {"0": origin, "h": target}
    if baseline or any(k.startswith("v") for k in options):
        val, only = head.run_layer(layer, info, h, y, "v")
        out["v"] = val
    if "undo" in options:
        out["undo"], _ = head.run_layer(layer, info, h, y, "undo")
        check(torch.equal(out["undo"], origin), "undo")
    for g, tag in enumerate(("a", "b")):
        donor = project_group(x, y, g)
        for mask, key in (("b", tag), ("v", "v" + tag)):
            if key not in options and not baseline:
                continue
            partial, record = head.run_layer(layer, info, h, donor, mask)
            full = y if mask == "b" else only
            expected = projected_output(x["o"], full["o"], g)
            compare(record["o"], expected)
            if baseline:
                compare(partial, send(expected))
            out[key] = partial
    for key in options:
        if key not in out:
            out[key] = send(restrict(key, x["o"], y["o"]))
            if key == "all":
                compare(out[key], target)
            if key == "none":
                check(torch.equal(out[key], origin), "null receiver")
    return {k: op.splice(out[k], origin) for k in options}


class Scan:
    def __init__(self, x, y, meta):
        self.info = meta
        self.states = {"pass": {(): x}, "cut": {(): y}}
        self.depth = 0

    def advance(self, i, layer):
        if i not in scan.p.TARGET:
            for group in self.states.values():
                for key, h in group.items():
                    group[key] = st.forward(layer, self.info, h).cpu()
        else:
            d = self.depth
            check(i == scan.p.TARGET[d], "layers")
            new = {}
            for mode, other in (("pass", "cut"), ("cut", "pass")):
                src = self.states[other][("0",) * d]
                updated = {}
                for prefix, h in self.states[mode].items():
                    options = dict.fromkeys(
                        path[d] for path in scan.PATHS.values() if path[:d] == prefix
                    )
                    delta = changes(
                        layer, self.info, h, src, options, prefix == ("0",) * d
                    )
                    for key, v in delta.items():
                        updated[prefix + (key,)] = v
                new[mode] = updated
            self.states = new
            self.depth += 1
        for group in self.states.values():
            ref = group[("0",) * self.depth]
            check(
                all(torch.equal(v[:, :56], ref[:, :56]) for v in group.values()),
                "prefix reset",
            )
            for tag in ("none", "undo"):
                check(torch.equal(group[(tag,) * self.depth], ref), "undo forward")
            check(
                torch.equal(group[("all",) * self.depth], group[("h",) * self.depth]),
                "all forward",
            )

    def decode(self, lm, head):
        check(self.depth == 3, "layers")
        return {
            m + "." + k: st.decode(lm, head, g[path].cuda(), self.info)[0]
            for m, g in self.states.items()
            for k, path in scan.PATHS.items()
        }


def validate_tokens(tok, ids):
    for row in ids[::4][:24]:
        check(
            tok.decode(row[56:60]).strip().isdecimal()
            and tok.decode(row[60:63]).strip() in ("[B]", "[C]", "[D]"),
            "number and label",
        )
        check(
            tok.decode(row[63:64]) == " " and tok.decode(row[64:66]).isdecimal(),
            "second",
        )
        check(
            tok.decode(row[80:87]).strip() == "Answer with one letter only.",
            "instruction",
        )
        check(
            tok.decode(row[89:92]) == "<|im_start|>assistant\n"
            and tok.decode(row[92:94]) == "<think></think>",
            "header",
        )


@torch.inference_mode()
def run(folder, packed, source, seed, job):
    t = time.monotonic()
    dest = folder / f"scan-{job}.json"
    check(folder.name == scan.PANELS[seed] and not dest.exists(), "destination")
    prior = scan.reference(folder.parent, seed, job)
    vectors, _, meta = atlas_calib.inventory(folder.parent / "atlas-224")
    check(meta == scan.p.old.old.previous.inputs()["calibration"], "calibration")
    lm, head, tok = st.load_trunk(packed)
    ids, c = scan.p.tokens(seed, tok)
    check(c == trio_data.inputs()[str(seed)], "tokens")
    validate_tokens(tok, ids)
    blocks = list(range(job, 24, 3))
    cases = {k: limb_gpu.initial(lm, ids, k) for k in blocks}

    def step(i, layer):
        for k, item in cases.items():
            if i < 24:
                limb_gpu.step(layer, i, item, None, None, False)
            elif i == 24:
                states, info, prefix, _ = item
                check(not any(prefix), "initial prefix")
                h = duet_probe.labels(states, scan.p.PAIRS[k % 6], vectors)
                cases[k] = Scan(*op.endpoint(layer, info["0"], *h), info["0"])
            else:
                item.advance(i, layer)

    duet_probe.stream(lm, source, t, step)
    scores = []
    for k, model in cases.items():
        z = model.decode(lm, head)
        scan.replay(z, prior["results"][prior["blocks"].index(k)]["scores"])
        scores.append(z)
    rec = {
        "job": job,
        "seed": seed,
        "blocks": blocks,
        "scores": scores,
        "rules": lab_plan.digest(scan.RULES),
        "source": lab_plan.digest(prior),
    }
    full.atomic(dest, json.dumps(rec, allow_nan=False, separators=(",", ":")) + "\n")
    print("scan complete", seed, job, flush=True)


if __name__ == "__main__":
    duet_probe.cli(run, scan.PANELS)
