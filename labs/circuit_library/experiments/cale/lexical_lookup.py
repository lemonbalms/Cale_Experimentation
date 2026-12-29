"""Read-only sparse table variants. Neither the checkpoint nor the token IDs change."""

import hashlib
from contextlib import contextmanager

import numpy as np
import torch
from torch import nn

from experiments.cale import lab_plan, preflight
from experiments.cale import lexical_cpu as cpu
from experiments.cale import lexical_plan as plan
from experiments.cale import lexical_rows as rows
from experiments.cale import recombine_plan as p
from experiments.cale.causal_stats import check


class EditedLookup(nn.Module):
    """A static table represented by the immutable original plus replacement rows."""

    def __init__(self, original, keys, values, count):
        super().__init__()
        check(
            sorted(set(keys)) == keys
            and keys
            and len(values) == len(keys)
            and values.shape[1:] == original.weight.shape[1:]
            and values.device == original.weight.device
            and values.dtype == original.weight.dtype,
            "bad weight overlay",
        )
        self.original = original
        self.keys = torch.tensor(keys, device=values.device, dtype=torch.long)
        self.values = values
        self.count = count
        self.calls = 0

    @property
    def weight(self):
        # The PLE implementation consults this attribute for device placement.
        return self.original.weight

    def forward(self, ids):
        indices = torch.searchsorted(self.keys, ids.contiguous()).clamp_max(
            len(self.keys) - 1
        )
        hit = self.keys[indices] == ids
        check(
            (hit.flatten(1).sum(1) == self.count).all().item(),
            "unexpected lookup count",
        )
        out = self.original(ids)
        out[hit] = self.values[indices[hit]]
        self.calls += 1
        return out


def select(patch, table, arm):
    keys, native, choices = patch
    if arm == "undo":
        # Directly reinsert the original rows, including them in the full lookup.
        return keys, native
    if arm in ("joint", table):
        return keys, choices[0]
    for j in range(2):
        if arm == f"{table}.n{j}":
            return keys, choices[j + 1]
    return None


@contextmanager
def install(lm, edits, table, arm):
    check(arm in plan.WEIGHTS and table in plan.TABLES, "unknown intervention")
    selected = select(edits[table], table, arm)
    if selected is None:
        yield
        return
    obj, attr, count = (
        (lm, "embed_tokens", 2)
        if table == "token"
        else (cpu.gram_module(lm), "ngram_embedding", 80)
    )
    original = getattr(obj, attr)
    replacement = EditedLookup(original, *selected, count)
    setattr(obj, attr, replacement)
    try:
        yield
        check(replacement.calls > 0, "unused row edit")
    finally:
        setattr(obj, attr, original)


def validate(lm, tok, source, packed_ids, seed, report):
    check(
        report["model"] == preflight.REVISION
        and report["plan"] == lab_plan.digest(plan.RULES)
        and set(report["checks"]) == {str(s) for s in p.SEEDS},
        "wrong CPU certificate",
    )
    calibration = p.generate(280340)[:8]
    stimuli = p.legend_plan.prompts(calibration, "tag")
    ids = [
        tok.apply_chat_template(
            [{"role": "user", "content": v}],
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="off",
            return_dict=False,
        )
        for v in stimuli
    ]
    maps = cpu.calibration(np.array(ids), cpu.addresses(lm, ids))
    grams = cpu.addresses(lm, packed_ids)
    proof = report["checks"][str(seed)]
    check(
        proof["inputs"] == p.INPUTS[seed]
        and proof["rows"] == lab_plan.digest(p.generate(seed))
        and proof["counts"] == rows.coverage(np.asarray(packed_ids), grams, maps)
        and hashlib.sha256(grams.astype("<i8").tobytes()).hexdigest()
        == proof["ngram_addresses"],
        "changed ngram input",
    )
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    edits, record = cpu.patches(lm, source, ix, maps)
    check(record == report["weight_rows"], "changed weight rows")
    return edits, ix


def check_batch(lm, edits, tokens):
    check(len(tokens) % 8 == 0, "partial batch")
    peer = torch.arange(len(tokens), device=tokens.device)
    for table in plan.TABLES:

        def read(table=table):
            return (
                lm.embed_tokens(tokens)
                if table == "token"
                else cpu.gram_module(lm)(tokens, cache=None)
            )

        base = read()
        for i, side in enumerate(p.SIDES):
            for arm in ("joint", "undo"):
                with install(lm, edits[side], table, arm):
                    value = read()
                expected = base if arm == "undo" else base[peer ^ (1 << i)]
                check(
                    value.dtype == expected.dtype == torch.bfloat16
                    and torch.equal(
                        value.view(torch.int16), expected.view(torch.int16)
                    ),
                    "lookup replay",
                )
            check(
                torch.equal(base.view(torch.int16), read().view(torch.int16)),
                "table leak",
            )


@torch.inference_mode()
def replay(packed, source):
    report = preflight.read(p.ROOT / "lexical-cpu.json")
    model, _ = cpu.packed_runtime.skeleton(packed)
    lm = model.eval().requires_grad_(False).model.language_model
    tok = preflight.check_tokenizer(packed)
    counts = {}
    for seed in p.SEEDS:
        _, ids, info = p.batch_inputs(seed, tok)
        check(lab_plan.digest(info) == p.INPUTS[seed], "tokens")
        edits, _ = validate(lm, tok, source, ids, seed, report)
        for start in range(0, len(ids), 32):
            check_batch(lm, edits, torch.tensor(ids[start : start + 32]))
        counts[str(seed)] = len(ids)
    return {
        "cpu": lab_plan.digest(report),
        "inputs": counts,
        "tables": list(plan.TABLES),
        "sides": list(p.SIDES),
        "exact_joint": True,
        "exact_undo": True,
        "scope": "Bit-exact BF16 table outputs for unmodified input IDs. No decoder scores.",
    }


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    torch.set_num_threads(1)
    print(
        json.dumps(
            replay(*map(Path, sys.argv[1:3])), allow_nan=False, separators=(",", ":")
        )
    )
