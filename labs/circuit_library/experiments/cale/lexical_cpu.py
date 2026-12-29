"""Check actual Qwen4 address generation and raw BF16 weights without a decoder run."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.cale import lab_plan, pack_model, packed_runtime, preflight
from experiments.cale import lexical_plan as plan
from experiments.cale import lexical_rows as rows
from experiments.cale import recombine_plan as p
from experiments.cale.causal_stats import check

TOKEN = "model.language_model.embed_tokens.weight"
MULT = preflight.PREFIX + "1.ple.ple_embedding.layer_multipliers"


def gram_module(lm):
    return lm.layers[1].ple.ple_embedding


def tables(lm):
    check(
        [i for i, block in enumerate(lm.layers) if block.ple is not None] == [1],
        "PLE support",
    )
    return {"token": lm.embed_tokens, "ngram": gram_module(lm).ngram_embedding}


def addresses(lm, ids):
    """Intercept indices immediately before the actual lookup. No imitation hash."""
    target = gram_module(lm)

    class Captured(Exception):
        pass

    def capture(_, args):
        raise Captured(args[0].cpu())

    hook = target.ngram_embedding.register_forward_pre_hook(capture)
    try:
        target(
            torch.as_tensor(
                ids, dtype=torch.long, device=target.layer_multipliers.device
            ),
            cache=None,
        )
    except Captured as found:
        return found.args[0].numpy()
    finally:
        hook.remove()
    raise ValueError("missing address trace")


def calibration(tokens, grams):
    return {
        side: {
            name: rows.derive(array[:8], 1 << i)
            for name, array in zip(plan.TABLES, (tokens, grams), strict=True)
        }
        for i, side in enumerate(p.SIDES)
    }


def raw_rows(source, ix, table, keys):
    if table == "token":
        return pack_model.tensor(source, ix, TOKEN)[keys]
    names = pack_model.lookup_parts(ix)
    out = []
    for key in keys:
        j, k = divmod(key, 1250028)
        out.append(pack_model.tensor(source, ix, names[j])[k].clone())
    return torch.stack(out)


def variants(native, table, pairs):
    keys = sorted(pairs)
    perm = torch.tensor([keys.index(pairs[k]) for k in keys], device=native.device)
    check(native.dtype == torch.bfloat16 and native.ndim == 2, "weight dtype")
    source = native.cpu()
    changed = native[perm]
    check(torch.equal(changed[perm], native), "row restoration")
    delta = changed.cpu().double().numpy() - source.double().numpy()
    norm = np.linalg.norm(delta, axis=1)
    check(np.isfinite(norm).all() and min(norm) > 0, "empty edit")
    controls = []
    records = []
    for index in range(2):
        rotated = np.stack(
            [
                rows.direction(d, table, k, index)
                for k, d in zip(keys, delta, strict=True)
            ]
        )
        candidate = (source.double() + torch.from_numpy(rotated)).bfloat16()
        actual = candidate.double().numpy() - source.double().numpy()
        size = np.linalg.norm(actual, axis=1)
        err = float(max(abs(size / norm - 1)))
        cosine = float(max(abs((delta * actual).sum(1) / (norm * size))))
        check(err <= 0.01 and cosine <= 0.40, "control mismatch")
        records.append({"relative_error": err, "max_abs_cosine": cosine})
        controls.append(candidate.to(native.device))
    return (changed, *controls), {
        "count": len(keys),
        "map": rows.signature(pairs),
        "native_sha256": hashlib.sha256(
            source.view(torch.uint8).numpy().tobytes()
        ).hexdigest(),
        "controls": records,
    }


def patches(lm, source, ix, maps):
    modules = tables(lm)
    check(
        torch.equal(
            gram_module(lm).layer_multipliers.cpu(), pack_model.tensor(source, ix, MULT)
        ),
        "multiplier",
    )
    result, audit = {}, {}
    for side, group in maps.items():
        result[side], audit[side] = {}, {}
        for table, pairs in group.items():
            keys = sorted(pairs)
            native = modules[table].weight[keys]
            check(
                torch.equal(native.cpu(), raw_rows(source, ix, table, keys)),
                "checkpoint row",
            )
            edits, record = variants(native, table, pairs)
            result[side][table] = (keys, native, edits)
            audit[side][table] = record
    return result, audit


@torch.inference_mode()
def run(packed, source):
    check(
        plan.RULES == preflight.read(p.ROOT / "lexical-plan.json"), "protocol changed"
    )
    check(p.unique() == 8784, "list overlap")
    tok = preflight.check_tokenizer(packed)
    model, _ = packed_runtime.skeleton(packed)
    lm = model.eval().requires_grad_(False).model.language_model
    check(
        not lm.config.tie_word_embeddings
        and model.lm_head.weight.data_ptr() != lm.embed_tokens.weight.data_ptr(),
        "tied readout",
    )
    ix = preflight.check_index(preflight.read(source / "model.safetensors.index.json"))
    records = {}
    maps = None
    for seed in p.SEEDS:
        examples, ids, reference = p.batch_inputs(seed, tok)
        check(lab_plan.digest(reference) == p.INPUTS[seed], "token mismatch")
        tokens = np.array(ids, dtype=np.int64)
        grams = addresses(lm, ids)
        if maps is None:
            check(seed == 280340, "calibration changed")
            maps = calibration(tokens, grams)
        records[str(seed)] = {
            "inputs": lab_plan.digest(reference),
            "rows": lab_plan.digest(examples),
            "counts": rows.coverage(tokens, grams, maps),
            "ngram_addresses": hashlib.sha256(
                grams.astype("<i8").tobytes()
            ).hexdigest(),
        }
    _, evidence = patches(lm, source, ix, maps)
    return {
        "plan": lab_plan.digest(plan.RULES),
        "model": preflight.REVISION,
        "weight_rows": evidence,
        "checks": records,
        "scope": "Actual indices and parameter rows. Does not measure downstream choices.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packed", type=Path)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = run(args.packed, args.source)
    print(json.dumps(report, separators=(",", ":"), allow_nan=False))
