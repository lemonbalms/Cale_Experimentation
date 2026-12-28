"""Single-owner, offline generation worker for the fixed Cale action set."""

import argparse
import fcntl
import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from experiments.cale import full, packed_runtime, preflight, wsp_harness, wsp_plan


class DecimalAnswer:
    """After reasoning, allow decimal tokens then EOS on arithmetic rows only. No answer keys."""

    def __init__(self, tok, mask, device, stop):
        self.math = torch.tensor(mask, device=device)
        self.close = tok.encode("</think>", add_special_tokens=False)
        self.nl = tok.encode("\n\n", add_special_tokens=False)
        if len(self.close) != 1 or len(self.nl) != 1:
            raise ValueError("unexpected special tokens")
        self.ids = torch.tensor(
            sorted(
                {
                    n
                    for piece, n in tok.get_vocab().items()
                    if piece.isascii() and piece.isdigit()
                }
            ),
            device=device,
        )
        if self.ids.numel() != 10:
            raise ValueError("need exactly ten single-digit tokens")
        self.stop = stop
        self.stage = torch.zeros(len(mask), device=device, dtype=torch.long)

    def __call__(self, input_ids, scores):
        last = input_ids[:, -1]
        self.stage = torch.where(
            (last == self.close[0]) & self.math, 1, self.stage + (self.stage > 0)
        )
        # Stage 1 emits a separator. Stage 2 starts an unsigned integer.
        keep = scores.index_select(1, self.ids)
        # All remainder tasks in this protocol use divisors below 100.
        # End the integer on a delimiter or after two single-digit tokens.
        finish = (self.stage >= 4) | (
            (self.stage >= 3) & (scores.amax(dim=1) > keep.amax(dim=1))
        )
        scores.masked_fill_((self.stage > 0)[:, None], -torch.inf)
        scores[:, self.ids] = torch.where(
            (self.stage >= 2)[:, None], keep, scores[:, self.ids]
        )
        scores.masked_fill_(finish[:, None], -torch.inf)
        scores[:, self.stop] = torch.where(finish, 0.0, scores[:, self.stop])
        scores[:, self.nl[0]] = torch.where(self.stage == 1, 0.0, scores[:, self.nl[0]])
        return scores


def prompt(tok, row, mode):
    off = mode == "off" or (mode == "brief" and row["split"] != "math")
    if off:
        return tok.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            reasoning_effort="off",
            return_dict=False,
        ), True
    return preflight.encode(tok, row["prompt"]), False


def stop_tokens(model):
    eos = model.generation_config.eos_token_id
    return [eos] if isinstance(eos, int) else eos


def reply(tok, generated, stops, off):
    n = next((i for i, v in enumerate(generated) if v in stops), len(generated))
    text = tok.decode(generated[:n], skip_special_tokens=False)
    if n == len(generated):
        return "", n, "limit"
    if not off:
        _, sep, text = text.rpartition("</think>")
        if not sep:
            return "", n, "empty"
    return text.strip(), n, ("ok" if text.strip() else "empty")


class Worker:
    decoder = DecimalAnswer

    def __init__(self, path, packed):
        plan = preflight.read(path / "plan.json")
        if plan["snapshot"] != wsp_plan.digest(
            preflight.read(packed / "packed.json")
        ) or wsp_plan.digest(plan["rules"]) != wsp_plan.digest(wsp_plan.RULES):
            raise ValueError("wrong study")
        self.root = path
        self.ledger = wsp_harness.PassBook(
            path / "budget.json", wsp_plan.digest(plan), wsp_plan.BUDGET
        )
        if torch.cuda.device_count() != 3:
            raise RuntimeError("three visible GPUs required")
        for i in range(3):
            free, total = torch.cuda.mem_get_info(i)
            if free < 13.45 * 2**30:
                raise RuntimeError("insufficient headroom")
            torch.cuda.set_per_process_memory_fraction(12.65 * 2**30 / total, i)
        self.tok = preflight.check_tokenizer(packed)
        self.model = packed_runtime.load(packed, fast=True)
        self.layers = [l.mlp.experts for l in self.model.model.language_model.layers]
        self.device = self.model.get_input_embeddings().weight.device
        self.stops = stop_tokens(self.model)
        self.identity = plan["snapshot"]

    def reserve(self, phase, operation, items):
        self.ledger.reserve(phase, operation, items)

    def generate(self, rows, mode="normal", limit=512):
        if (
            mode not in ("normal", "brief", "off", "contrast")
            or not 0 < limit <= 512
            or not 0 < len(rows) <= 20
        ):
            raise ValueError("invalid batch")
        enc = [prompt(self.tok, r, mode) for r in rows]
        length = max(len(x) for x, _ in enc)
        pad = self.model.generation_config.pad_token_id
        ids = torch.tensor(
            [[pad] * (length - len(x)) + x for x, _ in enc], device=self.device
        )
        attention = torch.tensor(
            [[0] * (length - len(x)) + [1] * len(x) for x, _ in enc], device=self.device
        )
        processors = []
        if mode in ("brief", "contrast") and any(q["split"] == "math" for q in rows):
            processors = [
                self.decoder(
                    self.tok,
                    [q["split"] == "math" for q in rows],
                    self.device,
                    self.stops[0],
                )
            ]
        t = time.monotonic()
        seq = self.model.generate(
            input_ids=ids,
            attention_mask=attention,
            logits_processor=processors,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            max_new_tokens=limit,
            return_dict_in_generate=False,
        )
        samples = seq[:, length:].tolist()
        elapsed = time.monotonic() - t
        out = []
        for row, gen, (_, off) in zip(rows, samples, enc, strict=True):
            answer, n, status = reply(self.tok, gen, self.stops, off)
            out.append(
                {"id": row["id"], "answer": answer, "status": status, "tokens": n}
            )
        return (
            out,
            elapsed,
            [g[: r["tokens"]] for r, g in zip(out, samples, strict=True)],
        )

    def run(self, phase, label, rows, mode="normal", version="base", keep_trace=False):
        folder = self.root / phase
        folder.mkdir(exist_ok=True)
        target = folder / (label + ".json")
        key = wsp_plan.digest([self.identity, phase, label, rows, mode, version])
        if target.exists():
            data = preflight.read(target)
            if data["key"] != key:
                raise ValueError("wrong cached generation")
        else:
            self.reserve(phase, label, len(rows))
            safe = [
                {"id": q["id"], "split": q["split"], "prompt": q["prompt"]}
                for q in rows
            ]
            out, elapsed, samples = self.generate(safe, mode)
            data = {
                "key": key,
                "mode": mode,
                "version": version,
                "records": out,
                "seconds": elapsed,
            }
            if keep_trace:
                data["samples"] = samples
            full.dump(target, data)
        scores = wsp_plan.score(data["records"], rows)
        print(
            phase,
            label,
            mode,
            wsp_plan.totals(scores),
            round(data["seconds"], 2),
            flush=True,
        )
        return data, scores


@contextmanager
def lock(folder):
    with (folder / "worker.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@torch.inference_mode()
def main():
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("packed", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("action", choices=["freeze", "observe", "search", "guard", "all"])
    args = p.parse_args()
    if args.action == "freeze":
        print("PLAN", wsp_plan.freeze(args.root, args.packed))
        return
    with lock(args.root):
        w = Worker(args.root, args.packed)
        if args.action in ("observe", "all"):
            rows = wsp_plan.panel(args.root, "practice")
            w.run("observe", "natural", rows, keep_trace=True)
            w.run("observe", "short", rows, "contrast", keep_trace=True)
            from experiments.cale import wsp_trace

            wsp_trace.observe(w, rows)
        if args.action in ("search", "all"):
            from experiments.cale import wsp_search

            wsp_search.search(w)
        if args.action in ("guard", "all"):
            from experiments.cale import wsp_guard

            wsp_guard.evaluate(w)


if __name__ == "__main__":
    main()
