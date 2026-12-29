"""Partition the selected H31 output by token position before projection."""

from contextlib import contextmanager
from functools import partial

import torch

from experiments.cale import causal_bundle_gpu as patch
from experiments.cale import causal_headsite as p
from experiments.cale.causal_stats import check

base = patch.base


def verify_tokens(pieces, options):
    check(len(pieces) == 24 and len(options) == 4, "option count")
    for i, option in enumerate(options):
        letter, bracket, space, tens, ones, separator = pieces[i * 6 : i * 6 + 6]
        check(
            letter.strip() == "ABCD"[i]
            and bracket == ")"
            and space == " "
            and [tens, ones] == list(option)
            and separator == ("\n" if i == 3 else " "),
            "offset labels",
        )


def batches(rows, lm, tok, phase):
    rows, blocks = base.layout.batches(rows, lm, tok, phase)
    for j, b in enumerate(blocks):
        for n, edges in enumerate(b["audit"]["offsets"]):
            z = b["x"][n, edges[3] : edges[4]].tolist()
            verify_tokens([tok.decode([v]) for v in z], rows[4 * j + n]["options"])
    return rows, blocks


def change(z, diag):
    data = patch.scan.split(z.clone(), p.ARMS)
    x, at = base.line.positions(diag, z.device, 3, 24)
    cols = slice(31 * 128, 32 * 128)
    for i, key in enumerate(p.SETS):
        sites = at if key == "whole" else at[:, i::6]
        for orig, donor in (("base", "send"), ("send", "base")):
            patch.write(
                data, x, sites, cols, key, orig, data[donor][x, sites, cols], diag, 71
            )
    for k in ("whole", "parts"):
        replay = data["hold_whole"].clone()
        for i, s in enumerate(p.SITES if k == "parts" else ("whole",)):
            sites = at if k == "whole" else at[:, i::6]
            replay[x, sites, cols] = data["put_" + s][x, sites, cols]
        check(torch.equal(replay, data["send"]), "head recovery")
        data["replay_" + k] = replay
    return torch.cat(list(data.values()))


@contextmanager
def hooks(layer, i, b, *, log):
    if i != 22:
        with patch.scan.intercept(
            layer, i, b, log=log, arms=p.ARMS, head=change, observe=None
        ):
            yield
    else:
        yield


def run(args):
    p.validate(args["out"].parent)
    base.run(args, p, hooks, partial(base.launch, initial=patch.initial), build=batches)


if __name__ == "__main__":
    run(base.line.gpu.link.parser())
