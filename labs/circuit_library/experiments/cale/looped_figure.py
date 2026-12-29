"""Render specific counterfactual examples, checking every displayed cell with the public weights."""

import json
import sys
from pathlib import Path

from experiments.cale import looped_wave as w


def examples(root):
    questions, native = w.test.records(root)
    net = w.edits.m.read(root / "maze.npz")
    rules = {
        "from_start": ["탐색 시작점", "출구에서 탐색", "입구에서 탐색"],
        "reverse_priority": ["동점 우선순위", "아래부터 확인", "위부터 확인"],
        "through_walls": ["벽 통과", "벽에서 멈춤", "벽 통과 허용"],
        "stronger_walls": ["반대 방향 대조", "벽에서 멈춤", "벽 억제 두 배"],
    }
    shifts = json.loads(Path(__file__).with_name("looped-wave.json").read_text())[
        "actual_changes"
    ]
    ix = max(
        shifts,
        key=lambda i: sum(
            a != b
            for a, b in zip(native[i], w.bfs(questions[i], "from_start"), strict=True)
        ),
    )
    if ix != 384 or 0 in shifts:
        raise ValueError("example selection changed")
    data = []
    for title, rule, q, side in [
        ("385번 · 경로가 가장 크게 바뀐 미로", "from_start", questions[ix], 30),
        ("1번 · 경로가 유지된 미로", "from_start", questions[0], 30),
        ("3×3 · 최단 경로가 여러 개일 때", "reverse_priority", "S       G", 3),
        ("3×3 · 최단 경로가 하나일 때", "reverse_priority", "S  ## ##G", 3),
        ("3×3 · 지름길을 막은 벽", "through_walls", "S#G   ###", 3),
        ("3×3 · 같은 벽에 반대 방향 개입", "stronger_walls", "S#G   ###", 3),
    ]:
        k, mat = w.edits.edit(net, rule)
        out = []
        for model, condition in ((net, "base"), (net | {k: mat}, rule), (net, "base")):
            z, _ = w.test.d.solve(model, [q], side)
            if z[0] != w.bfs(q, condition, side):
                raise ValueError("unexpected path")
            out.append(z[0])
        if side == 30 and out[0] != native[ix if q == questions[ix] else 0]:
            raise ValueError("test answer mismatch")
        data.append(
            {
                "title": title,
                "rule": rules[rule],
                "n": w.edits.SIZES[rule],
                "side": side,
                "grid": q,
                "answers": out,
                "key": k,
                "changed": sum(u != v for u, v in zip(*out[:2], strict=True)),
            }
        )
    return data


if __name__ == "__main__":
    payload = json.dumps(
        examples(Path(sys.argv[1])), ensure_ascii=False, separators=(",", ":")
    )
    readout = json.loads(Path(__file__).with_name("looped-loss.json").read_text())
    if (
        readout["weights_sha256"] != w.test.d.m.SHA256
        or readout["dataset_sha256"] != w.test.SOURCE
        or readout["cells"] != 900_000
        or readout["exact_both"] != 1000
    ):
        raise ValueError("unexpected readout report")
    print(
        Path(__file__)
        .with_name("looped_view.html.in")
        .read_text()
        .replace("__EXAMPLES__", payload)
        .replace("__READOUT__", json.dumps(readout, separators=(",", ":"))),
        end="",
    )
