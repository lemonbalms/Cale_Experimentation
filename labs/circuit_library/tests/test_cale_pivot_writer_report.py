from experiments.cale import pivot_writer_report as r


def test_counts_for_both_requested_targets_and_reversal_controls():
    root = r.p.ROOT
    data = r.p.preflight.read(root / "pivot-writer.json")
    assert data == r.main()
    raw = [
        r.p.preflight.read(root / "pivot-267" / f"writer-{k}.json") for k in range(3)
    ]
    for g, key in enumerate(r.p.GROUPS):
        out = data["cohorts"][key]
        assert len(out["tests"]) == 86
        arm = {
            op: {k: [0, 0] for k in ("switch", "keep", "restore")}
            for op in r.p.OPERATIONS
        }
        for obj in raw:
            for j in range(g * 32, (g + 1) * 32):
                z = obj["scores"][j]
                ends = [ord(x) - 33 for x in obj["words"][j][::3]]
                for i, t in enumerate(r.p.TAGS[4:], 4):
                    name, op = t.split(".")
                    wanted = 0 if name == "first" else 1
                    for u in (0, 1):
                        best = z["top"][i * 2 + u][0]
                        a, b = z["values"][i * 2 + u]
                        arm[op]["switch" if wanted != u else "keep"][u] += int(
                            a > b and best == ends[wanted]
                        )
                        if wanted != u:
                            arm[op]["restore"][u] += int(a > b and best == ends[u])
        for t, answer in arm.items():
            for k, v in answer.items():
                assert out["directed"][t][k] == v
