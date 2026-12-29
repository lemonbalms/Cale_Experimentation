"""Check raw vocabulary ranks and paired chains without using the primary scorer."""

from experiments.cale import pivot_readout as r


def test_strict_path_reconstruction():
    report = r.preflight.read(r.p.ROOT / "pivot-path.json")
    raw = [
        r.preflight.read(r.p.ROOT / "pivot-257" / f"path-{j}.json") for j in range(3)
    ]
    for g, part in enumerate(r.g.p.GROUPS):
        summary = report["results"][part]
        counts = {t: [0, 0] for t in r.p.ARMS}
        joint = [0, 0, 0]
        for shard in raw:
            for j in range(g * 32, (g + 1) * 32):
                first, *_, last = shard["items"][j]
                correct = [ord(v) - 33 for v in (first, last)]
                hits = [True, True]
                for t in r.p.ARMS:
                    z = shard["scores"][t][j]
                    for i in range(2):
                        a, b = z["values"][2 + i]
                        top = z["top"][2 + i][0]
                        counts[t][i] += int(a > b and top == correct[1 - i])
                        if t in ("clean", "hold", "prefix", "post", "send"):
                            target = i if t in ("clean", "hold") else 1 - i
                            hits[i] &= a > b and top == correct[target]
                joint[0] += hits[0]
                joint[1] += hits[1]
                joint[2] += all(hits)
        assert counts == {t: z["other"] for t, z in summary["ko"].items()}
        assert summary["descriptive_joint"]["hold"] == {
            "sides": joint[:2],
            "both": joint[2],
        }
        assert r.p.verdict(summary["tests"]) == summary["verdict"]
    assert report == r.main()
