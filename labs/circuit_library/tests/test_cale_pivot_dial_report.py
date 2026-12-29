from experiments.cale import pivot_dial_report as r


def test_every_direction_and_forced_answer_is_recounted():
    s = r.p.ROOT
    report = r.p.preflight.read(s / "pivot-dial.json")
    assert report == r.main()
    objs = [r.p.preflight.read(s / "pivot-263" / f"dial-{j}.json") for j in range(3)]
    for k, group in enumerate(r.p.GROUPS):
        for f, key in enumerate(("side", "order")):
            result = report["cohorts"][group][key]
            n = {t: [0, 0] for t in r.p.TAGS}
            opposite = {t: [0, 0] for t in r.p.TAGS}
            joint = [0, 0, 0]
            for obj in objs:
                for j in range(k * 32, k * 32 + 32):
                    rec = obj["scores"][j]
                    letters = [ord(x) - 33 for x in obj["words"][j][::3]]
                    targets = {
                        "clean": (0, 1),
                        "mirror": (1, 0),
                        "post27": (1, 0),
                        "first": (0, 0),
                        "last": (1, 1),
                    }
                    hits = [True, True]
                    for i, t in enumerate(r.p.TAGS):
                        for u in range(2):
                            a = i * 4 + 2 * f + u
                            best = rec["top"][a][0]
                            v, w = rec["values"][a]
                            n[t][u] += int(best == letters[u] and v > w)
                            opposite[t][u] += int(best == letters[1 - u] and v > w)
                            if t in targets:
                                hits[u] &= bool(
                                    v > w and best == letters[targets[t][u]]
                                )
                    joint[0] += hits[0]
                    joint[1] += hits[1]
                    joint[2] += all(hits)
            assert len(result["tests"]) == 64
            assert result["joint"] == {"directions": joint[:2], "both": joint[2]}
            for name, row in result["results"].items():
                assert n[name] == row["native"] and opposite[name] == row["other"]
