from experiments.cale import pivot_sensitivity as s


def test_all_sixteen_ranks_and_native_gate():
    report = s.preflight.read(s.p.ROOT / "pivot-joint.json")
    assert report == s.main()
    raw = [
        s.preflight.read(s.p.ROOT / "pivot-257" / f"joint-{j}.json") for j in range(3)
    ]
    for part, group in enumerate(s.g.p.GROUPS):
        rows = report["panels"][group]
        for k, tag in enumerate(s.p.TAGS):
            a = [0, 0]
            b = [0, 0]
            for shard in raw:
                for j in range(32 * part, 32 * (part + 1)):
                    first, *_, last = shard["items"][j]
                    pair = [ord(x) - 33 for x in (first, last)]
                    record = shard["scores"][j]
                    for side in (0, 1):
                        pos = k * 2 + side
                        top = record["top"][pos][0]
                        v, w = record["values"][pos]
                        a[side] += int(v > w and top == pair[side])
                        b[side] += int(v > w and top == pair[1 - side])
            assert a == rows["results"][tag]["native"]
            assert b == rows["results"][tag]["other"]
            if tag == "clean":
                assert a == [x["wins"] for x in rows["gate"]["sides"]]
