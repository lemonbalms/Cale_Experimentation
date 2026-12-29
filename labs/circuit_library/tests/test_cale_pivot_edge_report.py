from experiments.cale import pivot_edge_report as r


def test_counterfactual_rerun_matches_the_full_edges_and_transition_counts():
    s = r.p.ROOT
    report = r.p.preflight.read(s / "pivot-edge.json")
    assert report == r.main()
    shards = [r.p.preflight.read(s / "pivot-265" / f"edge-{j}.json") for j in range(3)]
    for i, key in enumerate(r.p.GROUPS):
        n = {tag: [0, 0] for tag in r.p.TAGS}
        both = {k: [0, 0] for k in r.p.ROUTES}
        for shard in shards:
            for j in range(i * 32, (i + 1) * 32):
                rec = shard["scores"][j]
                for t in (0, 1):
                    wanted = ord(shard["words"][j][3 * (1 - t)]) - 33
                    ok = {}
                    for a, tag in enumerate(r.p.TAGS):
                        v, w = rec["values"][2 * a + t]
                        ok[tag] = v > w and rec["top"][2 * a + t][0] == wanted
                        n[tag][t] += ok[tag]
                    assert (
                        ok["post27"] == ok["add.all"]
                        and ok["post19"] == ok["block.all"]
                    )
                    for name in r.p.ROUTES:
                        both[name][t] += int(
                            ok["post27"]
                            and not ok["post19"]
                            and ok["add." + name]
                            and not ok["block." + name]
                        )
        data = report["cohorts"][key]
        assert len(data["tests"]) == 124
        assert n == {k: v["other"] for k, v in data["results"].items()}
        assert both == {
            k: v["both_contrasts_on_same_item"] for k, v in data["transitions"].items()
        }
