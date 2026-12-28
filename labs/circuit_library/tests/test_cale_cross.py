"""Tests of the cross-domain design, small binary library and per-expert controls."""

import csv
import io
import itertools
import re
from collections import Counter

import numpy as np
import pytest

from experiments.cale import allocation, cross_audit, heldout, protocol
from experiments.cale import cross_domain as cross
from experiments.cale import cross_masks as masks


def test_all_panels_are_disjoint_balanced_and_have_correct_golds():
    prev = itertools.chain(protocol.items(), heldout.tasks(), allocation.tasks())
    used = {r["prompt"].split("?")[0] for r in prev}
    manifest = cross.plan()
    rows = manifest["tasks"] + manifest["observations"]
    prompts = {r["prompt"].split("?")[0] for r in rows}
    assert not used & prompts and len(prompts) == len({r["id"] for r in rows}) == 60
    for r in rows:
        if r["split"] == "math":
            a, b, c, m = map(int, re.findall(r"\d+", r["prompt"]))
            assert str(divmod(a * b + c, m)[1]) == r["gold"]
    for domain in masks.DOMAINS:
        group = [r for r in manifest["tasks"] if r["split"] == domain]
        assert len(group) == 20
        assert all(len(set(r["options"])) == 4 for r in group)
        for rot in (0, 1):
            assert Counter(heldout.choice(r, rot)[1] for r in group) == {
                k: 5 for k in range(4)
            }
    pairs = list(cross.observation_pairs(manifest["observations"]))
    assert len(pairs) == 10
    assert all(
        x["series"] == y["series"] and x["split"] != y["split"] for x, y in pairs
    )


def test_cross_grid_has_matched_free_comparisons():
    jobs = dict(masks.jobs())
    assert len(jobs) == 79 and sum(jobs.values()) == 17
    assert masks.TOTALS == {
        "finished": len(jobs),
        "free": sum(jobs.values()) * 40,
        "choice": len(jobs) * 80,
    }
    for cut in masks.CUTS:
        for method in masks.METHODS:
            assert jobs[f"{cut}-{method}-math"] == jobs[f"{cut}-{method}-capital"]
    assert all(g for k, g in jobs.items() if k.startswith("65-"))


def test_item_export_separates_incorrect_and_unmeasured_free_responses():
    task = cross.plan()["tasks"][0]
    items = {
        "baseline": {task["id"]: {"both": True, "content": False}},
        "75-blend": {task["id"]: {"both": False}},
    }
    buf = io.StringIO()
    cross_audit.write_items(buf, [task], items)
    rows = list(csv.DictReader(io.StringIO(buf.getvalue().removeprefix("\ufeff"))))
    assert [row["condition"] for row in rows] == list(items)
    assert [row["content"] for row in rows] == ["0", ""]
    assert [row["both"] for row in rows] == ["1", "0"]
    assert all(r["gold"] == task["gold"] and r["question"].endswith("?") for r in rows)


def test_non_byte_aligned_round_trip_rejects_corruption():
    x = np.array([[[True, False, True, False, True, True]]])
    assert np.array_equal(masks.unpack(masks.packed(x), x.shape), x)
    with pytest.raises(ValueError, match="padding"):
        masks.unpack(b"\xff", x.shape)
    with pytest.raises(ValueError, match="size"):
        masks.unpack(b"", x.shape)


def test_blend_retains_intersection_then_equal_unique_high_ranks():
    math = np.array([[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]])
    other = np.array([[[0, 1, 2, 6, 5, 3, 4, 7, 8, 9]]])
    assert np.array_equal(
        np.flatnonzero(masks.combine(math, other, 50)), [0, 1, 2, 3, 5]
    )
    assert np.array_equal(masks.combine(math, math, 50), masks.selected(math, 50))


def test_matched_masks_replay_all_seeds_and_detect_tampering(tmp_path, monkeypatch):
    shape = (2, 5, 16)
    monkeypatch.setattr(protocol, "SHAPE", shape)
    rng = np.random.default_rng(2)
    folder = tmp_path / "scores"
    folder.mkdir()
    for s in masks.SOURCES:
        for d in masks.DOMAINS:
            np.save(folder / f"{s}-{d}.npy", rng.random(shape, dtype=np.float32))
    lib = masks.measure(tmp_path)
    assert len(lib) == 78 and lib == masks.measure(tmp_path, verify=True)
    from experiments.cale import circuit_library, full, preflight

    target = tmp_path / circuit_library.FILENAME
    full.dump(tmp_path / "plan.json", {"revision": preflight.REVISION})
    full.dump(tmp_path / "library.json", {"masks": lib})
    circuit_library.pack(tmp_path, target)
    archived = circuit_library.Library(target)
    with pytest.raises(KeyError):
        archived.load("unknown")
    with pytest.raises(FileExistsError):
        circuit_library.pack(tmp_path, target)
    for name in ("65-a-math", "65-a-capital", "55-blend", "65-a-math"):
        assert np.array_equal(
            archived.load(name), masks.read_mask(tmp_path, name, lib[name])
        )
    full.dump(tmp_path / "plan.json", {"revision": "other"})
    with pytest.raises(ValueError, match="different evaluation"):
        circuit_library.verify(target, tmp_path)
    for cut in masks.CUTS:
        for d in masks.DOMAINS:
            name = f"{cut}-a-{d}"
            a = masks.read_mask(tmp_path, name, lib[name])
            for seed in masks.SEEDS:
                key = f"{cut}-expert-{seed}-{d}"
                b = masks.read_mask(tmp_path, key, lib[key])
                assert np.array_equal(a.sum(axis=2), b.sum(axis=2))
        left, right = [
            masks.read_mask(tmp_path, k, lib[k])
            for k in (f"{cut}-a-math", f"{cut}-a-capital")
        ]
        key = f"{cut}-blend"
        mid = masks.read_mask(tmp_path, key, lib[key])
        assert mid.sum() == left.sum()
        assert not np.any((left & right) & ~mid)
        assert not np.any(mid & ~(left | right))
    file = tmp_path / "masks" / "65-a-math.bits"
    file.write_bytes(b"broken")
    with pytest.raises(ValueError, match="hash"):
        masks.measure(tmp_path, verify=True)


def test_averages_are_reproducible_and_prefix_budgets_match(tmp_path, monkeypatch):
    from experiments.cale import full

    shape = (2, 3, 4)
    monkeypatch.setattr(protocol, "SHAPE", shape)
    folder = tmp_path / "scores"
    folder.mkdir()
    rows = cross.plan()["observations"]
    traces = {}
    for row in rows:
        n = 20 if row["split"] == "math" else 5
        rid = row["id"]
        traces[rid] = {"tokens": n, "eos": True}
        np.save(folder / (rid + ".npy"), np.ones(shape, np.float32) * n)
        if row["series"] == "a":
            traces[rid]["prefix"] = 5
            np.save(folder / ("equal-" + rid + ".npy"), np.ones(shape, np.float32) * 5)
    full.dump(tmp_path / "traces.json", traces)
    assert cross.average(tmp_path, rows) == cross.average(tmp_path, rows, verify=True)
    traces["a-math-01"]["prefix"] = 6
    full.dump(tmp_path / "traces.json", traces)
    with pytest.raises(ValueError, match="prefix"):
        cross.average(tmp_path, rows, verify=True)


def test_both_transfer_directions_use_own_minus_other():
    groups = {"math": ["x", "y"], "capital": ["z"]}

    def values(hit):
        return {
            k: {"content": k in hit, "both": k in hit, "strict": False, "limit": False}
            for k in "xyz"
        }

    data = {"65-a-math": values("xy"), "65-a-capital": values("z")}
    pair = cross_audit.transfers(data, groups)["65-a"]
    assert pair["math"]["content"]["net"] == 2
    assert pair["math"]["content"]["two_sided_p"] == 0.5
    assert pair["capital"]["content"]["net"] == 1
    assert pair["math"]["limit"]["two_sided_p"] == 1
    assert cross_audit.transfers({"65-a-math": data["65-a-math"]}, groups) == {}


def test_budget_overlap_distinguishes_identities_from_counts():
    x = np.array([[[True, False], [True, False]]])
    y = ~x
    stats = cross_audit.overlap(x, y)
    assert stats["shared_budget"] == 1 and stats["share"] == 0
    assert stats["experts_in_both"] == 2
    assert cross_audit.overlap(x, x)["jaccard"] == 1
    with pytest.raises(ValueError, match="unmatched"):
        cross_audit.overlap(x, np.ones_like(y))
