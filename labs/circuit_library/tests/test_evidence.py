import hashlib

import pytest

from experiments.cale import preflight, verify_public, verify_snapshot


def test_published_evidence_reconciles():
    verify_public.verify()


@pytest.mark.parametrize("change", ["digest", "payload", "scores"])
def test_packed_audit_rejects_changed_evidence(change):
    root = verify_public.EVIDENCE
    study = preflight.read(root / "physical-audit.json")
    if change == "digest":
        study["exact"]["outputs"]["choice.json"] = "bad"
    elif change == "payload":
        study["packed_bytes"] += 1
    else:
        study["direct"]["cases"]["math"]["content"] -= 1
    with pytest.raises(ValueError):
        verify_public.verify_packed(study, preflight.read(root / "cross-audit.json"))


def test_duplicate_item_is_rejected(tmp_path):
    path = tmp_path / "items.csv"
    root = verify_public.EVIDENCE
    rows = (root / "cross-items.csv").read_text().splitlines()
    path.write_text("\n".join([rows[0], rows[1], rows[1]]))
    with pytest.raises(ValueError, match="duplicate"):
        verify_public.verify_items(path, preflight.read(root / "cross-audit.json"))


@pytest.mark.parametrize("large", [True, False])
def test_snapshot_checks_content_before_loading(tmp_path, large):
    (tmp_path / "test").write_bytes(b"abc")
    entry = {"rfilename": "test", "size": 3}
    if large:
        entry["sha256"] = hashlib.sha256(b"abc").hexdigest()
    else:
        entry["blobId"] = hashlib.sha1(
            b"blob 3\0abc", usedforsecurity=False
        ).hexdigest()
    verify_snapshot.check_file(tmp_path, entry)
    (tmp_path / "test").write_bytes(b"xyz")
    with pytest.raises(ValueError, match="checksum"):
        verify_snapshot.check_file(tmp_path, entry)
