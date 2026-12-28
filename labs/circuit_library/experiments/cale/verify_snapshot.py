"""Verify a local snapshot against the published revision before running a study."""

import hashlib
from pathlib import Path

from experiments.cale import full, preflight


def check_file(folder, entry):
    path = folder / entry["rfilename"]
    if (
        not path.resolve().is_relative_to(folder.resolve())
        or path.stat().st_size != entry["size"]
    ):
        raise ValueError("invalid snapshot file")
    if "sha256" in entry:
        h = hashlib.sha256()
        expected = entry["sha256"]
    else:
        h = hashlib.sha1(usedforsecurity=False)
        h.update(f"blob {entry['size']}\0".encode())
        expected = entry["blobId"]
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"checksum mismatch for {path.name}")


def verify(root):
    snapshot = root / "models" / "Qwen4-35B-A3B" / preflight.REVISION
    manifest = preflight.read(root / "manifest.json")
    entries = manifest["siblings"]
    if (
        manifest["id"] != preflight.MODEL
        or manifest["sha"] != preflight.REVISION
        or len(entries) != 55
        or len({x["rfilename"] for x in entries}) != 55
        or sum(x["size"] for x in entries) != preflight.TOTAL
    ):
        raise ValueError("different model snapshot")
    logs = root / "logs"
    logs.mkdir(exist_ok=True)
    (logs / "full.ok").unlink(missing_ok=True)
    for e in entries:
        check_file(snapshot, e)
    full.dump(
        logs / "verified.json",
        {
            "revision": preflight.REVISION,
            "files": len(entries),
            "bytes": preflight.TOTAL,
        },
    )
    preflight.verify_files(
        root, snapshot, preflight.read(snapshot / "model.safetensors.index.json")
    )
    preflight.check_tokenizer(snapshot)
    full.atomic(logs / "full.ok", preflight.REVISION + "\n")
    print("PASS offline checkpoint")


if __name__ == "__main__":
    verify(Path.cwd())
