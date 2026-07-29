"""Verify the frozen-artifact bundle against checksums/frozen_artifacts.csv.

Validates, for every row in checksums/frozen_artifacts.csv:
  - the file exists;
  - its SHA-256 matches exactly;
  - its byte size matches exactly;
  - no path is listed more than once.

Both Role A (required scientific runtime inputs) and Role B (authoritative
frozen checkpoints) are validated by this release-level entry point. See
REPRODUCIBILITY.md for the distinction between the two roles.
"""
from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = REPO_ROOT / "checksums" / "frozen_artifacts.csv"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest() -> list[dict]:
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify(rows: list[dict]) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    seen_paths: set[str] = set()

    for row in rows:
        rel_path = row["path"]
        if rel_path in seen_paths:
            errors.append(f"DUPLICATE PATH in manifest: {rel_path}")
            continue
        seen_paths.add(rel_path)

        full_path = REPO_ROOT / rel_path
        if not full_path.exists():
            errors.append(f"MISSING FILE: {rel_path}")
            continue

        actual_size = full_path.stat().st_size
        expected_size = int(row["byte_size"])
        if actual_size != expected_size:
            errors.append(
                f"SIZE MISMATCH: {rel_path} (expected {expected_size}, got {actual_size})"
            )

        actual_hash = sha256_of(full_path)
        expected_hash = row["sha256"]
        if actual_hash != expected_hash:
            errors.append(
                f"SHA-256 MISMATCH: {rel_path}\n"
                f"    expected: {expected_hash}\n"
                f"    actual:   {actual_hash}"
            )

    role_a = [r for r in rows if r["artifact_role"].startswith("A")]
    role_b = [r for r in rows if r["artifact_role"].startswith("B")]
    return errors, [f"Role A (required runtime inputs): {len(role_a)} files",
                     f"Role B (authoritative frozen checkpoints): {len(role_b)} files"]


def main() -> int:
    if not MANIFEST.exists():
        print(f"FATAL: manifest not found at {MANIFEST}")
        return 1

    rows = load_manifest()
    print(f"Checking {len(rows)} frozen artifacts listed in {MANIFEST.relative_to(REPO_ROOT)} ...")

    errors, summary = verify(rows)

    for line in summary:
        print(f"  {line}")

    # The stored proximity graph carries an explicit checksum requirement
    # (REPRODUCIBILITY.md) even though it is classified Role B: exact
    # reproduction of the released planning-unit tables depends on it.
    graph_rows = [r for r in rows if r["path"] == "data/processed/zambia_graph_edges.csv"]
    if not graph_rows:
        errors.append("FATAL: data/processed/zambia_graph_edges.csv is not present in the manifest at all")

    if errors:
        print("\nCHECKSUM VERIFICATION: FAIL")
        for err in errors:
            print(f"  - {err}")
        return 1

    print("\nCHECKSUM VERIFICATION: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
