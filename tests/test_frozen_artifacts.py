import verify_checksums


def test_frozen_artifact_manifest_loads():
    rows = verify_checksums.load_manifest()
    assert len(rows) == 42, f"Expected 42 frozen-artifact rows, found {len(rows)}"


def test_frozen_artifacts_checksum_verification_passes():
    rows = verify_checksums.load_manifest()
    errors, _summary = verify_checksums.verify(rows)
    assert not errors, "Frozen-artifact checksum verification failed:\n" + "\n".join(errors)


def test_no_duplicate_paths_in_manifest():
    rows = verify_checksums.load_manifest()
    paths = [r["path"] for r in rows]
    assert len(paths) == len(set(paths)), "Duplicate paths found in checksums/frozen_artifacts.csv"


def test_role_a_and_role_b_both_present():
    rows = verify_checksums.load_manifest()
    roles = {r["artifact_role"][0] for r in rows}
    assert roles == {"A", "B"}, f"Expected only Role A and Role B artifacts, found roles: {roles}"


def test_stored_graph_present_in_manifest():
    rows = verify_checksums.load_manifest()
    paths = {r["path"] for r in rows}
    assert "data/processed/zambia_graph_edges.csv" in paths
