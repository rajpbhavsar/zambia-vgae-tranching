import hashlib
import py_compile
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

MEDIABOX_RE = re.compile(rb"/MediaBox\s*\[\s*([\d.+-]+)\s+([\d.+-]+)\s+([\d.+-]+)\s+([\d.+-]+)\s*\]")


def _pdf_page_size_pt(pdf_path: Path) -> tuple[float, float]:
    """Lightweight PDF page-size extractor (first /MediaBox found), avoiding
    a PyMuPDF/pypdf dependency in the public requirements just for this
    check. Sufficient for single-page matplotlib-generated PDFs."""
    data = pdf_path.read_bytes()
    match = MEDIABOX_RE.search(data)
    assert match, f"No /MediaBox found in {pdf_path}"
    x0, y0, x1, y1 = (float(v) for v in match.groups())
    return (x1 - x0, y1 - y0)


def test_all_public_python_files_compile():
    failures = []
    for py_file in REPO_ROOT.rglob("*.py"):
        if ".git" in py_file.parts:
            continue
        try:
            py_compile.compile(str(py_file), doraise=True)
        except py_compile.PyCompileError as exc:
            failures.append(f"{py_file.relative_to(REPO_ROOT)}: {exc}")
    assert not failures, "Compile failures:\n" + "\n".join(failures)


def test_verify_checksums_cli_runs_from_repo_root():
    result = subprocess.run(
        [sys.executable, "scripts/verify_checksums.py"],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_cartopy_importable():
    """Cartopy is a mandatory dependency in the exact-reproduction
    environment (requirements.txt), required for Figure 2's Zambia boundary
    outline. Exact reproduction must not silently omit the boundary if it is
    missing -- see test_figure2_boundary_renders_without_skip_message."""
    import cartopy  # noqa: F401


@pytest.fixture(scope="module")
def reproduction_run():
    """Runs scripts/reproduce_paper_results.py exactly once and shares the
    result across every test in this module that needs it, rather than each
    re-running the full ~10-figure subprocess pipeline independently."""
    reference = REPO_ROOT / "results" / "figures" / "paper" / "fig02_technology_map.pdf"
    reference_hash_before = hashlib.sha256(reference.read_bytes()).hexdigest()

    result = subprocess.run(
        [sys.executable, "scripts/reproduce_paper_results.py"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=600,
    )

    reference_hash_after = hashlib.sha256(reference.read_bytes()).hexdigest()
    return result, reference_hash_before, reference_hash_after


def test_exact_reproduction_runs_end_to_end(reproduction_run):
    result, reference_hash_before, reference_hash_after = reproduction_run
    assert result.returncode == 0, result.stdout + result.stderr

    fig_dir = REPO_ROOT / "results" / "reproduced" / "figures"
    pdfs = sorted(p.name for p in fig_dir.glob("*.pdf"))
    assert len(pdfs) == 10, f"Expected exactly 10 canonical regenerated PDFs, found {len(pdfs)}: {pdfs}"
    for pdf in fig_dir.glob("*.pdf"):
        assert pdf.stat().st_size > 0, f"Empty regenerated figure: {pdf}"

    assert reference_hash_after == reference_hash_before, (
        "Frozen reference results/figures/paper/fig02_technology_map.pdf was modified by reproduction"
    )


def test_figure2_boundary_renders_without_skip_message(reproduction_run):
    """Exact reproduction (scripts/reproduce_paper_results.py, which sets
    ZAMBIA_TRANCHING_FIGURES_DIR) must render the Zambia boundary on Figure 2
    and must not silently degrade: cartopy/boundary-rendering failures raise
    instead of printing 'Boundary plotting skipped' (see
    src/figures/fig02_technology_map.py, plot_zambia_boundary)."""
    result, _, _ = reproduction_run
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Boundary plotting skipped" not in result.stdout + result.stderr, (
        "Figure 2 boundary rendering was silently skipped during exact release reproduction"
    )


def test_figure2_creates_only_canonical_output():
    fig_dir = REPO_ROOT / "results" / "reproduced" / "figures"
    pdfs = sorted(p.name for p in fig_dir.glob("fig02_technology_map.*") if p.suffix in (".pdf", ".png"))
    assert set(pdfs) <= {"fig02_technology_map.pdf", "fig02_technology_map.png"}
    assert "fig02_technology_map.pdf" in pdfs, "Canonical fig02_technology_map.pdf was not produced"


def test_no_figure2_alias_output_under_reproduced():
    """Exact reproduction must write only the canonical fig02_technology_map
    output, not the older Figure_2_zambia_settlement_technology_map.* alias
    (a development-only convenience name, not part of the 11-item canonical
    release figure set)."""
    fig_dir = REPO_ROOT / "results" / "reproduced" / "figures"
    offenders = [
        p.name for p in fig_dir.glob("Figure_2_zambia_settlement_technology_map.*")
    ]
    assert not offenders, f"Obsolete Figure 2 alias present under results/reproduced/: {offenders}"


def test_figure3_is_landscape_and_matches_reference_page_size():
    """Figure 3 must reproduce the published paper's landscape 2x2 layout
    (panels (a)/(b) upper row, (c) lower-left, shared legend lower-right),
    not the earlier release script's portrait 3-row regression. Compared
    against the frozen reference page size within a tolerance that allows
    for the layout having been reconstructed (the original generating
    script for this exact frozen PDF was not recovered -- see
    REPRODUCIBILITY.md) rather than being byte-identical to it."""
    reproduced = REPO_ROOT / "results" / "reproduced" / "figures" / "Figure_3_tranching_maps.pdf"
    reference = REPO_ROOT / "results" / "figures" / "paper" / "Figure_3_tranching_maps.pdf"
    assert reproduced.exists(), "Figure 3 was not regenerated"

    repro_w, repro_h = _pdf_page_size_pt(reproduced)
    ref_w, ref_h = _pdf_page_size_pt(reference)

    assert repro_w > repro_h, f"Figure 3 must be landscape, got {repro_w:.1f} x {repro_h:.1f} pt"
    assert ref_w > ref_h, "Frozen reference Figure 3 is expected to be landscape"

    # +/-5% tolerance on each dimension: layout was reconstructed to match
    # the published figure's panel arrangement, not recovered byte-for-byte.
    tol = 0.05
    assert abs(repro_w - ref_w) / ref_w <= tol, (
        f"Figure 3 width {repro_w:.1f}pt differs from reference {ref_w:.1f}pt by more than {tol:.0%}"
    )
    assert abs(repro_h - ref_h) / ref_h <= tol, (
        f"Figure 3 height {repro_h:.1f}pt differs from reference {ref_h:.1f}pt by more than {tol:.0%}"
    )


def test_exactly_one_figure3_output_and_reference_untouched():
    fig_dir = REPO_ROOT / "results" / "reproduced" / "figures"
    reproduced_pdfs = list(fig_dir.glob("Figure_3_tranching_maps.pdf"))
    assert len(reproduced_pdfs) == 1, f"Expected exactly one reproduced Figure 3 PDF, found {len(reproduced_pdfs)}"

    reference = REPO_ROOT / "results" / "figures" / "paper" / "Figure_3_tranching_maps.pdf"
    assert reference.exists(), "Frozen reference Figure 3 is missing"
    # The frozen reference's checksum is independently verified against
    # checksums/frozen_artifacts.csv by test_frozen_artifacts.py; this test
    # only confirms reproduction writes to a different path entirely.
    assert reproduced_pdfs[0].resolve() != reference.resolve()


def test_no_development_repository_dependency():
    """No source file references the sibling development repository by name."""
    self_path = Path(__file__).resolve()
    dev_repo_name = "-".join(["zambia", "vgae", "osemosys"])
    offenders = []
    for py_file in REPO_ROOT.rglob("*.py"):
        if ".git" in py_file.parts or py_file.resolve() == self_path:
            continue
        text = py_file.read_text(encoding="utf-8", errors="ignore")
        if dev_repo_name in text:
            offenders.append(str(py_file.relative_to(REPO_ROOT)))
    assert not offenders, f"Development-repository references found in: {offenders}"
