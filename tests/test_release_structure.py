from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_FILES = [
    "README.md",
    "REPRODUCIBILITY.md",
    "DATA_LICENSE.md",
    "CITATION.cff",
    "CHANGELOG.md",
    "requirements.txt",
    "requirements-dev.txt",
    "requirements-training.txt",
    ".gitignore",
    ".gitattributes",
    "data/README.md",
    "data/source_attribution.md",
    "scripts/reproduce_paper_results.py",
    "scripts/validate_release.py",
    "scripts/verify_checksums.py",
    "checksums/frozen_artifacts.csv",
    "results/reproduced/README.md",
]

REQUIRED_DIRS = [
    "data/processed",
    "data/external/natural_earth",
    "src/figures",
    "scripts",
    "results/tables",
    "results/figures/paper",
    "results/reproduced",
    "checksums",
    "tests",
]

CANONICAL_FIGURES = [
    "figure1_workflow_zambia_tranching.pdf",
    "fig02_technology_map.pdf",
    "Figure_3_tranching_maps.pdf",
    "Figure_4_spatial_contiguity_distribution.pdf",
    "fig05_supply_curves.pdf",
    "fig08_planning_units_map.pdf",
    "fig09_planning_unit_supply_curve.pdf",
    "fig10_local_planning_examples.pdf",
    "fig11_non_grid_planning_examples.pdf",
    "fig06_vgae_tranche_profiles.pdf",
    "fig07_k_sensitivity.pdf",
]


def test_required_files_present():
    missing = [f for f in REQUIRED_FILES if not (REPO_ROOT / f).is_file()]
    assert not missing, f"Missing required release files: {missing}"


def test_required_directories_present():
    missing = [d for d in REQUIRED_DIRS if not (REPO_ROOT / d).is_dir()]
    assert not missing, f"Missing required release directories: {missing}"


def test_canonical_reference_figures_present():
    missing = [f for f in CANONICAL_FIGURES
               if not (REPO_ROOT / "results" / "figures" / "paper" / f).is_file()]
    assert not missing, f"Missing canonical reference figures: {missing}"
    all_pdfs = sorted((REPO_ROOT / "results" / "figures" / "paper").glob("*.pdf"))
    assert len(all_pdfs) == 11, (
        f"Expected exactly 11 canonical reference figures, found {len(all_pdfs)}: "
        f"{[p.name for p in all_pdfs]}"
    )


def test_src_packages_importable():
    assert (REPO_ROOT / "src" / "__init__.py").exists()
    assert (REPO_ROOT / "src" / "figures" / "__init__.py").exists()
