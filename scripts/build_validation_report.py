"""Build results/reproduced/validation/figure_comparison_report.csv,
comparing each regenerated figure (results/reproduced/figures/) against its
canonical reference (results/figures/paper/). This report is generated
locally, is git-ignored, and is assistance only -- it does not replace human
visual review (see human_visual_review column).

Run scripts/reproduce_paper_results.py first so the reproduced figures exist.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DIR = REPO_ROOT / "results" / "figures" / "paper"
REPRODUCED_DIR = REPO_ROOT / "results" / "reproduced" / "figures"
OUT_CSV = REPO_ROOT / "results" / "reproduced" / "validation" / "figure_comparison_report.csv"

# (manuscript_item, reference filename, reproduced filename)
ITEMS = [
    ("Figure 1", "figure1_workflow_zambia_tranching.pdf", None),  # manual asset, not regenerated
    ("Figure 2", "fig02_technology_map.pdf", "fig02_technology_map.pdf"),
    ("Figure 3", "Figure_3_tranching_maps.pdf", "Figure_3_tranching_maps.pdf"),
    ("Figure 4", "Figure_4_spatial_contiguity_distribution.pdf", "Figure_4_spatial_contiguity_distribution.pdf"),
    ("Figure 5", "fig05_supply_curves.pdf", "fig05_supply_curves.pdf"),
    ("Figure 6", "fig08_planning_units_map.pdf", "fig08_planning_units_map.pdf"),
    ("Figure 7", "fig09_planning_unit_supply_curve.pdf", "fig09_planning_unit_supply_curve.pdf"),
    ("Figure 8", "fig10_local_planning_examples.pdf", "fig10_local_planning_examples.pdf"),
    ("Figure 9", "fig11_non_grid_planning_examples.pdf", "fig11_non_grid_planning_examples.pdf"),
    ("Figure S1", "fig06_vgae_tranche_profiles.pdf", "fig06_vgae_tranche_profiles.pdf"),
    ("Figure S2", "fig07_k_sensitivity.pdf", "fig07_k_sensitivity.pdf"),
]

PAGE_RE = re.compile(rb"/Type\s*/Page[^s]")


def page_count(pdf_path: Path) -> int | None:
    try:
        data = pdf_path.read_bytes()
    except OSError:
        return None
    count = len(PAGE_RE.findall(data))
    return count if count > 0 else None


def main() -> int:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    for item, ref_name, repro_name in ITEMS:
        ref_path = REFERENCE_DIR / ref_name
        repro_path = (REPRODUCED_DIR / repro_name) if repro_name else None

        ref_exists = ref_path.exists()
        repro_exists = repro_path.exists() if repro_path else False

        if repro_name is None:
            generation_pass = "N/A -- manual frozen asset, not regenerated"
            automated_status = "N/A"
        elif repro_exists:
            generation_pass = "PASS"
            ref_size = ref_path.stat().st_size if ref_exists else None
            repro_size = repro_path.stat().st_size
            if ref_size:
                ratio = repro_size / ref_size
                automated_status = (
                    f"file-size ratio (reproduced/reference) = {ratio:.3f}; "
                    "size-only check, no pixel-level raster comparison performed"
                )
            else:
                automated_status = "reference file size unavailable"
        else:
            generation_pass = "FAIL -- reproduced file not found"
            automated_status = "N/A"

        rows.append({
            "manuscript_item": item,
            "reference_path": str(ref_path.relative_to(REPO_ROOT)) if ref_exists else f"MISSING: {ref_path}",
            "reproduced_path": (
                str(repro_path.relative_to(REPO_ROOT)) if repro_path and repro_exists
                else ("N/A" if repro_name is None else f"MISSING: {repro_path}")
            ),
            "generation_pass": generation_pass,
            "file_size": repro_path.stat().st_size if repro_path and repro_exists else "",
            "page_count": page_count(repro_path) if repro_path and repro_exists else "",
            "automated_comparison_status": automated_status,
            "human_visual_review": "PENDING AUTHOR REVIEW",
            "notes": "",
        })

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["manuscript_item", "reference_path", "reproduced_path", "generation_pass",
                        "file_size", "page_count", "automated_comparison_status",
                        "human_visual_review", "notes"],
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"Wrote {len(rows)} rows to {OUT_CSV.relative_to(REPO_ROOT)}")
    n_fail = sum(1 for r in rows if str(r["generation_pass"]).startswith("FAIL"))
    print("FIGURE COMPARISON REPORT: " + ("FAIL" if n_fail else "PASS (all human_visual_review PENDING)"))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
