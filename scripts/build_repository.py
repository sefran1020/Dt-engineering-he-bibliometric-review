# -*- coding: utf-8 -*-
"""Populate the SAGE companion repository (output/revistaSage/repo/) by copying
artifacts from the analysis project, following the provenance table in
MANIFEST.md.

Usage:
    python scripts/build_repository.py [--dry-run] [--verbose]

Idempotent. Re-running overwrites destination files with the latest source.

The script uses glob patterns (the source paths in MANIFEST.md are descriptive
prose; the patterns below are the executable version). When a source is missing,
the script logs a warning and continues — that way the repo can be built
incrementally as artifacts come online.
"""
from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path

# ------------------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent                                  # output/revistaSage/repo/
PROJECT_ROOT = REPO_ROOT.parents[2]                            # biblio1403 analysis project root

# Upstream project that produced the PRISMA-style screening and the inductive
# thematic consensus before the bibliometric analysis in biblio1403 began.
# Absolute path; entries in MANIFEST that target this root must use absolute
# patterns (see iter_sources()).
UPSTREAM_REVIEW_DESIGN = Path(
    "G:/DESARROLLO2026/analisisResumen/analisisResumenBien1503/output/review_design"
)

# ------------------------------------------------------------------------------
# Manifest: list of (target_subdir, source_glob_or_path, optional flatten flag)
# Source paths are RELATIVE to PROJECT_ROOT.
# Use "**" for recursive globs.
# ------------------------------------------------------------------------------
MANIFEST = [
    # data/ ------------------------------------------------------------------
    ("data",                     "output/bibliometrix_export.csv"),
    ("data",                     "output/bibliometrix_export.bib"),
    ("data/oa_corpus",           "output/oa_corpus/**/*"),

    # screening/ -------------------------------------------------------------
    # The PRISMA-style two-stage screening was conducted in the upstream
    # "review_design" project (analisisResumenBien1503) and its artifacts live
    # in that project's .cache/. The biblio1403 project consumes the 126-record
    # corpus produced by it. Bootstrap-CI helpers from biblio1403 itself are
    # added on top.
    ("screening",
        str(UPSTREAM_REVIEW_DESIGN / ".cache/*_screening_criteria.json")),
    ("screening",
        str(UPSTREAM_REVIEW_DESIGN / ".cache/*_phase0_screening_complete.json")),
    ("screening",
        str(UPSTREAM_REVIEW_DESIGN / ".cache/*_phase0a_terminological_complete.json")),
    ("screening",
        str(UPSTREAM_REVIEW_DESIGN / ".cache/*_phase0b_semantic_complete.json")),
    ("screening/logs",
        str(UPSTREAM_REVIEW_DESIGN / "logs/trace_*.json")),
    ("screening/bootstrap",      "output/reproducibility/**/*"),

    # thematic/ --------------------------------------------------------------
    # The multi-model consensus output also originates in the upstream
    # "review_design" project. biblio1403 added the per-article assignment
    # validation in output/inductive/.
    ("thematic",
        str(UPSTREAM_REVIEW_DESIGN / "consensus_taxonomy.json")),
    ("thematic",
        str(UPSTREAM_REVIEW_DESIGN / "consensus_article_assignment.csv")),
    ("thematic",
        str(UPSTREAM_REVIEW_DESIGN / "consensus_stability.md")),
    ("thematic",
        str(UPSTREAM_REVIEW_DESIGN / "phase1_themes_*.csv")),
    ("thematic",
        str(UPSTREAM_REVIEW_DESIGN / "review_design_report_*.md")),
    ("thematic",
        str(UPSTREAM_REVIEW_DESIGN / "review_design_results_*.json")),
    ("thematic/intermediate",
        str(UPSTREAM_REVIEW_DESIGN / ".cache/*_phase1_complete.json")),
    ("thematic/intermediate",
        str(UPSTREAM_REVIEW_DESIGN / ".cache/*_phase2_complete.json")),
    ("thematic/intermediate",
        str(UPSTREAM_REVIEW_DESIGN / ".cache/*_phase3_complete.json")),
    ("thematic/intermediate",
        str(UPSTREAM_REVIEW_DESIGN / ".cache/*_phase4_complete.json")),
    ("thematic/network_visualizations",
        str(UPSTREAM_REVIEW_DESIGN / "red_*_20260517_231504.svg")),
    ("thematic/network_visualizations",
        str(UPSTREAM_REVIEW_DESIGN / "knowledge_graph_20260517_231504.html")),
    ("thematic",                 "output/inductive/*.json"),

    # networks/ --------------------------------------------------------------
    ("networks",                 "output/networks/*.gexf"),
    ("networks",                 "output/networks/*.graphml"),
    ("networks",                 "output/networks/*.html"),
    ("networks",                 "output/networks/*.json"),
    ("networks/by_item_type",    "output/networks/by_item_type/**/*"),
    ("networks/citespace_exports", "output/citespace/**/*"),
    ("networks/vosviewer_exports", "output/vosviewer/**/*"),

    # impact/ ----------------------------------------------------------------
    ("impact",                   "output/sota_analysis/**/*"),
    ("impact",                   "output/leiden/**/*"),
    ("impact",                   "output/impact_evolution/**/*"),
    ("impact/quality",           "output/quality/**/*"),
    ("impact/rdm",               "output/rdm/**/*"),
    ("impact/population_analysis", "output/population_analysis/**/*"),
    ("impact/population_sample", "output/population_sample/**/*"),
    ("impact/triangulation",     "output/triangulation/**/*"),
    ("impact/bib_alt_triangulation", "output/bib_alt_triangulation/**/*"),

    # spectroscopy/ ----------------------------------------------------------
    ("spectroscopy",             "output/spectroscopy/**/*"),

    # figures/main/ — explicit copies with renaming so the file name matches
    # the figure label in the manuscript --------------------------------------
    ("figures/main",             "output/knowledge_map/prisma_flow.png",
        {"rename": "Figure_1_prisma_flow.png"}),
    ("figures/main",             "output/figures/temporal_trends.png",
        {"rename": "Figure_2_temporal_trends.png"}),
    ("figures/main",             "output/spectroscopy/rpys_enhanced.png",
        {"rename": "Figure_3_rpys_enhanced.png"}),
    ("figures/main",             "output/figures/thematic_map_strategic_diagram.png",
        {"rename": "Figure_4_thematic_map_callon.png"}),
    ("figures/main",             "output/rdm/rdm_scatter_3d.png",
        {"rename": "Figure_5_rdm_scatter_3d.png"}),
    ("figures/main",             "output/population_analysis/population_distribution.png",
        {"rename": "Figure_6_population_distribution.png"}),

    # figures/extras/ — the rest of the rendered figures, kept for users
    # who want to explore beyond the six main-text ones -----------------------
    ("figures/extras",           "output/figures/*.png"),
    ("figures/extras",           "output/citespace/*.png"),
    ("figures/extras",           "output/spectroscopy/*.png"),
    ("figures/extras",           "output/rdm/*.png"),
    ("figures/extras",           "output/population_analysis/*.png"),
    ("figures/extras",           "output/quality/*.png"),

    # code/ -------------------------------------------------------------------
    ("code/src",                 "src/**/*.py"),
    ("code",                     "main.py"),
    ("code",                     "bootstrap_ci.py"),
    ("code",                     "replication.py"),
    ("code",                     "config.py"),
    ("code",                     "requirements.txt"),
    ("code",                     "requirements.lock"),
]


# ------------------------------------------------------------------------------
# Build logic
# ------------------------------------------------------------------------------
def setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)-8s %(message)s",
        handlers=[
            logging.FileHandler(REPO_ROOT / "build_repository.log", mode="w", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def iter_sources(pattern: str) -> list[Path]:
    """Resolve a source pattern (path or glob).

    Absolute patterns (e.g. ``G:/.../*.json``) are resolved at their own
    drive root; relative patterns are resolved against PROJECT_ROOT.
    Globs are recognized by the presence of ``*``, ``?`` or ``[``.
    """
    pat = Path(pattern)
    is_glob = any(ch in pattern for ch in "*?[")

    if pat.is_absolute():
        if not is_glob:
            return [pat] if pat.exists() else []
        # Split at the first part that contains a glob char.
        parts = pat.parts
        for i, part in enumerate(parts):
            if any(ch in part for ch in "*?["):
                anchor = Path(*parts[:i])
                rest = str(Path(*parts[i:]))
                return sorted(anchor.glob(rest))
        return []

    if is_glob:
        return sorted(PROJECT_ROOT.glob(pattern))
    p = PROJECT_ROOT / pattern
    return [p] if p.exists() else []


def copy_one(src: Path, target_dir: Path, rename: str | None, dry_run: bool) -> None:
    """Copy a single source file into target_dir (creating it if needed)."""
    if src.is_dir():
        # Recursive copy preserving relative structure under target_dir
        for child in src.rglob("*"):
            if child.is_file():
                rel = child.relative_to(src)
                dst = target_dir / rel
                _copy_file(child, dst, dry_run)
        return

    if not src.is_file():
        logging.warning("SKIP non-file source: %s", src)
        return

    dst_name = rename if rename else src.name
    dst = target_dir / dst_name
    _copy_file(src, dst, dry_run)


def _copy_file(src: Path, dst: Path, dry_run: bool) -> None:
    if dry_run:
        logging.info("[dry-run] %s -> %s", src.relative_to(PROJECT_ROOT), dst.relative_to(REPO_ROOT))
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    logging.debug("copied %s -> %s", src, dst)


def process_entry(entry: tuple, dry_run: bool) -> tuple[int, int]:
    """Process one manifest entry; return (copied, missing) counters."""
    target_sub, pattern, *rest = entry
    options = rest[0] if rest else {}
    rename = options.get("rename")

    target_dir = REPO_ROOT / target_sub
    sources = iter_sources(pattern)

    if not sources:
        logging.warning("MISSING source pattern: %s (target %s)", pattern, target_sub)
        return (0, 1)

    if rename and len(sources) != 1:
        logging.error(
            "rename= specified for pattern that matches %d sources (expected 1): %s",
            len(sources), pattern,
        )
        return (0, len(sources))

    copied = 0
    for src in sources:
        copy_one(src, target_dir, rename, dry_run)
        copied += 1
    return (copied, 0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true",
                        help="Plan the copies without writing anything.")
    parser.add_argument("--verbose", action="store_true",
                        help="Log every individual copy.")
    args = parser.parse_args()

    setup_logging(args.verbose)

    logging.info("Project root: %s", PROJECT_ROOT)
    logging.info("Repository root: %s", REPO_ROOT)
    logging.info("Mode: %s", "DRY-RUN" if args.dry_run else "WRITE")

    total_copied = 0
    total_missing = 0
    for entry in MANIFEST:
        c, m = process_entry(entry, args.dry_run)
        total_copied += c
        total_missing += m

    logging.info("Summary: %d source(s) copied, %d manifest entries missing.",
                 total_copied, total_missing)

    if total_missing:
        logging.warning(
            "Some manifest entries did not match any source. This is OK for "
            "artifacts that have not been generated yet; re-run after they exist."
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
