# -*- coding: utf-8 -*-
"""Rewrite the PNG DPI metadata of the six main-text figures to 300 dpi.

All six PNGs have sufficient pixel dimensions for print at >= 300 dpi at any
reasonable journal column width; only the embedded DPI header is non-standard.
This script overwrites the metadata in place. No re-rendering or re-sampling
of pixel data is performed, so visual quality is identical.
"""
from PIL import Image
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]

FIGURES = [
    "output/knowledge_map/prisma_flow.png",
    "output/figures/temporal_trends.png",
    "output/spectroscopy/rpys_enhanced.png",
    "output/figures/thematic_map_strategic_diagram.png",
    "output/rdm/rdm_scatter_3d.png",
    "output/population_analysis/population_distribution.png",
]


def main() -> None:
    for rel in FIGURES:
        p = PROJECT_ROOT / rel
        if not p.exists():
            print(f"SKIP missing: {rel}")
            continue
        with Image.open(p) as img:
            img.save(p, dpi=(300, 300), optimize=True)
        with Image.open(p) as img:
            w, h = img.size
            dpi = img.info.get("dpi", (None, None))
        print(f"OK   {rel:55s}  {w}x{h} px @ {int(dpi[0])} dpi")


if __name__ == "__main__":
    main()
