# Repository manifest — file-by-file provenance

This file documents, for every artifact in the repository, its source path
inside the analysis project and the script (where applicable) that produced
it. It is the source of truth for `scripts/build_repository.py` — adding a
file to this manifest is what makes it part of the deposited dataset.

Path conventions:
- `SOURCE`: path relative to the analysis project root (the folder that
  contains `main.py`, `src/`, `output/`).
- `TARGET`: destination path inside this repository.

---

## manuscript/ — the article

| TARGET | SOURCE | Producer |
|---|---|---|
| `manuscript/manuscript.docx` | derived from the submitted article | the manuscript, anonymized for double-anonymous peer review (no author byline or affiliations; ≈ 7,900 words; six main-text figures; references as reference-manager fields). |
| `manuscript/included_studies.docx` | derived from the submitted article | tabulated list of the 126 included studies |

## data/ — corpus, enriched metadata, screening pool

| TARGET | SOURCE | Producer |
|---|---|---|
| `data/bibliometrix_export.csv` | `output/bibliometrix_export.csv` | `src/export_bibliometrix.py` |
| `data/bibliometrix_export.bib` | `output/bibliometrix_export.bib` | `src/export_bibliometrix.py` |
| `data/oa_corpus/` (whole tree)  | `output/oa_corpus/` | `src/openalex_pull.py` |
| `data/screening/raw_searches/`  | `output/screening/raw_*` | search exports per database |

## screening/ — PRISMA pipeline

The PRISMA-style two-stage screening was conducted in an **upstream project**
(``G:/DESARROLLO2026/analisisResumen/analisisResumenBien1503/output/review_design/``)
that produced the 126-record corpus this bibliometric analysis consumes.
Its artifacts live in that project's ``.cache/`` and ``logs/`` folders.

| TARGET | SOURCE (in upstream review_design/) | Producer |
|---|---|---|
| `screening/deduplication_report.txt` | `output/dedup_report.txt` | verbatim deduplication log (per-source counts, DOI/fuzzy matches, metadata completeness) |
| `screening/*_screening_criteria.json` | `.cache/*_screening_criteria.json` | review protocol (single source of truth) |
| `screening/*_phase0a_terminological_complete.json` | `.cache/*_phase0a_terminological_complete.json` | Stage 1 deterministic terminological screening |
| `screening/*_phase0b_semantic_complete.json` | `.cache/*_phase0b_semantic_complete.json` | Stage 2 three-agent semantic screening |
| `screening/*_phase0_screening_complete.json` | `.cache/*_phase0_screening_complete.json` | combined two-stage screening output |
| `screening/logs/trace_*.json` | `logs/trace_*.json` | per-run trace logs |
| `screening/bootstrap/*` | `output/reproducibility/*` (biblio1403) | bootstrap CI helpers |

## thematic/ — multi-model consensus output

Like the screening pipeline, the multi-model thematic consensus was produced
in the upstream ``review_design/`` project. The biblio1403 project added the
per-article reproducibility verification in ``output/inductive/``.

| TARGET | SOURCE (in upstream review_design/) | Producer |
|---|---|---|
| `thematic/consensus_taxonomy.json` | `consensus_taxonomy.json` | deterministic embedding-based meta-clustering (post-LLM) |
| `thematic/consensus_article_assignment.csv` | `consensus_article_assignment.csv` | article → consensus-theme assignment |
| `thematic/consensus_stability.md` | `consensus_stability.md` | reproducibility verification report |
| `thematic/phase1_themes_*.csv` | `phase1_themes_*.csv` | Phase 1 candidate themes (per-run) |
| `thematic/review_design_report_*.md` | `review_design_report_*.md` | end-to-end pipeline report |
| `thematic/review_design_results_*.json` | `review_design_results_*.json` | raw end-to-end results |
| `thematic/intermediate/*_phase[1-4]_complete.json` | `.cache/*_phase[1-4]_complete.json` | intermediate phase outputs |
| `thematic/network_visualizations/red_*.svg` | `red_*_20260517_231504.svg` | thematic-network visualizations |
| `thematic/network_visualizations/knowledge_graph_*.html` | `knowledge_graph_20260517_231504.html` | interactive knowledge graph |
| `thematic/inductive_results_*.json` | `output/inductive/*.json` (biblio1403) | biblio1403 inductive validation |

## networks/ — co-citation, coupling, co-authorship, keyword

| TARGET | SOURCE | Producer |
|---|---|---|
| `networks/cocitation.gexf` | `output/networks/cocitation*` | `src/networks_build.py` |
| `networks/bibliographic_coupling.gexf` | `output/networks/coupling*` | `src/networks_build.py` |
| `networks/keyword_cooccurrence.gexf` | `output/networks/keyword*` | `src/networks_build.py` |
| `networks/coauthorship_*` | `output/networks/coauthorship_*` | `src/networks_build.py` |
| `networks/citespace_exports/` | `output/citespace/` | `src/citespace_export.py` |
| `networks/vosviewer_exports/` | `output/vosviewer/` | `src/vosviewer_export.py` |

## impact/ — field-normalized indicators, RDM, gap map

| TARGET | SOURCE | Producer |
|---|---|---|
| `impact/fwci.csv` | `output/sota_analysis/fwci*` | `src/impact_fwci.py` |
| `impact/leiden_mncs.csv` | `output/leiden/*` | `src/impact_mncs.py` |
| `impact/beauty_coefficient.csv` | `output/impact_evolution/beauty*` | `src/impact_beauty.py` |
| `impact/css_classification.csv` | `output/sota_analysis/css*` | `src/impact_css.py` |
| `impact/outgrow_cr_index.csv` | `output/sota_analysis/cr_*` | `src/impact_outgrow.py` |
| `impact/apc_return.csv` | `output/oa_corpus/apc*` | `src/impact_apc.py` |
| `impact/rdm_scores.csv` | `output/rdm/rdm_data.json` | `src/rdm_analysis.py` |
| `impact/rdm_archetypes.csv` | `output/rdm/*` | `src/rdm_analysis.py` |
| `impact/gap_map.csv` | `output/sota_analysis/gap*` | `src/structural_gap.py` |

## spectroscopy/ — RPYS and concept lifecycle

| TARGET | SOURCE | Producer |
|---|---|---|
| `spectroscopy/rpys_enhanced.csv` | `output/spectroscopy/rpys*` | `src/spectroscopy_rpys.py` |
| `spectroscopy/concept_evolution.csv` | `output/spectroscopy/concept_evolution*` | `src/spectroscopy_concept.py` |
| `spectroscopy/concept_lifecycle.csv` | `output/spectroscopy/concept_lifecycle*` | `src/spectroscopy_lifecycle.py` |
| `spectroscopy/seminal_works.csv` | `output/spectroscopy/seminal*` | `src/spectroscopy_seminal.py` |

## figures/ — main-text Figures 1–6 and Supplementary S1–S4

| TARGET | SOURCE |
|---|---|
| `figures/main/Figure_1_prisma_flow.png` | `output/knowledge_map/prisma_flow.png` |
| `figures/main/Figure_2_temporal_trends.png` | `output/figures/temporal_trends.png` |
| `figures/main/Figure_3_rpys_enhanced.png` | `output/spectroscopy/rpys_enhanced.png` |
| `figures/main/Figure_4_thematic_map_callon.png` | `output/figures/thematic_map_strategic_diagram.png` |
| `figures/main/Figure_5_rdm_scatter_3d.png` | `output/rdm/rdm_scatter_3d.png` |
| `figures/main/Figure_6_population_distribution.png` | `output/population_analysis/population_distribution.png` |
| `figures/supplementary/Figure_S1_screening_pipeline.png` | rendered from the S4 mermaid blocks by `supplementary/build_supplementary.py` (mmdc) |
| `figures/supplementary/Figure_S2_consensus_pipeline.png` | rendered from the S4 mermaid blocks by `supplementary/build_supplementary.py` (mmdc) |
| `figures/supplementary/Figure_S3_rdm_construction.png` | rendered from the S4 mermaid blocks by `supplementary/build_supplementary.py` (mmdc) |
| `figures/supplementary/Figure_S4_triangulation_flow.png` | rendered from the S4 mermaid blocks by `supplementary/build_supplementary.py` (mmdc) |

## supplementary/ — Supplementary Material (S1–S9)

| TARGET | SOURCE | Producer |
|---|---|---|
| `supplementary/SUPPLEMENTARY_MATERIAL.md` | `output/knowledge_map/supplementary_material_v2.md` | manuscript Supplementary Material (Markdown source of truth) |
| `supplementary/SUPPLEMENTARY_MATERIAL.docx` | `output/knowledge_map/supplementary_material.docx` | rendered Word document (`build_supplementary.py`: mmdc + pandoc with `paper.bib` and `apa.csl`) |
| `supplementary/build_supplementary.py` | `output/knowledge_map/build_supplementary.py` | build script (renders Figures S1–S4, resolves citations, emits the .docx) |

## code/ — reproducibility scripts

| TARGET | SOURCE |
|---|---|
| `code/src/` | `src/` (whole tree) |
| `code/main.py` | `main.py` |
| `code/bootstrap_ci.py` | `bootstrap_ci.py` |
| `code/replication.py` | `replication.py` |
| `code/config.py` | `config.py` |
| `code/requirements.txt` | `requirements.txt` |
| `code/requirements.lock` | `requirements.lock` |

---

## What is deliberately NOT included

- `output/logs/` — operational logs (not part of the dataset; would inflate the deposit).
- `output/tmp/` and `__pycache__/` — caches.
- The raw database exports if they contain copyrighted abstracts that the
  redistribution licence of the provider does not allow.
- The full text of any of the 126 included studies (each retains its own
  publisher's copyright).
- Author/affiliation metadata of the manuscript itself (kept for anonymized
  review).
