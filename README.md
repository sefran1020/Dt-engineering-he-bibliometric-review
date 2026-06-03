# Digital twins in engineering and STEM higher education: a bibliometric and inductive thematic review

This repository contains the manuscript, corpus, analytical outputs, figures and
reproducibility artifacts for the bibliometric and inductive thematic review of digital
twins in higher-education engineering and STEM education, prepared for submission to the
*International Journal of Educational Technology in Higher Education* (IJETHE). It is the
citable companion to the article and is structured so that every numeric claim, network
and figure in the manuscript can be traced to its source file and regenerated from the
deposited inputs.

> **DOI:** *to be registered with Zenodo upon acceptance.*

## How to cite this dataset

```bibtex
@dataset{biblio1403_dt_stem_2026,
  author       = {xxxxxx},
  title        = {Digital twins in engineering and STEM higher education:
                  bibliometric review dataset (n = 126)},
  year         = {2026},
  publisher    = {Zenodo},
  version      = {1.0.0},
  doi          = {10.5281/zenodo.XXXXXXX},
  url          = {https://doi.org/10.5281/zenodo.XXXXXXX}
}
```

See `CITATION.cff` for the machine-readable form.

## Linked publication

> *International Journal of Educational Technology in Higher Education* *(under submission; DOI to be assigned).*

## Repository contents

| Folder | Contents |
|---|---|
| `manuscript/`  | The manuscript Word document (`manuscript.docx`, ≈ 7,900 words, six main-text figures) and the list of the 126 included studies (`included_studies.docx`). The accompanying Supplementary Material (S1–S9) is in `supplementary/`. |
| `data/`        | The 126-record corpus (Bibliometrix CSV/BIB), database-search exports, enriched OpenAlex / Crossref / Unpaywall / OpenCitations metadata, the deduplicated pool and the PRISMA screening logs. |
| `screening/`   | The two-stage screening pipeline: the deduplication report (`deduplication_report.txt`), deterministic Stage-1 outputs, Stage-2 three-agent semantic decisions, calibration anchors, inter-rater agreement records (Cohen's κ, Fleiss' κ) and the protocol JSON. The search strings and scoping rationale are written up in `supplementary/` (Supplementary S1). |
| `supplementary/` | The Supplementary Material (S1–S9) accompanying the manuscript, as Markdown source and rendered Word document, plus its build script: the search strategy and PRISMA protocol (S1), the multi-model thematic consensus design (S2), indicator definitions (S3), process diagrams (S4, Figures S1–S4), detailed result tables (S5), the full 15-theme taxonomy (S6), triangulation and extended limitations (S7), data/code availability (S8) and supplementary references (S9). |
| `thematic/`    | The six independent LLM thematic runs (deepseek-v4-flash, kimi-k2-turbo-preview, openai\_gpt-5.4-mini), the deterministic consensus meta-clustering output, the 15-theme taxonomy, the article→theme assignment table and the reproducibility verification log. |
| `networks/`    | Co-citation, bibliographic-coupling, keyword co-occurrence and co-authorship networks (cluster + density layouts), plus the GEXF/Graphml files for CiteSpace, VOSviewer and Gephi. |
| `impact/`      | Field-normalized impact computations (FWCI, Leiden MNCS, Price Index, Beauty Coefficient B(T), CSS classification, Outgrow/CR Index, APC return), the Research Dynamics Manifold tables and the structural gap map. |
| `spectroscopy/`| Enhanced RPYS deviation series, concept-evolution heatmap, concept lifecycle by year and seminal-works table. |
| `figures/`     | All figures referenced in the main text (Figures 1–6) and in Supplementary S4 (Figures S1–S4), in PNG and (where available) SVG, alongside the full figure inventory of the analysis. |
| `code/`        | The Python source (`src/`), entry-point script (`main.py`), bootstrap CI helpers and replication script. Plus the locked dependency set (`requirements.lock`). |
| `LICENSE`      | CC-BY-4.0 for data, figures and tables. Code in `code/` follows the MIT licence (see header). |
| `CITATION.cff` | Machine-readable citation metadata. |
| `MANIFEST.md`  | Source-of-truth provenance table — for every file in this repository, the original path inside the analysis project and the script that produced it. |
| `DATA_AVAILABILITY.md` | The data-availability statement for the manuscript, and a longer version for the supplementary material. |

## Reproducibility

The analytical pipeline is deterministic given the fixed seeds documented in
Supplementary S2 and the bootstrap helper (`code/bootstrap_ci.py`). To regenerate
the analytical outputs from the 126-record corpus:

```bash
# install dependencies
pip install -r code/requirements.lock

# run the full pipeline (config in code/config.py)
python code/main.py
```

The inductive consensus and bootstrap CIs reproduce bit-for-bit under the same
seeds; the LLM-call layer reproduces only modulo provider drift, which is mitigated
by the multi-model consensus design (theme accepted only when supported across
≥ 4 of 6 independent runs).

## Scope and limitations

This is metadata derived from licensed bibliographic databases (Scopus, Web of
Science, IEEE, EBSCO, Dimensions). Per each provider's terms, only derived metadata
is redistributed — full abstracts are included only where the licence permits.
The corpus reflects retrievals up to 2026-XX-XX (see `data/CORPUS_SNAPSHOT.txt`).

## Licence

- **Data, figures, tables and documentation:** Creative Commons Attribution 4.0
  International (CC-BY-4.0). See `LICENSE`.
- **Code (`code/`):** MIT licence (see header in each source file).

## Contact

Author identity, affiliation and contact details are withheld to preserve
double-anonymous peer review. They will be added to this repository once the
article is accepted.
