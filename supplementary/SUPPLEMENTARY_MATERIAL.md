# Supplementary Material

**Manuscript:** *[title to be finalized]*
**Target journal:** *Industry and Higher Education* (SAGE)

This Supplementary Material reports, in full, the methodological protocol, indicator
definitions, process diagrams and detailed result tables that the main text presents in
condensed form. It is submitted with the manuscript and deposited, together with the
complete analytical outputs (figures, network files and enriched metadata), in a public
repository (DOI to be registered on acceptance). Throughout the main text the marker
"(see Supplementary S#)" points to the corresponding section below. This file has its own
reference list (S9); references cited only here do **not** count toward the main-text limit.

## Contents

- **S1.** Search strategy and PRISMA screening protocol
- **S2.** Multi-model inductive thematic consensus design
- **S3.** Field-normalized impact, RDM and gap-detection indicators
- **S4.** Methodological process diagrams (Figures S1–S4)
- **S5.** Detailed result tables
- **S6.** Full inductive theme taxonomy (15 themes)
- **S7.** Triangulation, safeguards and extended limitations
- **S8.** Data and code availability
- **S9.** Supplementary references

---

## S1. Search strategy and PRISMA screening protocol

This section reports in full the corpus-construction procedure summarized in the main-text *Methodology* and in Figure 1 (PRISMA flow).

### S1.1 Search strategy and source construction

The search strategy was developed iteratively. The search log showed that the broad expression `"digital twin*"` retrieved a very large universe of records, while the addition of engineering-education and STEM terms reduced the result set to a more domain-specific body of literature. The final conceptual expression used for the review was:

```text
("digital twin*" OR "educational digital twin*") AND
("engineering education" OR "engineering training" OR "technical education" OR "STEM education")
```

The scoping trials are summarized below (Scopus title/abstract/keyword counts at construction time):

| Query | Records |
|---|---|
| `"digital twin*"` alone | 20,917 |
| ... AND (`"engineering education"` OR `"engineering learning"` OR `"STEM education"`) | 192 |
| ... AND a technology block (`engineering` OR `laboratory` OR `"virtual laborator*"` OR `IoT` OR `"embedded system*"` OR `"cyber-physical system*"` OR `CPS` OR `mechatronics` OR `automation`) | 159 |
| Construct AND 10-term education block | 193 |
| Construct AND the final 4-term education block | 181 |

Two observations drove the final design. First, intersecting the construct block with an education block was already near-saturating: expanding the construct block with synonyms (`"digital-twin*"`, `"educational digital twin*"`) returned the same records as `"digital twin*"` alone, so the shorter construct block was retained. Second, adding a technology block narrowed rather than widened recall (192 → 159) without recovering relevant studies that the two-block string missed, and broadening the education block beyond four terms changed the count only marginally (181 → 193). Expanded forms such as `engineering learning`, `engineering teaching`, `engineering pedagogy`, `engineering curriculum`, `higher engineering education` and `undergraduate engineering` were therefore useful for sensitivity checking, but the retained four-term formulation privileged interpretability and parsimony while preserving domain coverage. The search was conducted across Scopus, Web of Science, IEEE, EBSCO and Dimensions. All retrieved records were exported with the richest available metadata, including title, authors, year, abstract, source, DOI, keywords, affiliations, language and reference information when available.

### S1.2 Identification, deduplication and screening overview

The initial retrieval produced 1,504 raw records: 772 from Scopus, 61 from Web of Science, 181 from IEEE, 81 from EBSCO and 409 from Dimensions. Before deduplication, 38 records were removed because they lacked title or author information, leaving 1,466 records for deduplication. Duplicate detection combined DOI-based matching and fuzzy title matching. This process identified 232 DOI-based duplicate matches and 47 title-fuzzy matches, removing 279 duplicate records. The deduplicated pool contained 1,187 unique records. A subsequent quality filter removed nine records without abstracts, leaving 1,178 records for abstract-level screening.

Screening was implemented as a **two-stage pipeline driven entirely by a single review-protocol document**: a deterministic terminological filter followed by a multi-agent semantic assessment, with explicit handling of disagreement and uncertainty. The review protocol was the single source of truth for both stages — concept blocks, eligibility criteria, document-type rules, calibration anchors and uncertainty policy were all parsed from it, so that no hard-coded decision rules were embedded outside the protocol. The identification-to-corpus flow is shown in Figure 1 of the main text.

### S1.3 Stage 1 — Terminological screening

The first stage was deterministic and reversible only by appeal to additional evidence (no LLM was used). For each record, the title, abstract, author keywords and index keywords were normalized (NFKD Unicode decomposition, lower-casing, whitespace collapse). The Boolean search string was parsed into **conceptual blocks**, and the protocol's rule required at least one term from **every** conceptual block to be present in the article. A *keyword rescue* mechanism then re-checked author and index keywords for any block initially missing from the title or abstract, recovering records whose terminological evidence was located in the indexer fields rather than in the abstract. Records that still missed at least one block were excluded with the explicit reason "concept-block vacancy"; records with empty metadata were excluded with the reason "null information". Term variants were generated automatically by morphological expansion (plural forms only; no truncation), and `term*` wildcards in the search string were honoured as prefix matches. At this stage, 799 records passed and 379 were automatically excluded.

### S1.4 Stage 2 — Semantic screening with three specialized agents

The second stage assessed each of the 799 records with a panel of three independent reviewers, each playing a specialized role (**Principal Investigator**, **Research Methodologist** and **Domain Expert**). Every reviewer applied the *complete* set of eligibility criteria from the protocol; the specialization affected the interpretive lens (overall coherence, methodological rigour and field-domain authenticity, respectively), not the scope of the evaluation. Each agent was instantiated as a separate model call with temperature 0.0 and an offset random seed (and an additional offset of +1000 for the optional moderator round) to break correlated errors across agents.

Each reviewer returned a structured response with `decision` ∈ {include, exclude, uncertain}, a confidence `score` ∈ [0, 1], the most relevant `criterion_id`, an `evidence` field and a natural-language `justification`. The evidence was constrained to be a **verbatim substring** of the title, abstract or keywords; a normalized substring check (Unicode-folded smart-quote handling, case-insensitive, whitespace-collapsed) attempted to locate the quoted evidence in the source text, and any reviewer whose evidence could not be located had its score discounted (multiplied by 0.7) and was flagged for traceability. The protocol's *calibration anchors* — at least two clearly INCLUDE, two clearly EXCLUDE and two genuinely UNCERTAIN training cases — were passed to every reviewer as few-shot examples so that the decision distribution was anchored to author-validated cases.

Vote aggregation required **unanimity** for a definitive decision: a record was included only if all three reviewers voted *include*, excluded only if all three voted *exclude*, and otherwise routed to the `uncertain` lane (any disagreement *or* any explicit *uncertain* vote was treated as non-unanimous). The protocol's *uncertainty rule* explicitly prohibited exclusion by absence of confirming detail, so that incomplete abstracts could not become silent exclusions. When the screening configuration enabled it, an optional **moderator round** read the three justifications (without the vote tally) and could promote an `uncertain` record to *include* or *exclude*, applying the same unanimity logic; otherwise the record was kept in the uncertain lane for human adjudication. The automated screening selected 54 records as definitive includes; the remaining records flagged as uncertain were re-read by the review team against the protocol's calibration anchors and either promoted to inclusion or excluded with a documented reason. The final corpus used for bibliometric and thematic analysis comprised **126 records**.

### S1.5 Inter-rater agreement and recalibration

Inter-rater agreement among the three semantic reviewers was monitored on the screened sample with three indicators: raw percent agreement, **Cohen's κ** (for pairwise comparisons) and **Fleiss' κ** (for the full panel of three reviewers). The chosen interpretive scale was the Landis–Koch convention (almost-perfect ≥ 0.81, substantial ≥ 0.61, moderate ≥ 0.41, fair ≥ 0.21, slight ≥ 0.01, poor < 0.01). Two operational thresholds were defined a priori: κ ≥ 0.61 was treated as acceptable, while κ < 0.41 triggered a **recalibration round** in which the protocol's calibration anchors were re-reviewed and the agent prompts were updated before re-running the affected slice of the corpus. Reviewer fallibility was further controlled by exponential retry-with-backoff for transient provider errors and a circuit breaker that stopped the screening cleanly after six consecutive provider failures; records that could not be evaluated were never silently excluded and were re-tried on the next session.

### S1.6 Data extraction and metadata enrichment

For the final corpus, the extracted information included bibliographic metadata, abstracts, author keywords, index keywords, source titles, publication years, document types, affiliations, citation information and identifiers. Because bibliometric results depend strongly on metadata quality, a harmonization stage was performed before analysis. Author names, source names and duplicated identifiers were standardized where possible. DOI information was used as the preferred identifier, while title matching was used when DOI metadata were absent or inconsistent.

The corpus was enriched using external metadata where available. **OpenAlex** provided primary-topic classification, concept identification, author and institutional disambiguation, citation counts, the percentile of each article within its primary-topic field-year, and the resolution of referenced works to OpenAlex identifiers. **Crossref** supplied bibliographic completeness and funding metadata. **Unpaywall** provided open-access status (gold, hybrid, green, bronze, diamond, closed) and APC information when available. **Altmetric** and **Crossref Event Data** were queried for social-media and policy-mention counts; coverage was sparse and therefore those signals were used as auxiliary, not primary, indicators. **OpenCitations** was queried to compute self-citation rates and per-source citation breakdowns. Where these enrichments were partial, the affected indicators were always reported with their effective N rather than imputed.

## S2. Multi-model inductive thematic consensus design

The qualitative component was conducted as an inductive thematic analysis assisted by multiple language-model runs followed by a deterministic consensus stage. The corpus consisted of the 126 included records (title, abstract and author keywords). **Six independent thematic runs** were produced across three model families: `deepseek-v4-flash`, `kimi-k2-turbo-preview` and `openai_gpt-5.4-mini` (two runs per family). Each run independently generated a candidate theme taxonomy of the form `{theme label, definition, subthemes}` and assigned articles to themes.

The integration stage was implemented as a deterministic embedding-based meta-clustering (no LLM was called at this stage, so the consensus is reproducible bit-for-bit given the same inputs):

1. **Embedding.** Each candidate theme from each run was embedded with the `all-MiniLM-L6-v2` model (384-dimensional, L2-normalized embeddings) using the concatenation "label: definition" as the input string.
2. **Mutual-best-match graph.** Two themes *i* and *j* from different runs were linked if and only if they were each other's nearest neighbour across runs and their cosine similarity reached the threshold **τ_sim = 0.62**. This *mutual* criterion prevents the single-linkage chaining that would otherwise merge weakly related themes.
3. **Connected components.** The mutual-best-match graph was traversed by depth-first search; each connected component became a candidate consensus theme. The **support** of a component was defined as the number of distinct runs it included.
4. **Support threshold.** A component was retained as a consensus theme only if support ≥ ⌈support_frac × N⌉ runs, with support_frac = 2/3 and N = 6, yielding a minimum support of **4 out of 6 runs**.
5. **Consensus label (medoid).** For each retained component, the consensus label was the medoid theme — the run-level theme closest to the centroid of the component's embeddings. This step is deterministic and label-agnostic.
6. **Robustness tiering.** Each retained theme was assigned to one of three tiers based on the number of model families represented in its component: **universal** (all three families → robustness *High*), **majority** (at least two of three families → *Medium*) and **idiosyncratic** (a single family → *Low*).

The two parameters τ_sim and support_frac were not fixed a priori: they were chosen by a calibration benchmark on prior runs that maximized the inter-run reproducibility of the resulting taxonomy. With τ_sim = 0.62 and support_frac = 2/3, the reproducibility check described below converged consistently within a tolerance of two themes between independent re-runs of the pipeline.

### S2.1 Reproducibility verification

A separate reproducibility script repeated the inductive pipeline with an independent random seed and a fresh provider session; the resulting taxonomies were then compared with three semantic indicators: (i) the **symmetric best-match cosine** of theme labels, computed as `(mean_i max_j cos(t_i, t_j) + mean_j max_i cos(t_i, t_j)) / 2`; (ii) the same indicator computed on theme definitions; and (iii) the absolute difference in the number of retained themes between runs. The taxonomy was declared *reproducible* when label cosine ≥ 0.85, definition cosine ≥ 0.80 and theme-count difference ≤ 2. This verification is what justifies the chosen τ_sim and support_frac values.

### S2.2 Article assignment and human interpretation

A deterministic assignment step linked each of the 126 articles to its single best-matching consensus theme by computing the cosine similarity between the article's "title + abstract" embedding and each consensus medoid; the highest-cosine match defined the assignment and the value was recorded as the per-article assignment confidence. The procedure produced 15 consensus themes — 2 universal, 3 majority and 10 idiosyncratic — and a fully traceable article-to-theme table.

The language-model outputs were not treated as autonomous findings. They functioned as structured aids for inductive coding, theme comparison and evidence organization. Human interpretation remained necessary to merge overlapping labels at the *label* level, to distinguish core themes from weaker exploratory signals at the *robustness-tier* level, and to avoid overstating topics with low support. Cross-model consensus plays the role that double-coding plays in classical qualitative protocols: divergence across heterogeneously trained model families is the signal of low robustness, while convergence is the signal of stable thematic structure.

### S2.3 Thematic stabilization (post-consensus)

After consensus, a separate stabilization step examined the *quality* of the article-to-theme assignment using four diagnostics: (i) **coverage** (fraction of corpus assigned with cosine ≥ a minimum), (ii) **intra-cluster coherence** (mean cosine of articles to their assigned medoid), (iii) **inter-cluster separation** (1 − mean cosine between distinct medoids) and (iv) the **reassignment ratio** of articles whose assignment changed between iterations of the stabilization loop. Pairs of themes with medoid cosine ≥ 0.92 were flagged as candidates for merger; articles whose closest medoid was different from their assigned medoid by a margin ≥ 0.05 were flagged for reassignment; articles with cosine to their own medoid below 0.30 were flagged as outliers; and themes whose intra-cluster coherence fell below 0.40 with at least four members were flagged as candidates for splitting. The stabilization loop was declared **converged** when the reassignment ratio fell below 2 % between successive iterations.

## S3. Field-normalized impact, RDM and gap-detection indicators

This section reports the definitions and parameters of every indicator named in the main-text *Methodology* and *Results*.

### S3.1 Descriptive bibliometric analysis

The first analytical layer described the corpus profile and its temporal dynamics. Annual publication counts were used to represent temporal development; the compound annual growth rate was computed as CAGR = (Y_end / Y_start)^(1/(n−1)) − 1 across the 2018–2026 interval, and the **Relative Research Interest (RRI)** was reported as the share of annual output within the full corpus. Source concentration was examined using **Bradford-type reasoning** with a three-zone partition of journals by cumulative output share. The **h-index** of the corpus was computed by sorting articles by descending citation count and selecting the largest h such that h articles have ≥ h citations each. **Lotka-style** authorship dispersion was reported using the rank–productivity distribution.

Keyword availability, DOI coverage, affiliation completeness, funding information and language distribution were also reviewed as metadata-quality indicators. Sustainable Development Goal (SDG) mapping was derived from the OpenAlex SDG classification when available. Indicators such as citation counts, journal concentration, field classification, funding disclosure and language distribution were treated as descriptive properties of the corpus, not as direct measures of educational effectiveness, since the aim of the review was to understand how Digital Twins are applied in higher-education engineering and STEM contexts, not to measure pedagogical impact.

### S3.2 Intellectual structure: co-citation, sigma, and reference spectroscopy

Document co-citation analysis (DCA) and bibliographic coupling were computed on the references resolved through OpenAlex, with a minimum co-citation count of 2. The resulting reference network was partitioned into clusters using community detection and characterized by two quality indicators: **Modularity Q** (with Q > 0.3 conventionally indicating a significant cluster structure) and **Mean Silhouette S** (with S > 0.7 indicating convincing internal cohesion). Both metrics are reported alongside the cluster diagrams so that the strength of the recovered structure is transparent to the reader.

The intellectual prominence of references was characterized through three composite indicators:

- **Kleinberg burst detection** with γ = 1.0 and a minimum burst duration of 2 years, applied to keywords, references and journals. Burst strength is the integrated likelihood-ratio statistic of the high-frequency state over the burst window.
- **Betweenness centrality** on the co-citation network, used to identify references that connect otherwise disjoint clusters (pivot nodes); each pivot also receives a **bridge score** equal to its betweenness multiplied by the number of distinct clusters it connects.
- **Sigma (Σ) index**, defined as Σ = (betweenness + 1)^(burstness), used to rank references that combine novelty and structural centrality \cite{Pathak2025,Sood2025}.

In addition, **enhanced Reference Publication Year Spectroscopy (RPYS)** identified peak years of cited literature relative to a moving-baseline expectation; deviations exceeding 1 σ in the smoothed series were flagged as peaks. Per-concept lifecycle profiles were generated by assigning OpenAlex level-0 to level-2 concepts to each cited reference and aggregating by year; the resulting trajectories were classified into four phases — *emerging*, *active*, *foundational*, and *declining* — based on year of emergence, year of peak frequency, slope after peak and total volume.

### S3.3 Social structure: SCP/MCP and country-level analysis

Co-authorship was reconstructed from disambiguated author and institutional metadata. Country information was derived from OpenAlex authorship records; an article was classified as a **Single-Country Publication (SCP)** when all of its disambiguated authors were affiliated with institutions in the same country, and as a **Multi-Country Publication (MCP)** when at least two distinct country codes were present in its authorship. Articles for which OpenAlex returned no country information were left **unclassified** and excluded from SCP/MCP rates; this exclusion is reported transparently as part of the effective N for the social-structure layer.

For country-level reporting, total articles, SCP/MCP counts, citation totals and average citations per article were aggregated per country. The MCP rate per country was computed as MCP / (SCP + MCP) within that country's articles. Author-level productivity was summarized through Lotka's law, with productivity buckets at 1, 2 and ≥ 3 articles.

### S3.4 Conceptual structure: keyword co-occurrence and strategic thematic diagram

Author and index keywords were normalized through a thesaurus of equivalences (e.g., plural and singular forms, hyphenated and concatenated variants) and merged. Keyword co-occurrence was computed with association strength as the normalization measure and a minimum keyword frequency of 5. Clusters were obtained by modularity optimization on the co-occurrence network.

For each cluster *c*, two indicators were computed to position it on the **Callon strategic diagram** \cite{Pathak2025}:

- **Centrality** (external cohesion): the sum of association-strength weights between *c* and all other clusters, capturing the cluster's intellectual integration with the rest of the field.
- **Density** (internal cohesion): the mean within-cluster edge weight, capturing the cluster's internal thematic tightness.

The corpus median of centrality and density was used as the cutting planes of the diagram, defining the four canonical quadrants: **Motor** (high centrality, high density), **Basic** (high centrality, low density), **Niche** (low centrality, high density) and **Emerging/Declining** (low centrality, low density). Cluster head-terms, total occurrences and quadrant assignments were reported in tabular form alongside the diagram.

### S3.5 Field-normalized impact and lifecycle indicators

A dedicated analytical layer was used to assess impact and quality beyond raw citation counts. Eight indicator families were computed, each with its own effective N (always reported in the Results section):

- **Field-Weighted Citation Impact (FWCI)** was obtained from the OpenAlex *cited_by_percentile_year* field and rescaled so that a value of 1.0 corresponds to the world average for the article's primary topic and publication year. The percentage of articles with FWCI > 1, in the top decile and in the top percentile of their field were reported as distributional summaries.
- **Mean Normalized Citation Score (MNCS)**, in the **Leiden style**, was computed as the ratio of an article's citation count to the mean citation count of its primary-topic field and publication year, averaged across the corpus. The proportion of papers in the top decile of their field (**PP(top 10 %)**) was also computed. As an intra-corpus normalization, the MNJS (journal-normalized score) was attempted but could not be computed because the corpus had no SJR coverage.
- **Price Index** measured the share of references published in the five years preceding the citing article, and was averaged across all articles with resolvable reference years; mean and median reference age were reported in years.
- **Beauty Coefficient B(T)** \cite{Sood2025} was computed for every article with at least five years of post-publication citation history; high B(T) values flag sleeping beauties (delayed-recognition trajectories).
- **CSS (Characteristic Scales) classification** partitioned the corpus into four citation tiers — *poorly*, *fairly*, *remarkably* and *outstandingly cited* — using the empirical cutoffs β₁ = 6.36, β₂ = 22.16 and β₃ = 40.0 derived from the corpus's own citation distribution.
- **Outgrow Index (CR Index)** measured the gap between an article's reference rank (chronological order within the corpus) and its citation rank (citation order within the corpus); high CR values flag works whose visibility grows faster than their age would suggest.
- **Citation Genealogy H-1** mapped the corpus's backward reference base, recording the concepts and topics of each cited reference. Aggregate frequencies of cited-side concepts were reported as the intellectual ancestry of the field.
- **APC impact** combined Unpaywall APC data with citation counts to compare APC-paying and non-APC articles in terms of mean and median citations, and to report a per-citation cost of US$.

### S3.6 Research Dynamics Manifold (RDM)

To articulate impact, novelty and structural integration in a single empirically interpretable space, each article was mapped into the unit cube [0, 1]³ along three orthogonal axes:

- **Emergence (E)** combined Price Index (weight 0.40), Kleinberg burst strength (0.35) and keyword novelty (0.25).
- **Impact (I)** was the **sub-linear power mean with α = 0.5** of MNCS, FWCI, citation velocity and social attention: I = ( (1/K) Σ_j x_j^{0.5} )². This choice penalizes single-channel impact (citations only) and rewards broad diffusion across channels.
- **Connectivity (S)** combined betweenness on the bibliographic-coupling network (0.30), interdisciplinarity (0.25), collaboration (0.20) and the CiteSpace sigma index (0.25).

Each sub-indicator was first transformed to its empirical percentile F(x) = P(X ≤ x), making the axes scale-invariant and comparable across corpora of different sizes. The scalar **RDM score** of an article was defined as RDM_i = ‖(E_i, I_i, S_i)‖₂ / √3, so that the maximum value 1.0 is attained at the corner (1, 1, 1) of the cube.

The corpus medians of E, I and S defined the empirically adaptive cutting planes of the cube, producing eight interpretable octants (*Paradigm Shifters*, *Viral Novelties*, *Emerging Bridges*, *Isolated Seeds*, *Established Pillars*, *Canonical Isolates*, *Silent Connectors*, *Peripheral Works*). Each archetype was reported with its frequency, descriptive statistics and exemplar articles; *axis dominance* per article was defined as the percentile-leading axis relative to corpus medians.

### S3.7 Structural gap detection

A structural gap map was computed from the joint co-occurrence of methodological labels (extracted from each article's design and analytic procedures: experiment, simulation, survey, qualitative, mixed-methods, ML, neural networks, etc.), application domains (manufacturing, automation, energy, security, robotics, healthcare, etc.) and conceptual frames (HCI, e-learning, virtual reality, sentiment analysis, etc.). Each cell of the *methods × applications* and *methods × concepts* matrices received a **priority score** equal to the product of (i) the marginal frequency of the row label, (ii) the marginal frequency of the column label, and (iii) an "absence weight" set to 1 when the joint cell was empty and to 0 otherwise; cells with non-zero co-occurrence received a smaller priority weight inversely proportional to their density. The five cells with the highest priority score were reported as the most under-explored intersections of the field; absence in this map is interpreted as an analytical signal subject to the limitations of title/abstract metadata, not as a definitive empirical void.

## S4. Methodological process diagrams (Figures S1–S4)

The four diagrams below summarize the most informative process layers of the methodology. The PRISMA identification-to-corpus flow is given separately as Figure 1 of the main text.

### Figure S1 — Two-stage screening pipeline (Stage 1 deterministic + Stage 2 three-agent semantic)

```mermaid
flowchart LR
    P[Review protocol\n single source of truth\n PCC, criteria, search string, calibration anchors]
    Q[1,178 records after deduplication & abstract filter]
    P -->|concept blocks| T1
    Q --> T1[Stage 1: Terminological screening\nAND across blocks + keyword rescue\nNFKD + plural expansion + wildcards]
    T1 -->|799 pass| S1
    T1 -->|379 reject:\nconcept-block vacancy\nnull information| X1[Auto-excluded]
    P -->|criteria + anchors + uncertainty rule| S1
    S1[Stage 2: Semantic screening\n3 specialized agents, temperature 0.0,\noffset seeds, verbatim evidence check]
    S1 --> A1[PI agent]
    S1 --> A2[Methodologist agent]
    S1 --> A3[Domain Expert agent]
    A1 --> V[Vote aggregation\nunanimity required]
    A2 --> V
    A3 --> V
    V -->|all include| INC[Automatic include 54]
    V -->|all exclude| EXC[Automatic exclude]
    V -->|any uncertain or split| U[Uncertain lane]
    U --> M[Optional moderator round\nreads justifications,\nseed offset +1000]
    M -->|reclassified| INC
    M -->|reclassified| EXC
    M -->|still uncertain| H[Human adjudication\nagainst calibration anchors]
    H --> FINAL[Final corpus: 126 records]
    INC --> FINAL
    KAP[Inter-rater agreement\nCohen kappa pairwise\nFleiss kappa panel\nthresholds: 0.61 OK; under 0.41 recalibrate] -.-> V
```

### Figure S2 — Multi-model consensus pipeline for inductive thematic analysis

```mermaid
flowchart TB
    C[126-record corpus]
    C --> R1[deepseek-v4-flash run 1]
    C --> R2[deepseek-v4-flash run 2]
    C --> R3[kimi-k2-turbo-preview run 1]
    C --> R4[kimi-k2-turbo-preview run 2]
    C --> R5[openai_gpt-5.4-mini run 1]
    C --> R6[openai_gpt-5.4-mini run 2]
    R1 --> TX[Pool of run-level themes\n label, definition, subthemes]
    R2 --> TX
    R3 --> TX
    R4 --> TX
    R5 --> TX
    R6 --> TX
    TX --> EMB[Embedding\nall-MiniLM-L6-v2\n384-d L2-normalised]
    EMB --> MBM[Mutual best-match graph\ncosine geq 0.62 AND mutual nearest neighbour]
    MBM --> CC[Connected components]
    CC --> SUP[Support per component\n= number of distinct runs]
    SUP -->|support geq 4 of 6| KEEP[Retained consensus theme]
    SUP -->|support under 4 of 6| DROP[Discarded]
    KEEP --> MED[Medoid label\ntheme closest to centroid]
    MED --> TIER[Robustness tier]
    TIER -->|3 of 3 families| U[Universal -- High]
    TIER -->|2 of 3 families| MAJ[Majority -- Medium]
    TIER -->|1 of 3 families| ID[Idiosyncratic -- Low]
    U --> A[Article assignment\ncosine of article embedding\nto each medoid]
    MAJ --> A
    ID --> A
    A --> OUT[15 themes\n2 universal + 3 majority + 10 idiosyncratic\n126 articles assigned]
    REP[Reproducibility check\nlabel cosine geq 0.85\ndefinition cosine geq 0.80\ntheme count difference leq 2] -.-> OUT
```

### Figure S3 — Research Dynamics Manifold (RDM) construction

```mermaid
flowchart LR
    subgraph INPUT[Per-article inputs]
        E1[Price Index]
        E2[Kleinberg burst]
        E3[Keyword novelty]
        I1[MNCS]
        I2[FWCI]
        I3[Citation velocity]
        I4[Social attention]
        S1[Betweenness on coupling network]
        S2[Interdisciplinarity]
        S3[Collaboration]
        S4[Sigma index]
    end
    E1 --> NE[E -- Emergence\n0.40 Price + 0.35 burst + 0.25 novelty\npercentile-normalised]
    E2 --> NE
    E3 --> NE
    I1 --> NI[I -- Impact\nsub-linear power mean alpha = 0.5\nof MNCS, FWCI, velocity, social]
    I2 --> NI
    I3 --> NI
    I4 --> NI
    S1 --> NS[S -- Connectivity\n0.30 betweenness + 0.25 interdisciplinarity\n+ 0.20 collaboration + 0.25 sigma]
    S2 --> NS
    S3 --> NS
    S4 --> NS
    NE --> R[RDM score = norm2 E I S divided by sqrt 3 in 0 1]
    NI --> R
    NS --> R
    R --> OCT[Octant assignment using corpus medians on E, I, S]
    OCT --> A1[Paradigm Shifters]
    OCT --> A2[Viral Novelties]
    OCT --> A3[Emerging Bridges]
    OCT --> A4[Isolated Seeds]
    OCT --> A5[Established Pillars]
    OCT --> A6[Canonical Isolates]
    OCT --> A7[Silent Connectors]
    OCT --> A8[Peripheral Works]
```

### Figure S4 — Cross-phase triangulation flow

```mermaid
flowchart TB
    subgraph PHASES[Analytical streams]
        P1[Descriptive bibliometrics\nCAGR, Bradford, h-index]
        P2[Intellectual structure\nco-citation, sigma, Kleinberg]
        P3[Social structure\nSCP MCP, country, Lotka]
        P4[Conceptual structure\nkeyword co-occurrence + Callon]
        P5[Inductive themes\nmulti-model consensus]
        P6[Field-normalised impact\nFWCI, MNCS, Price, Beauty, CSS, CR]
        P7[RDM E I S octants]
        P8[Structural gap map]
    end
    P1 --> T[Triangulation engine\ncross-reference findings by ID\nsum convergent evidence]
    P2 --> T
    P3 --> T
    P4 --> T
    P5 --> T
    P6 --> T
    P7 --> T
    P8 --> T
    T --> SC[Synthesis with grounding check\n34 of 34 IDs verified\n0 hallucinated]
    SC --> R[Cross-cutting findings\ntriangulation score = number of convergent streams]
    R --> RES[Results sections 1 to 10]
```

## S5. Detailed result tables

This section reports the result tables underlying main-text Results §§1–9. Three tables are retained in the main text (Table 1, top-cited articles; Table 2, strategic thematic clusters; Table 3, the pedagogical reading); the tables below carry the remaining detail and are referenced from the main text as "(see Supplementary S5, Table S#)".

### Table S1 — Annual production and Relative Research Interest (RRI) — main text §1

| Year | Articles | RRI |
|------|----------|-----|
| 2018 | 3  | 0.024 |
| 2019 | 2  | 0.016 |
| 2020 | 2  | 0.016 |
| 2021 | 6  | 0.048 |
| 2022 | 9  | 0.071 |
| 2023 | 14 | 0.111 |
| 2024 | 25 | 0.198 |
| 2025 | 41 | 0.325 |
| 2026 | 24 | 0.191 |

### Table S2 — Top sigma (Σ) nodes, CiteSpace — main text §2

| Rank | Reference | Burstness | Betweenness | Σ |
|---|---|---|---|---|
| 1 | Radianti et al. (2019) — Systematic review of immersive VR for higher education | 6.00 | 0.0100 | 1.0616 |
| 2 | di Lanzo (2020) — Review of VR in engineering education | 4.00 | 0.0135 | 1.0550 |
| 3 | Liljaniemi & Paavilainen (2020) — Digital twin in engineering education \cite{Liljaniemi2020} | 9.00 | 0.0056 | 1.0514 |
| 4 | Guc (2021) — Digital twin-enabled remote mechatronics learning | 3.00 | 0.0137 | 1.0416 |
| 5 | Sepasgozar (2020) — Digital twin and web-based virtual gaming | 6.00 | 0.0042 | 1.0254 |
| 6 | Kritzinger (2018) — Digital twin in manufacturing | 7.00 | 0.0032 | 1.0224 |
| 7 | Tao (2019) — Digital twin in industry: state of the art | 7.00 | 0.0023 | 1.0164 |
| 8 | Grieves (2016) — Digital twin: mitigating unpredictable, undesirable | 7.00 | 0.0014 | 1.0101 |

Highly cited generic methodological works (e.g., *G\*Power* by Faul et al. 2007 or *ResNet* by He et al. 2015), although present in citation logs, do not appear among the sigma ranking, the pivot nodes or the cluster cores; they are transversal methodological references rather than foundational works of the digital-twin-in-education field.

### Table S3 — Top countries by output, with SCP/MCP profile and citation impact — main text §3

| Country | Articles | SCP | MCP | MCP% | Citations | Avg. cites |
|---------|---------|-----|-----|------|-----------|------------|
| China | 21 | 20 | 1 | 5% | 34 | 1.6 |
| United States | 19 | 14 | 5 | 26% | 147 | 7.7 |
| Germany | 10 | 7 | 3 | 30% | 72 | 7.2 |
| Italy | 9 | 6 | 3 | 33% | 21 | 2.3 |
| Spain | 8 | 4 | 4 | 50% | 63 | 7.9 |
| Mexico | 6 | 4 | 2 | 33% | 23 | 3.8 |
| Canada | 5 | 2 | 3 | 60% | 10 | 2.0 |
| Greece | 4 | 2 | 2 | 50% | 76 | 19.0 |
| Finland | 4 | 4 | 0 | 0% | 148 | 37.0 |
| Australia | 3 | 2 | 1 | 33% | 40 | 13.3 |

### Table S4 — Top Outgrowers (CR Index) — main text §5

| Article | Year | CR | Citations |
|---|---|---|---|
| Innovative digital manufacturing curriculum \cite{Promyoo2019} | 2019 | 0.600 | 46 |
| Implementation of "digital twin" in project-based education | 2018 | 0.583 | 30 |
| Digital twins enabled remote mechatronics laboratory | 2021 | 0.576 | 33 |
| Industry 4.0 trends in the teaching process | 2022 | 0.444 | 8 |
| Remote Laboratory as an Educational Tool in Robotics | 2022 | 0.438 | 16 |
| Digital Twinning and Remote Engineering for Immersive Embedded Systems | 2023 | 0.345 | 16 |

### Table S5 — Research Dynamics Manifold: archetype distribution — main text §9

Descriptive statistics on the 126 articles: E (mean 0.500, median 0.514, σ 0.107), I (mean 0.467, median 0.479, σ 0.183), S (mean 0.500, median 0.500, σ 0.158), RDM (mean 0.502, median 0.492, σ 0.104, max 0.761).

| Archetype | N | % | Profile and exemplar articles |
|---|---|---|---|
| Silent Connectors | 25 | 19.8 | High connectivity, low novelty and impact; e.g. Rigó et al. (2026), Speicher et al. (2026), Norambuena et al. (2025) \cite{Rigo2026,Speicher2026,Norambuena2025b} |
| Paradigm Shifters | 24 | 19.0 | High on all three axes; Fuertes et al. (RDM 0.761), Liljaniemi & Paavilainen (0.759), Mourtzis et al. (0.724), Boltsi et al. (0.724), Ortiz et al. (0.700) \cite{Fuertes2021,Liljaniemi2020,Mourtzis2022,Boltsi2025,Ortiz2025a} |
| Viral Novelties | 17 | 13.5 | High emergence and impact, low connectivity |
| Established Pillars | 16 | 12.7 | High impact and connectivity, low emergence |
| Peripheral Works | 15 | 11.9 | Low on all three axes |
| Emerging Bridges | 13 | 10.3 | Moderate–high emergence and connectivity, low impact; Kwateng & Leong (2026), Pan et al. (2022), Cuiffi et al. (2021) \cite{Kwateng2026,Pan2022,Cuiffi2021} |
| Isolated Seeds | 10 | 7.9 | High novelty, low connectivity and impact |
| Canonical Isolates | 6 | 4.8 | High impact, low emergence and connectivity |

## S6. Full inductive theme taxonomy (15 themes)

The inductive thematic analysis (Supplementary S2) produced 15 consensus themes, stratified by robustness tier — *universal* (all three model families; High robustness), *majority* (two of three families; Medium) and *idiosyncratic* (a single family; Low). The main-text Results §4 discusses the 2 universal and 3 majority themes; the table below reports all 15.

| # | Theme | Tier (families) | ≈ Studies | Definition |
|---|---|---|---|---|
| 1 | Digital Twins in Automation and Manufacturing Education | universal (3/3) | ≈ 98 | Digital twins for teaching automation, smart manufacturing and cyber-physical systems through virtual replicas of production lines and factories, for practical Industry 4.0/5.0 training. |
| 2 | Immersive VR/AR Twin Experiences | universal (3/3) | ≈ 16 | Virtual or augmented reality merged with digital twins to create immersive, interactive learning spaces emphasising real-time synchronisation and spatial understanding. |
| 3 | Cybersecurity and security education | majority (2/3) | ≈ 5 | Digital twins and simulation environments for cybersecurity training, threat understanding and controlled attack/defence practice. |
| 4 | Built-Environment & Heritage Education | majority (2/3) | ≈ 7 | HBIM, 3D surveying and AR used to build digital twins of historical or new buildings for architectural, mechanical-electrical-plumbing and conservation teaching. |
| 5 | Virtual–physical synchronization and real-time feedback loops | majority (2/3) | — | Linking physical systems to virtual models through real-time data exchange, sensor integration, bidirectional mapping, telemetry and feedback loops for monitoring, prediction and validation. |
| 6 | Interdisciplinary and Systems Engineering Approach | idiosyncratic (1/3) | — | Collaboration across engineering disciplines and between academia and industry, adopting a model-based systems-engineering perspective on complex, interconnected problems. |
| 7 | Pedagogical Approaches and Learning Outcomes | idiosyncratic (1/3) | — | Active, student-centred pedagogies (project-based, experiential, blended) aimed at improving motivation, retention, practical skills and satisfaction. |
| 8 | Student engagement and learning outcomes | idiosyncratic (1/3) | — | Learner-centred claims that digital-twin and VR approaches improve motivation, engagement, usability, self-efficacy, understanding and performance. |
| 9 | Digital workflows for documentation, modeling and verification | idiosyncratic (1/3) | — | Workflow-oriented studies moving from surveying and documentation to digital modelling and validation, checking interoperability and data preservation across stages. |
| 10 | Human-centered and socially oriented pedagogy | idiosyncratic (1/3) | — | Human-centred, socially oriented or emotionally attentive teaching approaches (human factors, shared authority, human–machine collaboration). |
| 11 | Simulation, virtual commissioning and digital prototyping | idiosyncratic (1/3) | — | Simulation models, virtual prototypes and virtual commissioning used to test, validate and refine systems before or alongside physical deployment. |
| 12 | Simulation-Driven Design & Systems Education | idiosyncratic (1/3) | — | Pedagogy centred on simulation tools, product-lifecycle management and systems-engineering lifecycles to teach cross-domain design and lifecycle thinking. |
| 13 | AI-Enhanced Automatic Assessment & Personalisation | idiosyncratic (1/3) | — | AI, machine learning or generative models embedded in digital twins to auto-evaluate experiments, give instant feedback, adapt difficulty and monitor learner emotion. |
| 14 | Project-Based Learning with Real Products & CAx/PLM Integration | idiosyncratic (1/3) | — | Curricula in which student teams design, simulate and build a real physical artifact through an integrated CAx/PLM tool chain. |
| 15 | Ideological-Political Integration in Engineering Courses | idiosyncratic (1/3) | — | Embedding values, ethics and national strategic perspectives within technical engineering curricula. |

Themes 5–15 received a single best-matching membership assignment per article and are reported without a robust study count; their reliability is conveyed by the consensus tier. The 10 idiosyncratic-tier themes (6–15) should be read as exploratory, single-family signals rather than as established research fronts (see Supplementary S2 for the consensus design).

## S7. Triangulation, safeguards and extended limitations

This section reports in full the triangulation procedure and safeguards summarized in the main-text *Methodology*, and the extended limitations of which the main-text Discussion §5 retains a condensed paragraph.

### S7.1 Cross-phase triangulation and safeguards

Triangulation was conducted across descriptive bibliometrics, co-citation structure, keyword mapping, inductive thematic analysis, research-front detection, field-normalized impact, RDM archetypes and the structural gap map. A pattern was considered stronger when it appeared across more than one analytical stream; the *triangulation score* of each finding was operationalized as the count of distinct phases producing converging evidence. Themes with low model-family support, weak keyword evidence and limited network presence were reported as exploratory signals.

Several safeguards were used to limit overinterpretation. First, the Digital Twin construct was defined strictly to reduce conceptual inflation. Second, uncertain screening cases were not automatically excluded, which allowed human review to recover relevant studies whose abstracts were incomplete. Third, metadata incompleteness was explicitly considered when interpreting collaboration, funding and impact patterns. Fourth, inductive themes were evaluated through reproducibility across model families rather than a single run. Fifth, a synthesis-stage **grounding check** verified that every cross-phase claim referenced an identifier that existed in the underlying analytical outputs; in the present study the synthesis stage achieved a grounding score of 1.00 (34/34 cross-phase identifiers verified, 0 hallucinated). Finally, all bibliometric and thematic results were interpreted as properties of the final 126-record corpus, not as exhaustive claims about all possible Digital Twin education research.

### S7.2 Extended limitations

Five categories of limitations should accompany the interpretation of the results.

First, **corpus coverage**. Five databases were queried (Scopus, Web of Science, IEEE, EBSCO and Dimensions), but PubMed coverage of the corpus was 0 % and conference proceedings indexed only in non-queried venues may be under-represented. This is a structural property of the search design, not a flaw, but it should temper claims about adjacent areas such as medical or biomedical engineering education.

Second, **language and geographic biases**. The corpus is 86.5 % English (109 records under "English" plus 9 under "en"; 3 Chinese, 1 Russian), and the intra-corpus Leiden bias-detection routines flagged language, geographic and document-type biases. The high concentration of single-country publications in China (21/126) and the absence of MCP partners for several of the highest-impact countries (Finland 0 % MCP, France 0 %, Russia 0 %) further restrict generalizability.

Third, **affiliation completeness**. Country-level affiliation metadata were complete for 112/126 articles; the reported MCP rate of 17.9 % refers to these 112 classifiable articles. Substantive cross-institutional collaborations involving industry or interdepartmental coordination (such as the tripartite design reported by Vásquez-López et al. \cite{VasquezLopez2025} or the binational collaboration between Tecnológico de Monterrey and the University of Alberta \cite{VazquezHurtado2024}) are not captured by the binary SCP/MCP indicator.

Fourth, **partial indicator coverage**. Effective N is heterogeneous: FWCI 114/126, MNCS 76/126, Price Index 95/126, Beauty Coefficient 24/126, APC information 22/126, reported sample size 16/126. Each aggregate statistic is reported with its effective N to make this transparent, but several headline numbers (especially population N = 78 and B(T)) rest on small bases.

Fifth, **LLM-assisted procedures**. The inductive thematic structure was produced by a multi-model consensus pipeline across three model families with a 4-of-6 support threshold; the *idiosyncratic* tier (single-family support) is explicitly reported so that the fragility of those signals is visible. Although the synthesis stage was checked for grounding (1.00; 34/34 identifiers verified, 0 hallucinated), latent biases of large language models cannot be ruled out and the corresponding themes should not be treated as on a par with the universal-tier themes.

An *alternative interpretation* worth flagging is that the apparent dominance of manufacturing/automation contexts may partly reflect publication bias toward well-established engineering subfields and toward English-language venues, rather than the actual prevalence of DT pedagogy across all engineering disciplines. The convergence of multiple analytical streams on the same pattern, however, makes this alternative explanation a partial qualification of the headline finding rather than a counter-finding.

## S8. Data and code availability

The corpus, the enriched metadata, the analytical outputs and the figures supporting every
result reported in the manuscript are openly available in a public repository
[repository name and DOI to be registered on acceptance]. The deposit includes:

- the final 126-record corpus and its bibliographic export (`bibliometrix_export.csv`,
  `bibliometrix_export.bib`);
- the PRISMA screening logs and inter-rater agreement records;
- the inductive consensus output (theme taxonomy, article-to-theme assignment,
  reproducibility verification);
- the field-normalized impact, Research Dynamics Manifold and structural-gap result files;
- all figures referenced in the main text and in this Supplementary Material, in editable
  and raster form;
- the co-citation, bibliographic-coupling and keyword co-occurrence network files.

No proprietary data were used. Database-licensed records (Scopus, Web of Science, IEEE,
EBSCO, Dimensions) are released as derived metadata only, consistent with each provider's
terms. The analysis is reproducible from the deposited inputs; the deterministic stages
(consensus meta-clustering, bootstrap confidence intervals) reproduce bit-for-bit under the
fixed seeds documented in S2.

## S9. Supplementary references

This list holds the references cited in this Supplementary Material — chiefly the
methodological sources relocated from the main-text Methods (e.g., the Sigma-index and
Beauty-Coefficient sources in S3) — so that they do not count toward the journal's
8,000-word limit. References cited in both the main text and the Supplementary Material
also appear in the main reference list.

::: {#refs}
:::
