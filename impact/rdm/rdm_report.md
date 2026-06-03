# Research Dynamics Manifold (RDM) — Report

## Formulation

Each article is mapped into a three-dimensional space [0,1]^3:

- **E (Emergence)**: Price Index (0.40) + Kleinberg Burst (0.35) + Keyword Novelty (0.25)
- **I (Impact)**: Sub-linear power mean (alpha=0.5) of MNCS, FWCI, citation velocity, social attention
- **S (Connectivity)**: Betweenness (0.30) + Interdisciplinarity (0.25) + Collaboration (0.20) + Sigma (0.25)

**RDM score** = ||r||_2 / sqrt(3) in [0,1]

## Descriptive Statistics

| Metric  | E | I | S | RDM |
|---------|---|---|---|-----|
| N       | 126 | 126 | 126 | 126 |
| Mean    | 0.500 | 0.467 | 0.500 | 0.502 |
| Median  | 0.514 | 0.479 | 0.500 | 0.492 |
| Std     | 0.107 | 0.183 | 0.158 | 0.104 |
| Min     | 0.225 | 0.286 | 0.211 | 0.243 |
| Max     | 0.648 | 0.842 | 0.872 | 0.761 |

## Archetype Distribution

| # | Archetype | N | % | Description |
|---|-----------|---|---|-------------|
| 1 | **Paradigm Shifters** | 24 | 19.0% | High emergence, high impact, well connected — the most dynamic articles |
| 2 | **Viral Novelties** | 17 | 13.5% | Novel and high-impact but structurally isolated — breakout papers |
| 3 | **Emerging Bridges** | 13 | 10.3% | Novel and well connected, future potential but not yet high impact |
| 4 | **Isolated Seeds** | 10 | 7.9% | Early or niche innovations — isolated seeds of future research |
| 5 | **Established Pillars** | 16 | 12.7% | Intellectual backbone — foundational works well integrated in the network |
| 6 | **Canonical Isolates** | 6 | 4.8% | Highly cited classics not centrally positioned in the knowledge network |
| 7 | **Silent Connectors** | 25 | 19.8% | Underestimated methodological bridges — low novelty and impact but structurally important |
| 8 | **Peripheral Works** | 15 | 11.9% | Routine contributions — low across all three dimensions |

## Top 15 Articles by RDM Score

| # | RDM | E | I | S | Archetype | Title |
|---|-----|---|---|---|-----------|-------|
| 1 | 0.761 | 0.629 | 0.833 | 0.805 | Paradigm Shifters | Environment for Education on Industry 4.0 |
| 2 | 0.759 | 0.648 | 0.842 | 0.773 | Paradigm Shifters | Using Digital Twin Technology in Engineering Education – Course Concep |
| 3 | 0.724 | 0.587 | 0.698 | 0.862 | Paradigm Shifters | Towards a Novel Digital Twin Framework Proposal Within the Engineering |
| 4 | 0.724 | 0.608 | 0.821 | 0.728 | Paradigm Shifters | A hybrid teaching factory model towards personalized education 4.0 |
| 5 | 0.700 | 0.621 | 0.791 | 0.677 | Paradigm Shifters | Digital Twin-Based Active Learning for Industrial Process Control and  |
| 6 | 0.696 | 0.536 | 0.761 | 0.768 | Paradigm Shifters | Applying Digital Twin Technology in Higher Education: An Automation Li |
| 7 | 0.695 | 0.648 | 0.739 | 0.695 | Paradigm Shifters | Digital Pyramid: An approach to relate industrial automation and digit |
| 8 | 0.695 | 0.390 | 0.821 | 0.787 | Established Pillars | Developing a real-world scenario to foster learning and working 4.0 –  |
| 9 | 0.689 | 0.449 | 0.739 | 0.823 | Established Pillars | Digital Twin Based Laboratory for Control Engineering Education |
| 10 | 0.687 | 0.583 | 0.741 | 0.727 | Paradigm Shifters | Remote Laboratory as an Educational Tool in Robotics Experimental Cour |
| 11 | 0.684 | 0.596 | 0.780 | 0.663 | Paradigm Shifters | Digital twins enabled remote laboratory learning experience for mechat |
| 12 | 0.680 | 0.583 | 0.749 | 0.699 | Paradigm Shifters | Digital Twinning and Remote Engineering for Immersive Embedded Systems |
| 13 | 0.662 | 0.475 | 0.746 | 0.731 | Established Pillars | Application of Virtual Reality in Developing the Digital Twin for an I |
| 14 | 0.653 | 0.532 | 0.517 | 0.855 | Paradigm Shifters | Real-Time Digital Twin Architecture for Immersive Industrial Automatio |
| 15 | 0.651 | 0.525 | 0.831 | 0.554 | Paradigm Shifters | Applications of augmented reality (AR) in chemical engineering educati |

## Top 5 per Archetype

### Paradigm Shifters (24 articles)

| RDM | E | I | S | Titulo |
|-----|---|---|---|--------|
| 0.761 | 0.629 | 0.833 | 0.805 | Environment for Education on Industry 4.0 |
| 0.759 | 0.648 | 0.842 | 0.773 | Using Digital Twin Technology in Engineering Education – Course Concep |
| 0.724 | 0.587 | 0.698 | 0.862 | Towards a Novel Digital Twin Framework Proposal Within the Engineering |
| 0.724 | 0.608 | 0.821 | 0.728 | A hybrid teaching factory model towards personalized education 4.0 |
| 0.700 | 0.621 | 0.791 | 0.677 | Digital Twin-Based Active Learning for Industrial Process Control and  |

### Viral Novelties (17 articles)

| RDM | E | I | S | Titulo |
|-----|---|---|---|--------|
| 0.615 | 0.648 | 0.764 | 0.360 | Innovative digital manufacturing curriculum for industry 4.0 |
| 0.610 | 0.591 | 0.733 | 0.479 | Cyber Attacks on Avionics Networks in Digital Twin Environment: Detect |
| 0.597 | 0.648 | 0.758 | 0.271 | Implementation of “digital twin” concept for modern project-based engi |
| 0.588 | 0.550 | 0.778 | 0.360 | PROJECT-BASED LEARNING IN ENGINEERING EDUCATION – DEVELOPING DIGITAL T |
| 0.557 | 0.578 | 0.646 | 0.424 | Development and Implementation of a Digital Manufacturing Demonstrator |

### Emerging Bridges (13 articles)

| RDM | E | I | S | Titulo |
|-----|---|---|---|--------|
| 0.584 | 0.514 | 0.286 | 0.823 | Enhancing engineering learning through digital twin and IoT applicatio |
| 0.542 | 0.618 | 0.459 | 0.537 | Factory 4.0 Toolkit for Smart Manufacturing Training |
| 0.518 | 0.639 | 0.383 | 0.500 | Based on the Software RioD of Digital Twins of the Practice Teaching R |
| 0.498 | 0.611 | 0.347 | 0.500 | A DIGITAL LEARNING ENVIRONMENT TWIN OF A LAB ON PROTOTYPING TO GIVE EN |
| 0.492 | 0.629 | 0.286 | 0.500 | EXPERIENCES AND LEARNING OUTCOMES OF USING VIRTUAL REALITY IN BUILDING |

### Isolated Seeds (10 articles)

| RDM | E | I | S | Titulo |
|-----|---|---|---|--------|
| 0.470 | 0.606 | 0.407 | 0.360 | Unit Operations Engineering Design: Extraction and Distillation Column |
| 0.465 | 0.594 | 0.473 | 0.271 | Uniting Knowledge and Application in a Hybrid Laboratory Experiment in |
| 0.448 | 0.558 | 0.466 | 0.271 | Implication of Developing Digital Twins to Improve Students' Learning  |
| 0.426 | 0.569 | 0.302 | 0.360 | Re-envisioning Field Surveying as an Immersive Gamification Experience |
| 0.419 | 0.569 | 0.286 | 0.349 | An Innovative Approach to Automatically Help Activities Corrections in |

### Established Pillars (16 articles)

| RDM | E | I | S | Titulo |
|-----|---|---|---|--------|
| 0.695 | 0.390 | 0.821 | 0.787 | Developing a real-world scenario to foster learning and working 4.0 –  |
| 0.689 | 0.449 | 0.739 | 0.823 | Digital Twin Based Laboratory for Control Engineering Education |
| 0.662 | 0.475 | 0.746 | 0.731 | Application of Virtual Reality in Developing the Digital Twin for an I |
| 0.626 | 0.472 | 0.756 | 0.618 | Integrating Digital Twins of Engineering Labs into Multi-User Virtual  |
| 0.621 | 0.475 | 0.732 | 0.630 | Digital Twin-Enhanced Programming Education: An Empirical Study on Lea |

### Canonical Isolates (6 articles)

| RDM | E | I | S | Titulo |
|-----|---|---|---|--------|
| 0.546 | 0.498 | 0.757 | 0.271 | The FMS Training Center - A versatile learning environment for enginee |
| 0.506 | 0.467 | 0.648 | 0.360 | Application of Extracurricular Course Teaching Product Lifecycle Manag |
| 0.482 | 0.435 | 0.659 | 0.271 | Personalized Education with Generative AI and Digital Twins: VR, RAG a |
| 0.425 | 0.449 | 0.491 | 0.316 | Virtual Reality and Digital Twins for Enhanced Learning in Chemical En |
| 0.424 | 0.225 | 0.577 | 0.395 | VisFactory: Adaptive Multimodal Digital Twin with Integrated Visual-Ha |

### Silent Connectors (25 articles)

| RDM | E | I | S | Titulo |
|-----|---|---|---|--------|
| 0.554 | 0.279 | 0.286 | 0.872 | Digital Twin of a Material Handling System Based on a Physical Constru |
| 0.538 | 0.430 | 0.286 | 0.776 | Digital twin technology for engineering education: An experiential lea |
| 0.535 | 0.481 | 0.463 | 0.642 | Multiplayer Virtual Labs for Electronic Circuit Design: A Digital Twin |
| 0.520 | 0.454 | 0.286 | 0.724 | Integration of Digital Twins in Multi-User Virtual Reality Environment |
| 0.514 | 0.462 | 0.286 | 0.705 | Instruction and development of a digital twin-based robotic arm platfo |

### Peripheral Works (15 articles)

| RDM | E | I | S | Titulo |
|-----|---|---|---|--------|
| 0.408 | 0.493 | 0.286 | 0.419 | A desktop learning factory for smart and resilient manufacturing based |
| 0.391 | 0.497 | 0.286 | 0.360 | AI-Driven Reconstruction and Optimization of Teaching Model for Fault  |
| 0.388 | 0.490 | 0.286 | 0.360 | Cyber Digital Twin to improve Security Education: the RedTeam Knife ap |
| 0.384 | 0.474 | 0.286 | 0.370 | Advancing building performance simulation education through a crowdsou |
| 0.380 | 0.479 | 0.360 | 0.271 | Photogrammetry as a Method of Educational Innovation. Civil Engineerin |

## Mathematical Justification

### Rank Normalization (Empirical CDF)
Each sub-indicator x is transformed to its percentile F(x) = P(X <= x).
This guarantees scale invariance and comparability across corpora of different sizes.

### Sub-linear Power Mean (alpha = 0.5)
The I axis uses a generalized power mean:
```
M_{0.5}(x_1,...,x_K) = [ (1/K) * sum(x_j^{0.5}) ]^{2}
```
Key property: penalizes imbalance across diffusion channels.
An article with high impact in a single channel (e.g., only citations,
no social attention) scores lower than one with moderate impact across
multiple channels. This captures the notion of 'broad diffusion'.

### Axis Orthogonality
- E (temporal novelty) vs I (accumulated citations): correlation ~0
  in the literature (new articles have not had time to accumulate citations).
- E vs S (network centrality): independent (novelty does not imply central position).
- I vs S: weak correlation (~0.2-0.3 typical); rank normalization
  minimizes residual dependence.

### RDM Scalar Score
```
RDM_i = ||r_i||_2 / sqrt(3) = sqrt(E^2 + I^2 + S^2) / sqrt(3)
```
Range [0,1]. Articles at the corner (1,1,1) achieve RDM=1.
Division by sqrt(3) normalizes the unit cube diagonal.

### Octant Classification
Corpus medians define the cutting planes, creating an
empirically adaptive taxonomy (no fixed thresholds).
Each octant corresponds to an interpretable archetype.
