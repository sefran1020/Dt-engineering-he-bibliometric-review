"""Fase 5c: Triangulacion bibliometrico-altmetrica.

Compara densidad de acoplamiento bibliografico por cluster con atencion
altmetrica/social. Identifica discrepancias entre impacto academico y
visibilidad social.
"""
from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from pathlib import Path

import networkx as nx

from config import OUTPUT_DIR

logger = logging.getLogger("bibliometrico.bib_alt_tri")


def _get_social_score(article: dict) -> float:
    """Extract social/altmetric score from article, using Altmetric or Crossref Event Data.

    Priority: Altmetric score > Crossref Event Data total events.
    Returns 0 if neither is available.
    """
    # Try Altmetric first
    alt = article.get("altmetric", {}) or {}
    if isinstance(alt, dict):
        score = alt.get("score", 0) or alt.get("altmetric_score", 0) or 0
        if score:
            return float(score)

    # Fallback to Crossref Event Data
    event_total = article.get("event_total", 0) or 0
    if event_total:
        return float(event_total)

    return 0.0



BIB_ALT_TRI_DIR = OUTPUT_DIR / "bib_alt_triangulation"


def compute_cluster_coupling_density(
    G: nx.Graph, partition: dict
) -> dict[int, dict]:
    """Calcula densidad de acoplamiento bibliografico por cluster/comunidad.

    Args:
        G: Grafo de acoplamiento bibliografico.
        partition: Dict {nodo: community_id}.

    Returns:
        Dict {community_id: {n_nodes, n_edges, density, mean_weight}}.
    """
    if not partition:
        return {}

    clusters: dict[int, list] = defaultdict(list)
    for node, comm in partition.items():
        clusters[comm].append(node)

    results = {}
    for comm_id, nodes in clusters.items():
        subgraph = G.subgraph(nodes)
        n_nodes = subgraph.number_of_nodes()
        n_edges = subgraph.number_of_edges()
        density = nx.density(subgraph) if n_nodes > 1 else 0

        weights = [d.get("weight", 1) for _, _, d in subgraph.edges(data=True)]
        mean_weight = sum(weights) / len(weights) if weights else 0

        results[comm_id] = {
            "n_nodes": n_nodes,
            "n_edges": n_edges,
            "density": round(density, 4),
            "mean_weight": round(mean_weight, 2),
        }

    return results


def compute_cluster_altmetric_profile(
    cluster_articles: list[dict],
) -> dict:
    """Calcula perfil altmetrico de un cluster de articulos.

    Returns:
        Dict con metricas agregadas: mean_altmetric, mean_citations,
        n_with_altmetric, etc.
    """
    altmetric_scores = []
    citation_counts = []
    mendeley_counts = []

    for a in cluster_articles:
        cites = a.get("cited_by_count", 0) or 0
        citation_counts.append(cites)

        # Try multiple social data locations (Altmetric or Crossref Event Data)
        score = _get_social_score(a)
        alt = a.get("altmetric", {}) or {}
        mendeley = 0
        if isinstance(alt, dict):
            mendeley = alt.get("mendeley", 0) or alt.get("readers", {}).get("mendeley", 0) or 0

        if score:
            altmetric_scores.append(score)
        if mendeley:
            mendeley_counts.append(mendeley)

    n = len(cluster_articles)
    return {
        "n_articles": n,
        "mean_citations": round(sum(citation_counts) / n, 2) if n else 0,
        "total_citations": sum(citation_counts),
        "mean_altmetric": round(sum(altmetric_scores) / len(altmetric_scores), 2) if altmetric_scores else 0,
        "n_with_altmetric": len(altmetric_scores),
        "mean_mendeley": round(sum(mendeley_counts) / len(mendeley_counts), 2) if mendeley_counts else 0,
    }


def compute_citation_altmetric_correlation(articles: list[dict]) -> dict:
    """Calcula correlacion entre citas y score altmetrico.

    Usa Spearman (rank) y Pearson si scipy disponible.
    Degradacion elegante si no hay datos altmetricos.

    Returns:
        Dict con coeficientes de correlacion y metadata.
    """
    pairs = []
    for a in articles:
        cites = a.get("cited_by_count", 0) or 0
        score = _get_social_score(a)
        if score > 0:
            pairs.append((cites, score))

    result = {
        "n_pairs": len(pairs),
        "has_altmetric_data": len(pairs) > 0,
    }

    if len(pairs) < 5:
        result["note"] = (
            "Insufficient social impact data for correlation analysis. "
            "Run Crossref Event Data (Phase 1l) or enable Altmetric (--enable-altmetric)."
        )
        return result

    cites_list = [p[0] for p in pairs]
    alt_list = [p[1] for p in pairs]

    try:
        from scipy import stats

        spearman_r, spearman_p = stats.spearmanr(cites_list, alt_list)
        pearson_r, pearson_p = stats.pearsonr(cites_list, alt_list)

        result["spearman"] = {
            "r": round(spearman_r, 4),
            "p_value": round(spearman_p, 6),
            "significant": spearman_p < 0.05,
        }
        result["pearson"] = {
            "r": round(pearson_r, 4),
            "p_value": round(pearson_p, 6),
            "significant": pearson_p < 0.05,
        }
    except ImportError:
        logger.warning("scipy not available, skipping correlation analysis")
        result["note"] = "scipy not available for correlation"
    except Exception as e:
        logger.warning(f"Correlation analysis failed: {e}")

    return result


def identify_attention_discrepancies(
    densities: dict[int, dict],
    altmetric_profiles: dict[int, dict],
    articles: list[dict],
) -> dict:
    """Identifica discrepancias entre coupling y atencion social.

    Detecta:
    - Alta densidad coupling + baja atencion social (oportunidades)
    - Baja densidad coupling + alta atencion social (hype sin base)

    Returns:
        Dict con discrepancias identificadas.
    """
    discrepancies = {
        "high_coupling_low_attention": [],
        "low_coupling_high_attention": [],
        "article_level": [],
    }

    if not densities or not altmetric_profiles:
        return discrepancies

    # Cluster-level analysis
    all_densities = [d["density"] for d in densities.values() if d["density"] > 0]
    all_alt_means = [p["mean_altmetric"] for p in altmetric_profiles.values() if p["mean_altmetric"] > 0]

    if not all_densities:
        return discrepancies

    median_density = sorted(all_densities)[len(all_densities) // 2] if all_densities else 0
    median_alt = sorted(all_alt_means)[len(all_alt_means) // 2] if all_alt_means else 0

    for comm_id in densities:
        d = densities[comm_id]
        p = altmetric_profiles.get(comm_id, {})

        if d["density"] > median_density and p.get("mean_altmetric", 0) < median_alt:
            discrepancies["high_coupling_low_attention"].append({
                "cluster": comm_id,
                "density": d["density"],
                "mean_altmetric": p.get("mean_altmetric", 0),
                "n_articles": d["n_nodes"],
            })
        elif d["density"] < median_density and p.get("mean_altmetric", 0) > median_alt:
            discrepancies["low_coupling_high_attention"].append({
                "cluster": comm_id,
                "density": d["density"],
                "mean_altmetric": p.get("mean_altmetric", 0),
                "n_articles": d["n_nodes"],
            })

    # Article-level: high cites but no altmetric attention (or vice versa)
    cites_sorted = sorted(
        [a.get("cited_by_count", 0) or 0 for a in articles], reverse=True
    )
    cite_threshold = cites_sorted[len(cites_sorted) // 4] if cites_sorted else 0  # top 25%

    for a in articles:
        cites = a.get("cited_by_count", 0) or 0
        alt_score = _get_social_score(a)

        if cites >= cite_threshold and cites > 0 and alt_score == 0:
            discrepancies["article_level"].append({
                "key": a.get("key", ""),
                "type": "high_cites_no_social",
                "citations": cites,
                "social_score": alt_score,
            })
        elif cites == 0 and alt_score > 0:
            discrepancies["article_level"].append({
                "key": a.get("key", ""),
                "type": "no_cites_high_social",
                "citations": cites,
                "social_score": alt_score,
            })

    # Limit article-level to top 20
    discrepancies["article_level"] = discrepancies["article_level"][:20]

    return discrepancies


def _generate_plotly_visualizations(
    articles: list[dict],
    densities: dict[int, dict],
    altmetric_profiles: dict[int, dict],
    output_dir: Path,
) -> int:
    """Genera visualizaciones Plotly si disponible.

    Returns:
        Numero de charts generados.
    """
    charts = 0
    try:
        import plotly.graph_objects as go
        import plotly.express as px
    except ImportError:
        logger.warning("Plotly not available, skipping triangulation charts")
        return 0

    # 1. Scatter: Citations vs Social Score (Altmetric or Event Data)
    cites = []
    alt_scores = []
    labels = []
    for a in articles:
        c = a.get("cited_by_count", 0) or 0
        s = _get_social_score(a)
        if c > 0 or s > 0:
            cites.append(c)
            alt_scores.append(s)
            labels.append(a.get("key", "")[:30])

    if len(cites) > 3:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=cites, y=alt_scores,
            mode="markers",
            text=labels,
            marker=dict(size=8, opacity=0.6, color="steelblue"),
            hovertemplate="<b>%{text}</b><br>Citations: %{x}<br>Altmetric: %{y}<extra></extra>",
        ))
        fig.update_layout(
            title="Citations vs Altmetric Score",
            xaxis_title="Citations",
            yaxis_title="Altmetric Score",
            template="plotly_white",
        )
        fig.write_html(str(output_dir / "citations_vs_altmetric.html"))
        charts += 1

    # 2. Heatmap: Clusters x Dimensions
    if densities and altmetric_profiles:
        cluster_ids = sorted(densities.keys())
        if cluster_ids:
            dims = ["Coupling Density", "Mean Citations", "Mean Altmetric"]
            z_data = []
            for comm_id in cluster_ids:
                d = densities.get(comm_id, {})
                p = altmetric_profiles.get(comm_id, {})
                z_data.append([
                    d.get("density", 0),
                    p.get("mean_citations", 0),
                    p.get("mean_altmetric", 0),
                ])

            fig = go.Figure(data=go.Heatmap(
                z=z_data,
                x=dims,
                y=[f"Cluster {c}" for c in cluster_ids],
                colorscale="Viridis",
                hovertemplate="Cluster %{y}<br>%{x}: %{z:.3f}<extra></extra>",
            ))
            fig.update_layout(
                title="Cluster Profile: Coupling vs Attention",
                template="plotly_white",
            )
            fig.write_html(str(output_dir / "cluster_profile_heatmap.html"))
            charts += 1

    return charts


def run_phase5c(
    articles: list[dict],
    networks: dict,
) -> dict:
    """Ejecuta Fase 5c: Triangulacion bibliometrico-altmetrica.

    Args:
        articles: Lista de articulos enriquecidos.
        networks: Dict de grafos NetworkX (de Phase 3).

    Returns:
        Dict con resultados de triangulacion.
    """
    logger.info("=== FASE 5c: Triangulacion Bibliometrico-Altmetrica ===")
    BIB_ALT_TRI_DIR.mkdir(parents=True, exist_ok=True)

    # Get coupling network and its partition
    G_coupling = networks.get("bibliographic_coupling")
    if G_coupling is None or G_coupling.number_of_nodes() < 3:
        logger.warning("No bibliographic coupling network available, skipping triangulation")
        return {"error": "No coupling network"}

    # Get partition from node attributes
    partition = {}
    for node in G_coupling.nodes():
        comm = G_coupling.nodes[node].get("community")
        if comm is not None:
            partition[node] = comm

    if not partition:
        logger.warning("No community partition found on coupling network")
        return {"error": "No partition"}

    # Build article key -> article lookup
    key_to_article = {a.get("key", ""): a for a in articles}

    # 1. Coupling density by cluster
    densities = compute_cluster_coupling_density(G_coupling, partition)

    # 2. Altmetric profiles by cluster
    cluster_articles: dict[int, list[dict]] = defaultdict(list)
    for node, comm in partition.items():
        a = key_to_article.get(node)
        if a:
            cluster_articles[comm].append(a)

    altmetric_profiles = {}
    for comm_id, arts in cluster_articles.items():
        altmetric_profiles[comm_id] = compute_cluster_altmetric_profile(arts)

    # 3. Citation-altmetric correlation
    correlation = compute_citation_altmetric_correlation(articles)

    # 4. Discrepancies
    discrepancies = identify_attention_discrepancies(
        densities, altmetric_profiles, articles
    )

    # 5. Visualizations
    n_charts = _generate_plotly_visualizations(
        articles, densities, altmetric_profiles, BIB_ALT_TRI_DIR
    )

    results = {
        "cluster_densities": {str(k): v for k, v in densities.items()},
        "cluster_altmetric_profiles": {str(k): v for k, v in altmetric_profiles.items()},
        "correlation": correlation,
        "discrepancies": discrepancies,
        "n_charts": n_charts,
        "n_clusters": len(densities),
        "has_altmetric_data": correlation.get("has_altmetric_data", False),
    }

    # Save results
    try:
        report_path = BIB_ALT_TRI_DIR / "triangulation_report.json"
        report_path.write_text(
            json.dumps(results, indent=2, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        logger.info(f"  Triangulation report: {report_path}")
    except Exception as e:
        logger.warning(f"Could not save triangulation report: {e}")

    # Log summary
    n_high_low = len(discrepancies.get("high_coupling_low_attention", []))
    n_low_high = len(discrepancies.get("low_coupling_high_attention", []))
    logger.info(
        f"  Clusters: {len(densities)}, "
        f"High-coupling/low-attention: {n_high_low}, "
        f"Low-coupling/high-attention: {n_low_high}"
    )
    if correlation.get("spearman"):
        logger.info(
            f"  Spearman r={correlation['spearman']['r']}, "
            f"p={correlation['spearman']['p_value']}"
        )
    elif correlation.get("note"):
        logger.info(f"  Correlation: {correlation['note']}")

    logger.info("Fase 5c completada.")
    return results
