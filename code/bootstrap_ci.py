"""Non-parametric bootstrap confidence intervals for the four headline bibliometric indicators.

Indicators (each with its effective N reported in the Results section):

    1. MCP rate (% of classifiable articles with >= 2 distinct countries among authors).
    2. Median reported sample size of participants (population_sample.population_size).
    3. APC vs. no-APC mean citation counts (difference and Mann-Whitney p-value).
    4. MNCS mean and PP(top 10 % of field) (substitute for per-article FWCI, which is
       not stored as a scalar in the enriched corpus).

Usage:
    python bootstrap_ci.py                          # B = 10000, seed = 42, percentile CI
    python bootstrap_ci.py --B 5000 --seed 17

Outputs are written to:
    output/reproducibility/bootstrap_ci.json
    output/reproducibility/bootstrap_ci.md
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
ENRICHED_PATH = ROOT / "data" / "enriched_articles.json"
OUT_DIR = ROOT / "output" / "reproducibility"

# Reuse the same FWCI lookup as Phase 6 (src/impact_evolution_analysis.py).
sys.path.insert(0, str(ROOT))
from config import OPENALEX_CACHE_DIR
from src.utils import DiskCache, normalize_doi


# ---------------------------------------------------------------------------
# Generic bootstrap helpers
# ---------------------------------------------------------------------------

def percentile_ci(samples: np.ndarray, alpha: float = 0.05) -> Tuple[float, float]:
    lo = float(np.percentile(samples, 100 * alpha / 2))
    hi = float(np.percentile(samples, 100 * (1 - alpha / 2)))
    return lo, hi


def bootstrap_stat(
    values: np.ndarray,
    statistic,
    B: int,
    rng: np.random.Generator,
) -> np.ndarray:
    n = len(values)
    out = np.empty(B, dtype=float)
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        out[b] = statistic(values[idx])
    return out


def bootstrap_two_sample_diff(
    a: np.ndarray,
    b: np.ndarray,
    statistic,
    B: int,
    rng: np.random.Generator,
) -> np.ndarray:
    out = np.empty(B, dtype=float)
    na, nb = len(a), len(b)
    for k in range(B):
        ai = rng.integers(0, na, size=na)
        bi = rng.integers(0, nb, size=nb)
        out[k] = statistic(a[ai]) - statistic(b[bi])
    return out


def mann_whitney_u(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    """Two-sided Mann-Whitney U test with normal approximation (no ties correction)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    if na == 0 or nb == 0:
        return float("nan"), float("nan")
    combined = np.concatenate([a, b])
    ranks = np.empty_like(combined)
    order = np.argsort(combined, kind="mergesort")
    ranks[order] = np.arange(1, len(combined) + 1)
    # average ties
    # quick tie-aware rank averaging
    sorted_vals = combined[order]
    i = 0
    while i < len(sorted_vals):
        j = i + 1
        while j < len(sorted_vals) and sorted_vals[j] == sorted_vals[i]:
            j += 1
        if j - i > 1:
            avg = (ranks[order[i:j]].sum()) / (j - i)
            ranks[order[i:j]] = avg
        i = j
    Ra = ranks[:na].sum()
    U_a = Ra - na * (na + 1) / 2.0
    U_b = na * nb - U_a
    U = min(U_a, U_b)
    mu_U = na * nb / 2.0
    sigma_U = math.sqrt(na * nb * (na + nb + 1) / 12.0)
    if sigma_U == 0:
        return float(U), float("nan")
    z = (U - mu_U) / sigma_U
    # two-sided p-value via normal CDF
    p = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0))))
    return float(U), float(p)


# ---------------------------------------------------------------------------
# Per-article extractors
# ---------------------------------------------------------------------------

def article_countries(article: dict) -> set:
    countries = set()
    oa = article.get("openalex") or {}
    for au in oa.get("authorships") or []:
        for c in au.get("countries") or []:
            if c:
                countries.add(c.upper())
    return countries


def article_sample_size(article: dict) -> Optional[int]:
    ps = article.get("population_sample") or {}
    n = ps.get("population_size") or ps.get("sample_size") or ps.get("n")
    if isinstance(n, (int, float)) and not math.isnan(float(n)) and n > 0:
        return int(n)
    return None


def article_apc(article: dict) -> Optional[float]:
    oa = article.get("openalex") or {}
    apc_paid = oa.get("apc_paid")
    if isinstance(apc_paid, dict):
        val = apc_paid.get("value_usd") or apc_paid.get("value")
        if val:
            return float(val)
    jm = article.get("journal_metrics") or {}
    if jm.get("apc_usd"):
        return float(jm["apc_usd"])
    return None


def article_mncs(article: dict) -> Optional[float]:
    """Return the per-article MNCS only when a normalization field is available."""
    m = article.get("mncs")
    field = article.get("mncs_field")
    if not isinstance(m, (int, float)) or math.isnan(float(m)):
        return None
    if not field or str(field).strip().lower() in {"unknown", "none", ""}:
        return None
    return float(m)


def article_in_top10(article: dict) -> Optional[bool]:
    v = article.get("in_top10_field")
    if isinstance(v, bool):
        return v
    return None


def lookup_fwci_per_article(articles: List[dict]) -> List[Tuple[str, float]]:
    """Re-implements Phase 6's per-article FWCI lookup from the OpenAlex DiskCache.

    Returns a list of (article_key, fwci) pairs, omitting articles without an FWCI value.
    """
    cache = DiskCache(OPENALEX_CACHE_DIR)
    out: List[Tuple[str, float]] = []
    for a in articles:
        doi = a.get("doi", "")
        if not doi:
            continue
        ndoi = normalize_doi(doi)
        if not ndoi:
            continue
        cached = cache.get(f"doi:{ndoi}")
        if not isinstance(cached, dict):
            continue
        fwci = cached.get("fwci")
        if isinstance(fwci, (int, float)) and not math.isnan(float(fwci)):
            out.append((a.get("key", ""), float(fwci)))
    return out


# ---------------------------------------------------------------------------
# Indicator-specific bootstrap routines
# ---------------------------------------------------------------------------

@dataclass
class CIResult:
    indicator: str
    point: float
    ci_lo: float
    ci_hi: float
    effective_n: int
    extra: dict


def bootstrap_mcp(articles: List[dict], B: int, rng: np.random.Generator) -> CIResult:
    flags = []
    for a in articles:
        c = article_countries(a)
        if not c:
            continue
        flags.append(1 if len(c) >= 2 else 0)
    arr = np.array(flags, dtype=float)
    n = len(arr)
    if n == 0:
        return CIResult("MCP_rate", float("nan"), float("nan"), float("nan"), 0, {})
    samples = bootstrap_stat(arr, np.mean, B, rng)
    lo, hi = percentile_ci(samples)
    point = float(arr.mean())
    return CIResult(
        indicator="MCP_rate",
        point=point,
        ci_lo=lo,
        ci_hi=hi,
        effective_n=n,
        extra={"scp_count": int((arr == 0).sum()), "mcp_count": int((arr == 1).sum())},
    )


def bootstrap_population_median(articles: List[dict], B: int, rng: np.random.Generator) -> CIResult:
    sizes = [article_sample_size(a) for a in articles]
    sizes = np.array([s for s in sizes if s is not None], dtype=float)
    n = len(sizes)
    if n == 0:
        return CIResult("median_population_N", float("nan"), float("nan"), float("nan"), 0, {})
    samples = bootstrap_stat(sizes, np.median, B, rng)
    lo, hi = percentile_ci(samples)
    return CIResult(
        indicator="median_population_N",
        point=float(np.median(sizes)),
        ci_lo=lo,
        ci_hi=hi,
        effective_n=n,
        extra={
            "mean": float(sizes.mean()),
            "min": float(sizes.min()),
            "max": float(sizes.max()),
        },
    )


def bootstrap_apc_difference(articles: List[dict], B: int, rng: np.random.Generator) -> dict:
    apc_cites = []
    no_apc_cites = []
    for a in articles:
        cites = a.get("cited_by_count")
        if cites is None:
            continue
        apc = article_apc(a)
        if apc and apc > 0:
            apc_cites.append(float(cites))
        else:
            no_apc_cites.append(float(cites))
    a_arr = np.array(apc_cites)
    b_arr = np.array(no_apc_cites)
    if len(a_arr) == 0 or len(b_arr) == 0:
        return {"effective_n_apc": len(a_arr), "effective_n_no_apc": len(b_arr)}
    diff_samples = bootstrap_two_sample_diff(a_arr, b_arr, np.mean, B, rng)
    lo, hi = percentile_ci(diff_samples)
    apc_mean_samples = bootstrap_stat(a_arr, np.mean, B, rng)
    no_apc_mean_samples = bootstrap_stat(b_arr, np.mean, B, rng)
    lo_a, hi_a = percentile_ci(apc_mean_samples)
    lo_b, hi_b = percentile_ci(no_apc_mean_samples)
    U, p_val = mann_whitney_u(a_arr, b_arr)
    return {
        "indicator": "APC_vs_noAPC_mean_citations",
        "apc_mean": {"point": float(a_arr.mean()), "ci_lo": lo_a, "ci_hi": hi_a, "n": int(len(a_arr))},
        "no_apc_mean": {"point": float(b_arr.mean()), "ci_lo": lo_b, "ci_hi": hi_b, "n": int(len(b_arr))},
        "diff_mean": {"point": float(a_arr.mean() - b_arr.mean()), "ci_lo": lo, "ci_hi": hi},
        "ratio_mean": float(a_arr.mean() / b_arr.mean()) if b_arr.mean() > 0 else None,
        "mann_whitney_U": U,
        "mann_whitney_p_two_sided": p_val,
        "effective_n_apc": int(len(a_arr)),
        "effective_n_no_apc": int(len(b_arr)),
    }


def bootstrap_fwci(articles: List[dict], B: int, rng: np.random.Generator) -> dict:
    """Bootstrap the FWCI distribution using the same per-article values that
    Phase 6 computes from the OpenAlex DiskCache (data/openalex_cache/).

    We report mean, median and the proportion of articles with FWCI > 1
    (i.e., above the world average for their field-year)."""
    pairs = lookup_fwci_per_article(articles)
    vals = np.array([v for _, v in pairs], dtype=float)
    out: dict = {"effective_n": int(len(vals))}
    if len(vals) == 0:
        return out
    above1 = (vals > 1.0).astype(float)

    samples_mean = bootstrap_stat(vals, np.mean, B, rng)
    samples_median = bootstrap_stat(vals, np.median, B, rng)
    samples_above1 = bootstrap_stat(above1, np.mean, B, rng)

    lo_m, hi_m = percentile_ci(samples_mean)
    lo_md, hi_md = percentile_ci(samples_median)
    lo_a, hi_a = percentile_ci(samples_above1)
    out["FWCI_mean"] = {"point": float(vals.mean()), "ci_lo": lo_m, "ci_hi": hi_m}
    out["FWCI_median"] = {"point": float(np.median(vals)), "ci_lo": lo_md, "ci_hi": hi_md}
    out["pct_above_world_avg"] = {"point": float(above1.mean()),
                                   "ci_lo": lo_a, "ci_hi": hi_a,
                                   "n_above1": int(above1.sum())}
    return out


def bootstrap_mncs_and_top10(articles: List[dict], B: int, rng: np.random.Generator) -> dict:
    """Auxiliary bootstrap on the Leiden-style MNCS and PP(top 10%) flag stored
    per article. Reported alongside FWCI for cross-check."""
    mncs_values = []
    top10_flags = []
    for a in articles:
        m = article_mncs(a)
        t = article_in_top10(a)
        if m is not None:
            mncs_values.append(m)
        if t is not None:
            top10_flags.append(1 if t else 0)
    mncs_arr = np.array(mncs_values)
    top10_arr = np.array(top10_flags, dtype=float)
    out = {}
    if len(mncs_arr) > 0:
        samples_mean = bootstrap_stat(mncs_arr, np.mean, B, rng)
        lo_m, hi_m = percentile_ci(samples_mean)
        out["MNCS_mean"] = {
            "point": float(mncs_arr.mean()),
            "ci_lo": lo_m,
            "ci_hi": hi_m,
            "effective_n": int(len(mncs_arr)),
        }
    if len(top10_arr) > 0:
        samples = bootstrap_stat(top10_arr, np.mean, B, rng)
        lo, hi = percentile_ci(samples)
        out["PP_top10_field"] = {
            "point": float(top10_arr.mean()),
            "ci_lo": lo,
            "ci_hi": hi,
            "effective_n": int(len(top10_arr)),
            "n_top10": int(top10_arr.sum()),
        }
    return out


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def percent(x: float) -> str:
    return f"{x*100:.2f}%"


def fmt_ci(point: float, lo: float, hi: float, as_percent: bool = False) -> str:
    if as_percent:
        return f"{point*100:.2f}% [95 % CI {lo*100:.2f}, {hi*100:.2f}]"
    return f"{point:.4g} [95 % CI {lo:.4g}, {hi:.4g}]"


def write_markdown(result: dict, path: Path) -> None:
    lines = [
        "# Bootstrap confidence intervals for headline bibliometric indicators",
        "",
        f"- B = {result['config']['B']} replicates",
        f"- Random seed = {result['config']['seed']}",
        f"- CI method: percentile (2.5 %–97.5 %)",
        f"- Corpus N = {result['corpus_size']}",
        "",
        "## 1. MCP rate (multi-country publications)",
        "",
    ]
    m = result["mcp_rate"]
    lines.append(
        f"- Effective N = {m['effective_n']} classifiable articles "
        f"(SCP = {m['extra']['scp_count']}, MCP = {m['extra']['mcp_count']})"
    )
    lines.append(f"- MCP rate = {fmt_ci(m['point'], m['ci_lo'], m['ci_hi'], as_percent=True)}")
    lines.append("")
    lines.append("## 2. Median reported participant sample size")
    p = result["median_population"]
    lines.append("")
    lines.append(
        f"- Effective N = {p['effective_n']} studies reporting a participant sample size"
    )
    lines.append(
        f"- Median N = {fmt_ci(p['point'], p['ci_lo'], p['ci_hi'])} "
        f"(mean = {p['extra']['mean']:.1f}, range {int(p['extra']['min'])}–{int(p['extra']['max'])})"
    )
    lines.append("")
    lines.append("## 3. APC vs. no-APC mean citation counts")
    a = result["apc_difference"]
    lines.append("")
    if "indicator" in a:
        lines.append(
            f"- N APC-paying = {a['effective_n_apc']}, N no-APC = {a['effective_n_no_apc']}"
        )
        lines.append(
            f"- APC-paying mean cites = {fmt_ci(a['apc_mean']['point'], a['apc_mean']['ci_lo'], a['apc_mean']['ci_hi'])}"
        )
        lines.append(
            f"- No-APC mean cites = {fmt_ci(a['no_apc_mean']['point'], a['no_apc_mean']['ci_lo'], a['no_apc_mean']['ci_hi'])}"
        )
        lines.append(
            f"- Difference (APC − no-APC) = {fmt_ci(a['diff_mean']['point'], a['diff_mean']['ci_lo'], a['diff_mean']['ci_hi'])}"
        )
        if a.get("ratio_mean") is not None:
            lines.append(f"- Ratio (APC / no-APC mean) = {a['ratio_mean']:.3f}")
        lines.append(
            f"- Mann–Whitney U = {a['mann_whitney_U']:.1f}, two-sided p = {a['mann_whitney_p_two_sided']:.4f}"
        )
    else:
        lines.append("- Insufficient data for APC vs. no-APC comparison")
    lines.append("")
    lines.append("## 4. Field-Weighted Citation Impact (FWCI)")
    lines.append("")
    fw = result["fwci"]
    lines.append(
        f"- Effective N = {fw.get('effective_n', 0)} articles with FWCI in the OpenAlex cache"
    )
    if fw.get("FWCI_mean"):
        m = fw["FWCI_mean"]
        med = fw["FWCI_median"]
        pa = fw["pct_above_world_avg"]
        lines.append(
            f"- FWCI mean = {fmt_ci(m['point'], m['ci_lo'], m['ci_hi'])}"
        )
        lines.append(
            f"- FWCI median = {fmt_ci(med['point'], med['ci_lo'], med['ci_hi'])}"
        )
        lines.append(
            f"- % above world average (FWCI > 1) = "
            f"{fmt_ci(pa['point'], pa['ci_lo'], pa['ci_hi'], as_percent=True)} "
            f"({pa['n_above1']} of {fw['effective_n']} articles)"
        )
    lines.append("")
    lines.append("## 5. Cross-check — Leiden-style MNCS and PP(top 10 %)")
    mw = result["mncs_top10"]
    lines.append("")
    if "MNCS_mean" in mw:
        lines.append(
            f"- MNCS mean = {fmt_ci(mw['MNCS_mean']['point'], mw['MNCS_mean']['ci_lo'], mw['MNCS_mean']['ci_hi'])} "
            f"(N = {mw['MNCS_mean']['effective_n']})"
        )
    if "PP_top10_field" in mw:
        pp = mw["PP_top10_field"]
        lines.append(
            f"- PP(top 10 % of field) = {fmt_ci(pp['point'], pp['ci_lo'], pp['ci_hi'], as_percent=True)} "
            f"({pp['n_top10']} of {pp['effective_n']} articles)"
        )
    lines.append("")
    lines.append("---")
    lines.append(f"_Generated by bootstrap_ci.py on the enriched corpus._")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Bootstrap CIs for headline indicators")
    parser.add_argument("--B", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    logging.info("Loading enriched corpus from %s", ENRICHED_PATH)
    articles = json.loads(ENRICHED_PATH.read_text(encoding="utf-8"))
    logging.info("Corpus size: %d", len(articles))

    rng = np.random.default_rng(args.seed)

    mcp = bootstrap_mcp(articles, args.B, rng)
    pop = bootstrap_population_median(articles, args.B, rng)
    apc = bootstrap_apc_difference(articles, args.B, rng)
    fwci = bootstrap_fwci(articles, args.B, rng)
    mncs = bootstrap_mncs_and_top10(articles, args.B, rng)

    result = {
        "config": {"B": args.B, "seed": args.seed, "ci_method": "percentile_95"},
        "corpus_size": len(articles),
        "mcp_rate": asdict(mcp),
        "median_population": asdict(pop),
        "apc_difference": apc,
        "fwci": fwci,
        "mncs_top10": mncs,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "bootstrap_ci.json"
    md_path = OUT_DIR / "bootstrap_ci.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    write_markdown(result, md_path)
    logging.info("Wrote %s and %s", json_path, md_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
