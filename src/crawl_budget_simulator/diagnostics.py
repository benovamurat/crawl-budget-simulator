"""Diagnostics on a simulated Googlebot log.

* ``crawl_waste`` -- aggregate the fraction of fetches landing on
  no-SEO-value URLs (facets, parameters, search, low-tier URLs).
* ``coverage_by_value_tier`` -- of all URLs in a given value tier, what
  fraction was fetched at least once in the window. This is the
  freshness-coverage diagnostic from the article.
* ``recommend_interventions`` -- given a list of candidate interventions
  and a value map, rank by expected crawl-share recovered.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from .url_graph import (
    SiteGraph,
    URL_TYPE_FACET,
    URL_TYPE_PARAMETER,
    URL_TYPE_SEARCH,
    URL_TYPE_PAGINATION,
    URL_TYPE_PRODUCT,
    URL_TYPE_CATEGORY,
)
from .crawl_model import CrawlAllocator
from .interventions import Intervention


DEFAULT_WASTE_TYPES = (URL_TYPE_FACET, URL_TYPE_PARAMETER, URL_TYPE_SEARCH)


def crawl_waste(
    log: pd.DataFrame,
    waste_types: Sequence[str] = DEFAULT_WASTE_TYPES,
    include_low_tier_pagination: bool = True,
) -> Dict[str, float]:
    """Summarise crawl-waste from a simulated log.

    Returns a dict with:

    * ``total_fetches`` -- total Googlebot fetches in the window
    * ``waste_fetches`` -- fetches on URL types in ``waste_types``
    * ``waste_share`` -- ``waste_fetches / total_fetches``
    * ``share_by_type`` -- dict of fraction per URL type
    * ``share_canonical`` -- fraction landing on canonical product or
      category URLs (the inverse of the waste, less editorial)
    """
    if log.empty:
        return {
            "total_fetches": 0,
            "waste_fetches": 0,
            "waste_share": 0.0,
            "share_by_type": {},
            "share_canonical": 0.0,
        }
    df = log.copy()
    total = float(df["fetches"].sum())

    waste_mask = df["url_type"].isin(list(waste_types))
    if include_low_tier_pagination:
        waste_mask = waste_mask | (
            (df["url_type"] == URL_TYPE_PAGINATION) & (df["value_tier"] == 3)
        )

    waste = float(df.loc[waste_mask, "fetches"].sum())

    share_by_type = (
        df.groupby("url_type")["fetches"].sum() / total
    ).to_dict()

    canonical_mask = df["url_type"].isin([URL_TYPE_PRODUCT, URL_TYPE_CATEGORY])
    share_canonical = float(df.loc[canonical_mask, "fetches"].sum() / total)

    return {
        "total_fetches": int(total),
        "waste_fetches": int(waste),
        "waste_share": waste / total,
        "share_by_type": share_by_type,
        "share_canonical": share_canonical,
    }


def coverage_by_value_tier(
    log: pd.DataFrame,
    site: SiteGraph,
) -> pd.DataFrame:
    """Fraction of URLs in each value tier that were crawled at least once.

    Joins the URL universe against the log, counts URLs per tier, and
    reports the cross-section that has ``fetches > 0`` in the window.
    """
    universe = site.urls[["value_tier", "url_type"]].copy()
    universe["value_tier"] = universe["value_tier"].astype(int)
    fetched = log.groupby("url")["fetches"].sum()
    universe = universe.join(fetched, how="left")
    universe["fetches"] = universe["fetches"].fillna(0).astype(int)
    universe["crawled"] = (universe["fetches"] > 0).astype(int)

    out = (
        universe.groupby("value_tier")
        .agg(
            urls=("crawled", "size"),
            crawled=("crawled", "sum"),
            fetches=("fetches", "sum"),
        )
        .reset_index()
    )
    out["coverage"] = out["crawled"] / out["urls"]
    out["avg_fetches_per_crawled_url"] = np.where(
        out["crawled"] > 0,
        out["fetches"] / out["crawled"].clip(lower=1),
        0.0,
    )
    return out.sort_values("value_tier").reset_index(drop=True)


# ---------------------------------------------------------------------------
# recommendation engine
# ---------------------------------------------------------------------------


@dataclass
class InterventionRecommendation:
    name: str
    intervention: Intervention
    valuable_share_before: float
    valuable_share_after: float
    valuable_share_recovered: float
    waste_share_before: float
    waste_share_after: float
    waste_share_reduced: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "name": self.name,
            "valuable_share_before": self.valuable_share_before,
            "valuable_share_after": self.valuable_share_after,
            "valuable_share_recovered": self.valuable_share_recovered,
            "waste_share_before": self.waste_share_before,
            "waste_share_after": self.waste_share_after,
            "waste_share_reduced": self.waste_share_reduced,
        }


def _valuable_share(
    allocator: CrawlAllocator,
    value_map: Mapping[str, float],
) -> float:
    """Weighted fraction of crawl-share landing on URLs with high
    per-URL value. ``value_map`` is keyed by ``url_type``.
    """
    df = allocator.site.urls.assign(share=allocator.crawl_share)
    weights = df["url_type"].map(value_map).fillna(0.0)
    return float((df["share"] * weights).sum())


def _waste_share(allocator: CrawlAllocator) -> float:
    df = allocator.site.urls.assign(share=allocator.crawl_share)
    mask = df["url_type"].isin(list(DEFAULT_WASTE_TYPES))
    return float(df.loc[mask, "share"].sum())


def recommend_interventions(
    allocator: CrawlAllocator,
    value_map: Mapping[str, float],
    candidates: Iterable[Intervention],
    daily_budget: Optional[int] = None,
    damping: Optional[float] = None,
) -> List[InterventionRecommendation]:
    """Rank candidate interventions by valuable-share recovered.

    For each candidate intervention:

    1. Apply it to a copy of the site.
    2. Re-run a fresh ``CrawlAllocator``.
    3. Compute the valuable-share (weighted by ``value_map``) and the
       waste-share (sum of share on facet/parameter/search URLs).
    4. Report the deltas relative to the baseline allocator.

    Returns a list of ``InterventionRecommendation`` sorted by
    ``valuable_share_recovered`` descending.
    """
    if allocator.crawl_share_ is None:
        allocator.run()
    baseline_valuable = _valuable_share(allocator, value_map)
    baseline_waste = _waste_share(allocator)
    budget = daily_budget if daily_budget is not None else allocator.daily_budget
    damp = damping if damping is not None else allocator.damping

    recs: List[InterventionRecommendation] = []
    for iv in candidates:
        new_site = iv.apply(allocator.site)
        new_alloc = CrawlAllocator(
            new_site,
            daily_budget=budget,
            damping=damp,
            freshness_weight=allocator.freshness_weight,
            popularity_weight=allocator.popularity_weight,
            type_priors=dict(allocator.type_priors),
        ).run()
        new_valuable = _valuable_share(new_alloc, value_map)
        new_waste = _waste_share(new_alloc)
        recs.append(
            InterventionRecommendation(
                name=getattr(iv, "name", iv.__class__.__name__),
                intervention=iv,
                valuable_share_before=baseline_valuable,
                valuable_share_after=new_valuable,
                valuable_share_recovered=new_valuable - baseline_valuable,
                waste_share_before=baseline_waste,
                waste_share_after=new_waste,
                waste_share_reduced=baseline_waste - new_waste,
            )
        )

    recs.sort(key=lambda r: r.valuable_share_recovered, reverse=True)
    return recs
