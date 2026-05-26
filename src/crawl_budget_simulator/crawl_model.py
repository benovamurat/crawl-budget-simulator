"""Crawl-share allocation model.

We model Googlebot's allocation as a biased random walk on the internal
link graph, which is a natural generalisation of PageRank to weighted
teleportation. The walk:

* Teleports to a random URL with probability ``1 - damping`` (the classic
  PageRank reset). The teleport distribution is **not** uniform: it is
  proportional to a per-URL prior built from ``freshness`` and
  ``popularity``. This matches the documented behaviour of Googlebot,
  where demand is driven by freshness signals, link-graph signals, and
  historical value.
* Otherwise follows an out-edge of the current node uniformly at random.

The stationary distribution of this Markov chain is the per-URL
crawl-share: the fraction of the daily fetch budget that lands on each
URL. Multiplying by the daily budget yields the expected fetches per URL
per day.

The implementation uses the power iteration variant of
``networkx.pagerank`` with a personalization vector, which scales well to
the 10k-100k URL range typical of these simulations. For real catalogs in
the millions, swap in an iterative sparse-matrix solver -- the
``crawl_share`` interface remains the same.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
import networkx as nx

from .url_graph import SiteGraph


@dataclass
class CrawlAllocator:
    """Compute per-URL daily crawl-share for a ``SiteGraph``.

    Parameters
    ----------
    site:
        The ``SiteGraph`` (graph + URL frame).
    daily_budget:
        Total daily Googlebot fetches to allocate.
    damping:
        PageRank damping factor (probability the walk follows a link
        rather than teleporting). 0.85 is the canonical value.
    freshness_weight:
        Multiplier on the ``freshness`` column when forming the per-URL
        prior used for the teleport distribution.
    popularity_weight:
        Multiplier on the ``popularity`` column when forming the prior.
    type_priors:
        Optional override prior multipliers by URL type, used to model
        the documented preference for canonical URLs over parameter
        URLs. Defaults reflect that products and categories receive a
        higher demand prior than facets, parameters, and search.
    """

    site: SiteGraph
    daily_budget: int = 200_000
    damping: float = 0.85
    freshness_weight: float = 1.0
    popularity_weight: float = 1.0
    type_priors: Dict[str, float] = field(default_factory=lambda: {
        # On real catalogs the facet/parameter surface tends to *dominate*
        # the fetch distribution, not because Google prefers facets but
        # because the in-link density and combinatorial cardinality dwarfs
        # the canonical pool. We reflect that by giving facets and
        # parameters a meaningful base prior; canonical product/category
        # URLs get a modest boost but do not run away with the budget.
        "category": 1.6,
        "product": 0.6,
        "facet": 1.1,
        "pagination": 0.7,
        "parameter": 0.9,
        "search": 1.0,
    })
    max_iter: int = 200
    tol: float = 1.0e-7

    # populated by ``run``
    crawl_share_: Optional[pd.Series] = None
    fetches_per_day_: Optional[pd.Series] = None

    def _prior(self) -> Dict[str, float]:
        df = self.site.urls
        base = (
            self.freshness_weight * df["freshness"].clip(lower=1e-6).astype(float)
            + self.popularity_weight * df["popularity"].clip(lower=1e-6).astype(float)
        )
        type_mult = df["url_type"].map(self.type_priors).fillna(0.5).astype(float)
        prior = base * type_mult
        # value-tier nudge: tier 1 nudged up, tier 3 nudged down
        tier = df["value_tier"].astype(float)
        prior = prior * np.where(tier == 1, 1.15, np.where(tier == 3, 0.8, 1.0))
        prior = prior.clip(lower=1e-9)
        prior = prior / prior.sum()
        return prior.to_dict()

    def run(self) -> "CrawlAllocator":
        """Solve for stationary crawl-share. Idempotent."""
        prior = self._prior()
        if self.site.graph.number_of_nodes() == 0:
            self.crawl_share_ = pd.Series(dtype=float)
            self.fetches_per_day_ = pd.Series(dtype=float)
            return self

        pr = nx.pagerank(
            self.site.graph,
            alpha=self.damping,
            personalization=prior,
            max_iter=self.max_iter,
            tol=self.tol,
            dangling=prior,
        )
        share = pd.Series(pr, name="crawl_share")
        # numerical safety: renormalise to exactly sum to 1
        share = share / share.sum()
        share = share.reindex(self.site.urls.index).fillna(0.0)
        self.crawl_share_ = share
        self.fetches_per_day_ = (share * self.daily_budget).rename("fetches_per_day")
        return self

    @property
    def crawl_share(self) -> pd.Series:
        if self.crawl_share_ is None:
            self.run()
        assert self.crawl_share_ is not None
        return self.crawl_share_

    @property
    def fetches_per_day(self) -> pd.Series:
        if self.fetches_per_day_ is None:
            self.run()
        assert self.fetches_per_day_ is not None
        return self.fetches_per_day_

    # ------------------------------------------------------------------
    # convenience reporting
    # ------------------------------------------------------------------

    def share_by_type(self) -> pd.Series:
        """Sum crawl-share by ``url_type`` for diagnostic plots."""
        df = self.site.urls.assign(share=self.crawl_share)
        agg = df.groupby("url_type")["share"].sum().sort_values(ascending=False)
        agg.name = "share"
        return agg

    def fetches_by_type(self) -> pd.Series:
        """Expected daily fetches by ``url_type``."""
        out = (self.share_by_type() * self.daily_budget).round().astype(int)
        out.name = "fetches_per_day"
        return out

    def share_by_value_tier(self) -> pd.Series:
        df = self.site.urls.assign(share=self.crawl_share)
        return df.groupby("value_tier")["share"].sum().sort_index()

    def top_consumers(self, k: int = 20) -> pd.DataFrame:
        """Return the top-k URLs by absolute fetches per day."""
        out = (
            self.site.urls.assign(fetches_per_day=self.fetches_per_day)
            .sort_values("fetches_per_day", ascending=False)
            .head(k)
        )
        return out[["url_type", "category", "value_tier", "fetches_per_day"]]
