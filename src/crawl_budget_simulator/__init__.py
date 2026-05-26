"""Crawl-budget cost-function simulator for large e-commerce catalogs.

Public API.

* ``generate_site`` and ``SiteGraph`` -- build a synthetic URL universe with
  products, categories, faceted-nav combinations, pagination, and parameter
  URLs. Returns a DataFrame and a ``networkx.DiGraph`` of the internal link
  graph.

* ``CrawlAllocator`` -- biased-PageRank model that allocates a daily crawl
  share to each URL given the internal link graph, per-URL freshness, and
  per-URL popularity priors.

* ``RobotsBlock``, ``CanonicalRule``, ``FacetParamRule``, ``URLRewrite`` --
  intervention transforms. Each implements ``.apply(url_frame)`` and returns
  a transformed URL set ready to feed into a new ``CrawlAllocator``.

* ``simulate_bot_log`` -- replay synthetic Googlebot fetches over a given
  number of days, producing a log-file-style DataFrame.

* ``crawl_waste``, ``coverage_by_value_tier``,
  ``recommend_interventions`` -- diagnostics on a simulated log.

* ``plots`` -- crawl-share heatmap and before/after intervention plots.

* ``data`` -- convenience generators for a typical large-ecommerce scenario.
"""

from .url_graph import (
    SiteGraph,
    generate_site,
    URL_TYPE_PRODUCT,
    URL_TYPE_CATEGORY,
    URL_TYPE_FACET,
    URL_TYPE_PAGINATION,
    URL_TYPE_PARAMETER,
    URL_TYPE_SEARCH,
)
from .crawl_model import CrawlAllocator
from .interventions import (
    Intervention,
    RobotsBlock,
    CanonicalRule,
    FacetParamRule,
    URLRewrite,
    InterventionPipeline,
    apply_pipeline,
)
from .log_replay import simulate_bot_log
from .diagnostics import (
    crawl_waste,
    coverage_by_value_tier,
    recommend_interventions,
    InterventionRecommendation,
)
from .plots import (
    plot_crawl_share_heatmap,
    plot_before_after,
    plot_fetch_distribution,
)
from . import data

__all__ = [
    "SiteGraph",
    "generate_site",
    "URL_TYPE_PRODUCT",
    "URL_TYPE_CATEGORY",
    "URL_TYPE_FACET",
    "URL_TYPE_PAGINATION",
    "URL_TYPE_PARAMETER",
    "URL_TYPE_SEARCH",
    "CrawlAllocator",
    "Intervention",
    "RobotsBlock",
    "CanonicalRule",
    "FacetParamRule",
    "URLRewrite",
    "InterventionPipeline",
    "apply_pipeline",
    "simulate_bot_log",
    "crawl_waste",
    "coverage_by_value_tier",
    "recommend_interventions",
    "InterventionRecommendation",
    "plot_crawl_share_heatmap",
    "plot_before_after",
    "plot_fetch_distribution",
    "data",
]

__version__ = "0.1.0"
