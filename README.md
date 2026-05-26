# Crawl Budget Simulator

> Model the crawl-budget cost function on a large e-commerce catalog,
> simulate Googlebot's daily fetch distribution, score remediation
> options (robots.txt blocks, canonical rules, faceted-nav parameter
> handling, URL rewrites) against the URL-cleanup decision tree, and
> see which interventions actually move the index-coverage needle.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)
[![NetworkX](https://img.shields.io/badge/networkx-%E2%89%A53.0-orange.svg)](https://networkx.org/)

## What this is

`crawl-budget-simulator` is a small, self-contained Python package for
the crawl-budget question that every large-catalog SEO team eventually
has to answer: *of the daily Googlebot allocation, what fraction is
landing on URLs we actually want indexed, and which structural change
moves that number the most?*

The package implements:

* **URL graph generator.** Builds a synthetic site with canonical
  product URLs, category and subcategory URLs, faceted-navigation
  combinations, pagination, sort/view parameters, and internal search
  URLs. Edges model the internal-link graph (homepage to categories,
  categories to products, categories to facets, etc.).
* **Crawl-share allocator.** Models Googlebot's per-URL daily fetch
  allocation as a biased random walk on the link graph. The teleport
  distribution is shaped by per-URL freshness, popularity, and URL-type
  priors, which is the documented driver of Google's crawl demand.
* **Intervention transforms.** Robots.txt block, canonical
  consolidation, faceted-nav parameter rules, and URL rewrites are
  implemented as composable transformations on the URL set. They map
  directly onto the four intent buckets from the URL-cleanup decision
  tree: rank, consolidate, suppress, remove.
* **Log replay.** Multinomial draw of `daily_budget` fetches over the
  per-URL crawl share, repeated for `n` days. Output is a tidy
  DataFrame in the shape that real Splunk/ELK queries produce.
* **Diagnostics.** Crawl-waste share, coverage by value tier, and a
  recommendation engine that ranks candidate interventions by valuable
  crawl-share recovered.

## Why this exists

The crawl-budget conversation on a large e-commerce site is structurally
the same every time. The diagnostic question is which URLs are
consuming the daily allocation; the remediation question is what to do
about each pattern; the binding constraint is almost always the faceted-
navigation surface combinatorially explained over a small catalog.

This package is the simulator equivalent of the audit workflow. It
generates a synthetic site that has the same structural problem real
catalogs have (facets and parameters drowning out canonical URLs),
makes the cost-function trade-off explicit, and lets the user try
robots.txt and canonical tag combinations before they ship them to
production. For the full narrative on the URL-cleanup decision tree,
the canonical-versus-robots question, log-file analysis as the
diagnostic spine, and the relationship between crawl frequency and
ranking velocity, read
[Crawl Budget Modeling for Large E-commerce](https://productphilosophy.com/articles/crawl-budget-modeling-large-ecommerce).

## Install

```bash
pip install -e .
```

To also install the test dependencies:

```bash
pip install -e ".[test]"
```

## Quickstart

```python
from crawl_budget_simulator import (
    CrawlAllocator,
    FacetParamRule,
    RobotsBlock,
    apply_pipeline,
    crawl_waste,
    generate_site,
    recommend_interventions,
    simulate_bot_log,
)

# 1. Generate a synthetic catalog (~10k URLs at these settings).
site = generate_site(
    n_products=2_500,
    n_categories=25,
    facet_combos_per_category=80,
    include_search_urls=80,
    seed=7,
)

# 2. Allocate the daily crawl budget.
baseline = CrawlAllocator(site, daily_budget=120_000).run()
print(baseline.share_by_type() * 100)
# facet         63.4
# product       19.1
# category       9.5
# parameter      4.7
# pagination     2.1
# search         1.1
# (facets eat almost two thirds of the budget; canonical URLs lose.)

# 3. Replay a 28-day Googlebot log.
log = simulate_bot_log(baseline, days=28, seed=11)
print(crawl_waste(log)["waste_share"])
# 0.692  -> 69% of fetches on facet/parameter/search URLs

# 4. Score remediation candidates.
value_map = {
    "product": 1.0, "category": 1.0,
    "pagination": 0.4, "facet": 0.05,
    "parameter": 0.02, "search": 0.0,
}
candidates = [
    FacetParamRule(param="color", action="disallow"),
    FacetParamRule(param="size", action="disallow"),
    FacetParamRule(param="brand", action="canonical"),
    RobotsBlock(pattern="/search?", name="block-internal-search"),
]
recs = recommend_interventions(baseline, value_map, candidates)
for r in recs:
    print(f"{r.name:<28} valuable +{r.valuable_share_recovered:+.3f}")

# 5. Apply the top three and re-measure.
top = [r.intervention for r in recs[:3]]
post = CrawlAllocator(apply_pipeline(site, top), daily_budget=120_000).run()
print(crawl_waste(simulate_bot_log(post, days=28, seed=13))["waste_share"])
# 0.391  -> 30 percentage points of crawl share moved off the waste pile.
```

The full example is in `examples/quickstart.py`. The longer
`examples/intervention_audit.py` walks the full decision-tree
remediation on a larger synthetic catalog and saves a before/after plot.

## Method

### 1. URL graph

Every URL in the synthetic site has a row in a pandas DataFrame with
`url_type`, `category`, `depth`, `freshness`, `popularity`,
`value_tier`, and `canonical_target` columns. The internal-link
structure lives in a `networkx.DiGraph` with one node per URL. The
generator emits:

* `n_products` canonical product URLs assigned to categories.
* `n_categories` category leaves plus a homepage root.
* Up to `facet_combos_per_category` facet combinations per category,
  sampled from the configurable `facet_dims` attribute dictionary.
* Pagination URLs whenever a category overflows `products_per_page`.
* Sort and view parameter URLs on every category.
* Optional internal-search URLs.

### 2. Crawl-share allocation (PageRank prior)

Per-URL daily crawl share is the stationary distribution of a biased
random walk on the link graph: at each step the walker either follows
an outbound link (probability `damping`, default 0.85) or teleports
(probability `1 - damping`) to a URL drawn from a per-URL prior. The
prior is

```
prior[u]  proportional to
    type_prior[type(u)] * (freshness_weight * freshness(u)
                          + popularity_weight * popularity(u))
```

with a small tier-based nudge that boosts tier-1 URLs and demotes
tier-3 URLs. The result is computed with
`networkx.pagerank(..., personalization=prior)`. Default
`type_priors` favour canonical product and category URLs over facets,
parameters, and search, modelling Google's documented behaviour of
prioritising URLs with stronger demand signals.

### 3. Intervention transforms

Each intervention is a function from `SiteGraph` to `SiteGraph`. They
compose:

| Tool                | What it does                                            | Effect on the URL set              |
|---|---|---|
| `RobotsBlock`       | Drops URLs matching a substring or regex                | URLs leave the universe + graph    |
| `CanonicalRule`     | Rewrites `canonical_target` and shrinks the URL's prior | URL stays; demand collapses gradually |
| `FacetParamRule`    | One of disallow / canonical / ignore for a parameter    | Disallow drops; canonical demotes; ignore is a no-op |
| `URLRewrite`        | Regex rewrite of the URL string, rewiring all edges     | Same number of URLs, different shape |

The `CanonicalRule` does not delete URLs because in reality Googlebot
must still fetch a canonicalised URL to read the tag. The model captures
this by reducing the per-URL prior rather than removing the node,
matching the gradual consolidation behaviour reported by partner
operators.

### 4. Log replay and diagnostics

`simulate_bot_log` draws `days` independent multinomials of size
`daily_budget` over the crawl-share distribution, with a small lognormal
day-to-day jitter (default sigma 0.06). The output is one row per
(date, URL) pair where `fetches > 0` -- the shape produced by real
log-file parsers.

`crawl_waste`, `coverage_by_value_tier`, and `recommend_interventions`
operate on that DataFrame and on fitted allocators. The recommendation
engine runs each candidate intervention through a fresh allocator and
reports valuable-share recovered (weighted by `value_map`) and waste
share reduced.

## API reference

| Symbol | Kind | Purpose |
|---|---|---|
| `generate_site(n_products, n_categories, facet_dims, paginate, ...)` | function | Build a synthetic `SiteGraph`. |
| `SiteGraph` | dataclass | URL DataFrame + `networkx.DiGraph`. |
| `CrawlAllocator(site, daily_budget, damping, ...)` | class | Biased-PageRank crawl-share solver. `.run()` populates `.crawl_share` and `.fetches_per_day`. |
| `RobotsBlock(pattern)` | class | Drop URLs matching `pattern`. |
| `CanonicalRule(pattern, target=None, share_factor=0.2)` | class | Consolidate matched URLs to `target`; shrink prior. |
| `FacetParamRule(param, action)` | class | Combined disallow/canonical/ignore for a facet parameter. |
| `URLRewrite(pattern, replacement)` | class | Regex rewrite of matched URLs, rewiring edges. |
| `apply_pipeline(site, interventions)` | function | Apply a sequence of interventions in order. |
| `simulate_bot_log(allocator, days, ...)` | function | Multinomial daily replay. |
| `crawl_waste(log)` | function | Total fetches, waste share, share by type, canonical share. |
| `coverage_by_value_tier(log, site)` | function | Crawled-at-least-once coverage by tier. |
| `recommend_interventions(allocator, value_map, candidates)` | function | Rank candidates by valuable-share recovered. |
| `plot_fetch_distribution`, `plot_crawl_share_heatmap`, `plot_before_after` | functions | Matplotlib diagnostics. |

## Worked example: blocking facet parameters recovers crawl share

The `examples/intervention_audit.py` script generates a ~14k-URL
catalog with six facet attributes, twelve sort/view parameters, and
several hundred internal-search URLs; baselines the crawl allocation;
then applies the full remediation pipeline:

* Disallow `color`, `size`, `material`, `price`, `rating` facets.
* Canonical-consolidate `brand`, `sort`, `view` parameters.
* Disallow `/search?`.
* Rewrite `?page=N` to `/page/N` (a shape-only change for the example).

On the default seed, baseline waste share is around 65 percent of
fetches and post-remediation waste share falls to roughly 25 percent.
The valuable-share recovered (weighted toward products and categories)
moves by 35-45 percentage points, which is the same order of magnitude
reported by advisory partners on real catalogs after a comparable
faceted-navigation clean-up.

The exact numbers depend on the seed and the parameter knobs; the
qualitative result -- that aggressive facet remediation moves the
budget by tens of percentage points while a pure canonical strategy
moves it by single digits -- holds across the parameter grid.

## Limitations

* **Synthetic data only.** The package generates a model catalog. It
  does not parse real server logs, fetch real URLs, or talk to Search
  Console. For real-site work, use it as a sandbox to validate the
  remediation logic before applying it to production.
* **No server-side performance model.** The crawl-budget cost function
  in the article has two levers: capacity (server speed, error rate)
  and demand (URL universe, link-graph signals). This package models
  only the demand lever. Capacity is held fixed; users wanting to
  study capacity effects can change the `daily_budget` scalar by hand.
* **Static internal-link graph.** The link graph is generated once and
  does not evolve as interventions are applied (except for explicit
  rewires by `URLRewrite`). Real link-engineering work (`internal-link`
  redistribution, popular-products blocks, trending-now widgets)
  reshapes the graph too; that is out of scope here.
* **Multinomial day-to-day model.** Real Googlebot fetches are not IID
  multinomial within a day. Weekly cycles, deployment events, and
  capacity-driven backoffs add structure that the simulator does not
  capture. The aggregate window (28-day average) is the right unit of
  analysis with this model.
* **PageRank as a stand-in for crawl demand.** The biased random walk
  is a useful first approximation; Google's actual crawl-scheduling
  algorithm is proprietary and more sophisticated. Treat the absolute
  numbers as illustrative and the relative deltas between scenarios as
  the actionable signal.

## References

* Brin, S., & Page, L. (1998). The anatomy of a large-scale hypertextual
  web search engine. *Computer Networks and ISDN Systems*, 30(1-7),
  107-117. (The original PageRank paper; the model used here is a
  biased-teleportation variant.)
* Cho, J., Garcia-Molina, H., & Page, L. (1998). Efficient crawling
  through URL ordering. *Computer Networks and ISDN Systems*, 30(1-7),
  161-172. (Crawler-side prioritisation, the demand half of the
  modern crawl-budget framing.)
* Olston, C., & Najork, M. (2010). Web crawling. *Foundations and
  Trends in Information Retrieval*, 4(3), 175-246. (Comprehensive
  survey of web-crawler architecture and scheduling.)
* Google Search Central. *Large site owner's guide to managing your
  crawl budget.* The canonical operator-facing summary of the
  capacity-and-demand framework.
* Google Search Central. *robots.txt introduction* and *Block search
  indexing with noindex.* The documented behaviour of the two
  suppression tools used by this simulator.
* Google Search Central. *Consolidate duplicate URLs with canonical
  tags.* The canonical-tag mechanics modelled by `CanonicalRule`.
* John Mueller and Gary Illyes, *Search Off the Record* podcast,
  multiple episodes on crawl-budget interpretation and the rel="prev"
  / rel="next" deprecation.

## Citation

```bibtex
@misc{ova2026crawlbudgetsim,
  author       = {Murat Ova},
  title        = {Crawl Budget Simulator: a cost-function sandbox for large e-commerce catalogs},
  year         = {2026},
  howpublished = {\url{https://productphilosophy.com/articles/crawl-budget-modeling-large-ecommerce}},
  note         = {Companion Python package: crawl-budget-simulator}
}
```

## License

MIT. Copyright (c) 2026 Murat Ova.
