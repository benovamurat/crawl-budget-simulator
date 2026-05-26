"""Synthetic URL universe and internal-link graph generator.

The generator emits a realistic-shaped catalog for a large e-commerce site:

* Canonical product URLs (``/p/<sku>``).
* Canonical category and subcategory URLs (``/c/<category>``).
* Faceted-navigation URLs: one URL per practical filter combination
  reachable from a category, modelling the combinatorial explosion that
  dominates real crawl budgets.
* Pagination URLs (``?page=N``) on categories that overflow.
* Parameter URLs for sort and view (``?sort=...``, ``?view=...``).
* Internal-search-result URLs (``/search?q=...``).

The output is a tuple-like ``SiteGraph`` dataclass holding a tidy
``pandas.DataFrame`` indexed by URL and a ``networkx.DiGraph`` of internal
links. Both are consumed downstream by ``CrawlAllocator`` and the
intervention transforms.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import networkx as nx


URL_TYPE_PRODUCT = "product"
URL_TYPE_CATEGORY = "category"
URL_TYPE_FACET = "facet"
URL_TYPE_PAGINATION = "pagination"
URL_TYPE_PARAMETER = "parameter"
URL_TYPE_SEARCH = "search"


@dataclass
class SiteGraph:
    """Container for a generated synthetic site.

    Attributes
    ----------
    urls:
        DataFrame indexed by URL string. Columns:
        ``url_type``, ``category``, ``depth``, ``freshness``,
        ``popularity``, ``value_tier`` (1=high, 3=low), and
        ``canonical_target`` (self by default; intervention transforms
        may overwrite).
    graph:
        Directed ``networkx`` graph; edge ``u -> v`` means an internal
        link from ``u`` to ``v``.
    homepage:
        The single root URL ("/").
    """

    urls: pd.DataFrame
    graph: nx.DiGraph
    homepage: str = "/"

    def __len__(self) -> int:
        return len(self.urls)

    def by_type(self, url_type: str) -> pd.DataFrame:
        """Return the subset of ``urls`` of the given type."""
        return self.urls[self.urls["url_type"] == url_type]

    def copy(self) -> "SiteGraph":
        """Return a deep copy safe to mutate (used by interventions)."""
        return SiteGraph(
            urls=self.urls.copy(),
            graph=self.graph.copy(),
            homepage=self.homepage,
        )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _slug(prefix: str, i: int) -> str:
    return f"{prefix}{i:05d}"


def _facet_combinations(
    facet_dims: Dict[str, Sequence[str]],
    max_attrs_per_combo: int,
    max_combos: int,
    rng: np.random.Generator,
) -> List[Tuple[Tuple[str, str], ...]]:
    """Sample ``max_combos`` facet combinations involving up to
    ``max_attrs_per_combo`` attributes.

    Each combination is an ordered tuple of (attr_name, value) pairs.
    Combinations are sampled (not enumerated) because the full
    combinatorial space is intractable, which mirrors what real sites
    emit in practice.
    """
    attr_names = list(facet_dims.keys())
    if not attr_names:
        return []
    combos: List[Tuple[Tuple[str, str], ...]] = []
    seen: set = set()
    attempts = 0
    target = max_combos
    while len(combos) < target and attempts < target * 20:
        attempts += 1
        k = int(rng.integers(1, max_attrs_per_combo + 1))
        k = min(k, len(attr_names))
        attrs = sorted(rng.choice(attr_names, size=k, replace=False).tolist())
        pairs = []
        for a in attrs:
            values = facet_dims[a]
            v = values[int(rng.integers(0, len(values)))]
            pairs.append((a, v))
        key = tuple(pairs)
        if key in seen:
            continue
        seen.add(key)
        combos.append(key)
    return combos


def _facet_url(category: str, pairs: Tuple[Tuple[str, str], ...]) -> str:
    qs = "&".join(f"{a}={v}" for a, v in pairs)
    return f"/c/{category}?{qs}"


# ---------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------


def generate_site(
    n_products: int = 5_000,
    n_categories: int = 40,
    facet_dims: Optional[Dict[str, Sequence[str]]] = None,
    paginate: bool = True,
    products_per_page: int = 24,
    facet_combos_per_category: int = 60,
    max_attrs_per_combo: int = 4,
    include_search_urls: int = 0,
    include_param_urls: bool = True,
    seed: int = 0,
) -> SiteGraph:
    """Generate a synthetic e-commerce URL universe and link graph.

    Parameters
    ----------
    n_products:
        Number of canonical product URLs.
    n_categories:
        Number of leaf category URLs. Each product is randomly assigned
        to one category.
    facet_dims:
        Mapping from facet attribute name to the list of legal values.
        Defaults to a six-facet example (``color``, ``size``, ``brand``,
        ``material``, ``price``, ``rating``).
    paginate:
        If ``True``, emit ``?page=N`` URLs whenever a category overflows
        ``products_per_page``.
    products_per_page:
        Page size used to derive how many pagination URLs each category
        needs.
    facet_combos_per_category:
        How many distinct facet combinations to emit per category. Real
        sites emit a tiny fraction of the theoretical combinatorial space
        and we sample to match.
    max_attrs_per_combo:
        Largest number of facet attributes that can appear in a single
        combination.
    include_search_urls:
        If positive, generate ``include_search_urls`` synthetic internal
        search URLs (``/search?q=...``). Set to 0 to omit.
    include_param_urls:
        If ``True``, generate sort and view parameter URLs
        (``?sort=...``, ``?view=...``) on each category.
    seed:
        RNG seed.

    Returns
    -------
    SiteGraph
    """
    rng = np.random.default_rng(seed)

    if facet_dims is None:
        facet_dims = {
            "color": ["red", "blue", "green", "black", "white", "grey"],
            "size": ["xs", "s", "m", "l", "xl"],
            "brand": [f"brand{i}" for i in range(1, 16)],
            "material": ["cotton", "wool", "linen", "synthetic", "leather"],
            "price": ["under-25", "25-50", "50-100", "100-250", "over-250"],
            "rating": ["3plus", "4plus", "5"],
        }

    records: List[Dict] = []
    edges: List[Tuple[str, str]] = []

    homepage = "/"
    records.append({
        "url": homepage,
        "url_type": URL_TYPE_CATEGORY,
        "category": None,
        "depth": 0,
        "freshness": 1.0,
        "popularity": 1.0,
        "value_tier": 1,
        "canonical_target": homepage,
    })

    # categories
    category_urls: List[str] = []
    for ci in range(n_categories):
        cat = _slug("cat", ci + 1)
        url = f"/c/{cat}"
        category_urls.append(url)
        records.append({
            "url": url,
            "url_type": URL_TYPE_CATEGORY,
            "category": cat,
            "depth": 1,
            "freshness": float(rng.beta(2.5, 1.2)),
            "popularity": float(rng.beta(2.0, 1.0)),
            "value_tier": 1 if ci < n_categories // 4 else 2,
            "canonical_target": url,
        })
        edges.append((homepage, url))

    # products, assigned to categories
    cat_assignment = rng.integers(0, n_categories, size=n_products)
    products_per_cat: Dict[str, List[str]] = {c: [] for c in category_urls}
    for pi in range(n_products):
        sku = _slug("sku", pi + 1)
        url = f"/p/{sku}"
        cat = category_urls[int(cat_assignment[pi])]
        products_per_cat[cat].append(url)
        records.append({
            "url": url,
            "url_type": URL_TYPE_PRODUCT,
            "category": cat.split("/")[-1],
            "depth": 2,
            "freshness": float(rng.beta(1.8, 1.6)),
            # popularity is heavy-tailed; a small head dominates
            "popularity": float(rng.pareto(2.5) + 0.05),
            "value_tier": 1 if rng.random() < 0.25 else 2,
            "canonical_target": url,
        })
        edges.append((cat, url))

    # pagination per category
    if paginate:
        for cat in category_urls:
            n_in_cat = len(products_per_cat[cat])
            pages = int(np.ceil(n_in_cat / max(1, products_per_page)))
            for page in range(2, pages + 1):
                url = f"{cat}?page={page}"
                records.append({
                    "url": url,
                    "url_type": URL_TYPE_PAGINATION,
                    "category": cat.split("/")[-1],
                    "depth": 2,
                    "freshness": 0.4,
                    "popularity": 0.05,
                    "value_tier": 3,
                    "canonical_target": cat,
                })
                edges.append((cat, url))

    # faceted navigation
    for cat_url in category_urls:
        cat = cat_url.split("/")[-1]
        combos = _facet_combinations(
            dict(facet_dims),
            max_attrs_per_combo=max_attrs_per_combo,
            max_combos=facet_combos_per_category,
            rng=rng,
        )
        for pairs in combos:
            url = _facet_url(cat, pairs)
            records.append({
                "url": url,
                "url_type": URL_TYPE_FACET,
                "category": cat,
                "depth": 2,
                "freshness": float(rng.beta(0.7, 2.5)),
                "popularity": float(rng.beta(0.5, 3.0)),
                "value_tier": 3,
                "canonical_target": cat_url,
            })
            edges.append((cat_url, url))
            # cross-link some facets to siblings, modelling the typical
            # filter-rail behavior that exposes many facets per page.
            if rng.random() < 0.18:
                # pick another category to model cross-rail navigation
                other = category_urls[int(rng.integers(0, len(category_urls)))]
                edges.append((other, url))

    # sort + view parameter URLs
    if include_param_urls:
        param_specs = [
            ("sort", ["price-asc", "price-desc", "newest", "popular"]),
            ("view", ["grid", "list", "compact"]),
        ]
        for cat_url in category_urls:
            for pname, values in param_specs:
                for v in values:
                    url = f"{cat_url}?{pname}={v}"
                    records.append({
                        "url": url,
                        "url_type": URL_TYPE_PARAMETER,
                        "category": cat_url.split("/")[-1],
                        "depth": 2,
                        "freshness": 0.3,
                        "popularity": 0.02,
                        "value_tier": 3,
                        "canonical_target": cat_url,
                    })
                    edges.append((cat_url, url))

    # internal search URLs (typically a robots.txt gap)
    for si in range(include_search_urls):
        q = _slug("q", si + 1)
        url = f"/search?q={q}"
        records.append({
            "url": url,
            "url_type": URL_TYPE_SEARCH,
            "category": None,
            "depth": 1,
            "freshness": 0.2,
            "popularity": 0.01,
            "value_tier": 3,
            "canonical_target": url,
        })
        # search URLs are reachable from the homepage in this synthetic model
        edges.append((homepage, url))

    frame = pd.DataFrame.from_records(records)
    if frame["url"].duplicated().any():
        # very small chance of collision; deduplicate by keeping first
        frame = frame.drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)
    frame = frame.set_index("url", drop=True)

    graph = nx.DiGraph()
    graph.add_nodes_from(frame.index)
    # filter edges to existing nodes (dedup may have removed some)
    valid_nodes = set(frame.index)
    graph.add_edges_from((u, v) for u, v in edges if u in valid_nodes and v in valid_nodes)

    return SiteGraph(urls=frame, graph=graph, homepage=homepage)


def _ensure_iterable(obj: Iterable) -> List:
    return list(obj)
