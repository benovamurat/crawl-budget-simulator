"""Convenience scenario generators.

A handful of opinionated presets that wire together
``generate_site`` and ``CrawlAllocator`` for canonical use cases:

* ``small_demo`` -- ~2k-URL site, fast to iterate, used by tests.
* ``medium_catalog`` -- ~20k-URL site, used by the quickstart.
* ``large_catalog`` -- ~100k-URL site, used by the intervention audit.

Each returns a tuple ``(site, allocator)``.
"""

from __future__ import annotations

from typing import Tuple

from .url_graph import SiteGraph, generate_site
from .crawl_model import CrawlAllocator


def small_demo(seed: int = 0) -> Tuple[SiteGraph, CrawlAllocator]:
    site = generate_site(
        n_products=300,
        n_categories=8,
        facet_dims={
            "color": ["red", "blue", "green"],
            "size": ["s", "m", "l"],
            "brand": ["acme", "ova", "nimbus"],
            "price": ["low", "mid", "high"],
        },
        facet_combos_per_category=20,
        max_attrs_per_combo=3,
        include_search_urls=15,
        seed=seed,
    )
    allocator = CrawlAllocator(site, daily_budget=10_000).run()
    return site, allocator


def medium_catalog(seed: int = 0) -> Tuple[SiteGraph, CrawlAllocator]:
    site = generate_site(
        n_products=4_000,
        n_categories=30,
        facet_combos_per_category=80,
        max_attrs_per_combo=4,
        include_search_urls=120,
        seed=seed,
    )
    allocator = CrawlAllocator(site, daily_budget=200_000).run()
    return site, allocator


def large_catalog(seed: int = 0) -> Tuple[SiteGraph, CrawlAllocator]:
    site = generate_site(
        n_products=20_000,
        n_categories=60,
        facet_combos_per_category=300,
        max_attrs_per_combo=5,
        include_search_urls=400,
        seed=seed,
    )
    allocator = CrawlAllocator(site, daily_budget=1_200_000).run()
    return site, allocator
