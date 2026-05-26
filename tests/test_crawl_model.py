"""Tests for the CrawlAllocator model."""

import math

import numpy as np

from crawl_budget_simulator import CrawlAllocator, generate_site


def test_crawl_share_is_a_probability_distribution():
    site = generate_site(n_products=200, n_categories=8, facet_combos_per_category=10, seed=10)
    alloc = CrawlAllocator(site, daily_budget=50_000).run()
    share = alloc.crawl_share
    # all in [0, 1]
    assert (share >= 0).all()
    assert (share <= 1).all()
    # sum to 1
    assert math.isclose(share.sum(), 1.0, abs_tol=1e-6)


def test_fetches_per_day_sums_to_budget():
    site = generate_site(n_products=150, n_categories=6, facet_combos_per_category=8, seed=11)
    alloc = CrawlAllocator(site, daily_budget=20_000).run()
    total = alloc.fetches_per_day.sum()
    # multinomial expectation, allow rounding error
    assert math.isclose(total, 20_000, rel_tol=1e-3)


def test_top_consumers_returns_dataframe_of_correct_size():
    site = generate_site(n_products=100, n_categories=5, facet_combos_per_category=8, seed=12)
    alloc = CrawlAllocator(site, daily_budget=10_000).run()
    top = alloc.top_consumers(k=10)
    assert len(top) == 10
    # sorted descending
    assert top["fetches_per_day"].is_monotonic_decreasing


def test_type_priors_change_distribution():
    site = generate_site(n_products=300, n_categories=10, facet_combos_per_category=30, seed=13)
    base = CrawlAllocator(site, daily_budget=50_000).run()
    # boost facet prior aggressively
    biased = CrawlAllocator(
        site,
        daily_budget=50_000,
        type_priors={
            "category": 1.0,
            "product": 1.0,
            "facet": 5.0,
            "pagination": 0.5,
            "parameter": 0.5,
            "search": 0.5,
        },
    ).run()
    # facets should consume a larger share when boosted
    base_facet_share = base.share_by_type().get("facet", 0.0)
    biased_facet_share = biased.share_by_type().get("facet", 0.0)
    assert biased_facet_share > base_facet_share
