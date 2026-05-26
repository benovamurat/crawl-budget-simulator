"""Tests for the diagnostics module.

The headline property we exercise: a sensible faceted-navigation
remediation (block a high-cardinality filter parameter and internal
search) reduces crawl waste in a simulated log.
"""

import pandas as pd

from crawl_budget_simulator import (
    CrawlAllocator,
    FacetParamRule,
    RobotsBlock,
    apply_pipeline,
    coverage_by_value_tier,
    crawl_waste,
    generate_site,
    recommend_interventions,
    simulate_bot_log,
)


def _baseline():
    site = generate_site(
        n_products=600,
        n_categories=12,
        facet_combos_per_category=40,
        include_search_urls=40,
        seed=99,
    )
    alloc = CrawlAllocator(site, daily_budget=30_000).run()
    return site, alloc


def test_crawl_waste_reports_total_and_share():
    site, alloc = _baseline()
    log = simulate_bot_log(alloc, days=14, seed=33)
    out = crawl_waste(log)
    assert out["total_fetches"] > 0
    assert 0.0 <= out["waste_share"] <= 1.0
    assert 0.0 <= out["share_canonical"] <= 1.0
    assert sum(out["share_by_type"].values()) > 0.99


def test_waste_decreases_after_sensible_intervention():
    site, alloc = _baseline()
    base_log = simulate_bot_log(alloc, days=14, seed=34)
    base_waste = crawl_waste(base_log)["waste_share"]

    # block the two highest-cardinality faceted parameters and internal search
    pipeline = [
        FacetParamRule(param="color", action="disallow"),
        FacetParamRule(param="brand", action="disallow"),
        FacetParamRule(param="material", action="disallow"),
        RobotsBlock(pattern="/search?"),
    ]
    new_site = apply_pipeline(site, pipeline)
    new_alloc = CrawlAllocator(new_site, daily_budget=30_000).run()
    new_log = simulate_bot_log(new_alloc, days=14, seed=35)
    new_waste = crawl_waste(new_log)["waste_share"]

    assert new_waste < base_waste, f"expected waste reduction, got {base_waste:.3f} -> {new_waste:.3f}"


def test_recommend_interventions_ranks_by_recovery():
    site, alloc = _baseline()
    candidates = [
        FacetParamRule(param="color", action="disallow", name="block-color"),
        FacetParamRule(param="brand", action="disallow", name="block-brand"),
        FacetParamRule(param="material", action="disallow", name="block-material"),
        FacetParamRule(param="sort", action="canonical", name="canonical-sort"),
        FacetParamRule(param="view", action="ignore", name="noop-view"),
    ]
    value_map = {
        "product": 1.0,
        "category": 1.0,
        "pagination": 0.4,
        "facet": 0.05,
        "parameter": 0.02,
        "search": 0.0,
    }
    recs = recommend_interventions(alloc, value_map, candidates)
    # sorted descending by valuable-share recovered
    scores = [r.valuable_share_recovered for r in recs]
    assert scores == sorted(scores, reverse=True)
    # the noop should be at or near the bottom (close to zero)
    noop = next(r for r in recs if r.name == "noop-view")
    assert abs(noop.valuable_share_recovered) < 1e-6


def test_coverage_by_value_tier_increases_for_high_value():
    site, alloc = _baseline()
    base_log = simulate_bot_log(alloc, days=14, seed=36)
    base_cov = coverage_by_value_tier(base_log, site)
    base_t1 = base_cov.loc[base_cov["value_tier"] == 1, "coverage"].iloc[0]

    pipeline = [
        FacetParamRule(param="color", action="disallow"),
        FacetParamRule(param="brand", action="disallow"),
        FacetParamRule(param="material", action="disallow"),
        RobotsBlock(pattern="/search?"),
    ]
    new_site = apply_pipeline(site, pipeline)
    new_alloc = CrawlAllocator(new_site, daily_budget=30_000).run()
    new_log = simulate_bot_log(new_alloc, days=14, seed=37)
    new_cov = coverage_by_value_tier(new_log, new_site)
    new_t1 = new_cov.loc[new_cov["value_tier"] == 1, "coverage"].iloc[0]

    assert new_t1 >= base_t1
