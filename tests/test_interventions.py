"""Tests for the intervention transforms."""

import re

import pandas as pd

from crawl_budget_simulator import (
    CanonicalRule,
    CrawlAllocator,
    FacetParamRule,
    RobotsBlock,
    URLRewrite,
    apply_pipeline,
    generate_site,
)


def test_robots_block_removes_urls():
    site = generate_site(n_products=200, n_categories=8, facet_combos_per_category=15, seed=20)
    before = len(site)
    color_count = site.urls.index.to_series().str.contains("color=").sum()
    assert color_count > 0
    after_site = RobotsBlock(pattern="color=").apply(site)
    assert "color=" not in "|".join(after_site.urls.index.tolist())
    assert len(after_site) == before - color_count


def test_canonical_rule_does_not_remove_urls_but_lowers_prior():
    site = generate_site(n_products=200, n_categories=8, facet_combos_per_category=15, seed=21)
    color_count_before = site.urls.index.to_series().str.contains("color=").sum()
    rule = CanonicalRule(pattern="color=", share_factor=0.1)
    after_site = rule.apply(site)
    # URL count preserved
    assert len(after_site) == len(site)
    color_count_after = after_site.urls.index.to_series().str.contains("color=").sum()
    assert color_count_after == color_count_before
    # the matched URLs' priors should have shrunk
    matched_before = site.urls[site.urls.index.str.contains("color=")]
    matched_after = after_site.urls[after_site.urls.index.str.contains("color=")]
    assert matched_after["freshness"].sum() < matched_before["freshness"].sum()
    assert matched_after["popularity"].sum() < matched_before["popularity"].sum()


def test_facet_param_rule_disallow_equivalent_to_robots_block():
    site = generate_site(n_products=200, n_categories=8, facet_combos_per_category=15, seed=22)
    by_facet_rule = FacetParamRule(param="brand", action="disallow").apply(site)
    by_robots_block = RobotsBlock(pattern="brand=").apply(site)
    assert set(by_facet_rule.urls.index) == set(by_robots_block.urls.index)


def test_facet_param_rule_ignore_is_no_op():
    site = generate_site(n_products=100, n_categories=5, facet_combos_per_category=8, seed=23)
    out = FacetParamRule(param="size", action="ignore").apply(site)
    assert set(out.urls.index) == set(site.urls.index)


def test_url_rewrite_changes_url_shape_and_preserves_count():
    site = generate_site(
        n_products=400,
        n_categories=8,
        facet_combos_per_category=5,
        products_per_page=20,  # force pagination
        seed=24,
    )
    pag_count = (site.urls["url_type"] == "pagination").sum()
    assert pag_count > 0
    after = URLRewrite(pattern=r"\?page=(\d+)", replacement=r"/page/\1").apply(site)
    # no URL should still match the old shape
    assert not any("?page=" in u for u in after.urls.index)
    # and the rewritten URLs are present
    assert any("/page/" in u for u in after.urls.index)
    # row count unchanged
    assert len(after) == len(site)


def test_pipeline_applies_in_order():
    site = generate_site(n_products=200, n_categories=8, facet_combos_per_category=15, seed=25)
    out = apply_pipeline(
        site,
        [
            RobotsBlock(pattern="color="),
            RobotsBlock(pattern="size="),
            URLRewrite(pattern=r"\?page=(\d+)", replacement=r"/page/\1"),
        ],
    )
    joined = "|".join(out.urls.index)
    assert "color=" not in joined
    assert "size=" not in joined
    assert "?page=" not in joined
