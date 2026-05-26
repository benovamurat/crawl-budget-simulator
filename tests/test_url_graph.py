"""Tests for the URL-graph generator."""

import pandas as pd
import networkx as nx

from crawl_budget_simulator import (
    generate_site,
    URL_TYPE_PRODUCT,
    URL_TYPE_CATEGORY,
    URL_TYPE_FACET,
    URL_TYPE_PAGINATION,
    URL_TYPE_PARAMETER,
    URL_TYPE_SEARCH,
)


def test_size_matches_inputs():
    site = generate_site(
        n_products=200,
        n_categories=10,
        facet_combos_per_category=15,
        include_search_urls=10,
        seed=1,
    )
    counts = site.urls["url_type"].value_counts()
    # exactly n_products product URLs
    assert counts.get(URL_TYPE_PRODUCT, 0) == 200
    # exactly n_categories category leaves + 1 homepage
    assert counts.get(URL_TYPE_CATEGORY, 0) == 10 + 1
    # exactly include_search_urls search URLs
    assert counts.get(URL_TYPE_SEARCH, 0) == 10
    # parameter URLs: 4 sort values + 3 view values = 7 per category
    assert counts.get(URL_TYPE_PARAMETER, 0) == 10 * (4 + 3)
    # facet URLs cap at n_categories * facet_combos_per_category, may be smaller
    # if the sampler hits the duplicate budget cap.
    assert counts.get(URL_TYPE_FACET, 0) <= 10 * 15
    assert counts.get(URL_TYPE_FACET, 0) > 0


def test_graph_is_a_digraph_with_consistent_nodes():
    site = generate_site(n_products=100, n_categories=5, facet_combos_per_category=10, seed=2)
    assert isinstance(site.graph, nx.DiGraph)
    # every graph node corresponds to a URL row, and vice versa
    assert set(site.graph.nodes) == set(site.urls.index)
    # every edge endpoint is a known URL
    for u, v in site.graph.edges:
        assert u in site.urls.index
        assert v in site.urls.index


def test_homepage_links_to_all_categories():
    site = generate_site(n_products=50, n_categories=8, facet_combos_per_category=5, seed=3)
    homepage_targets = set(site.graph.successors("/"))
    # all category leaves should be linked from homepage
    cat_urls = set(site.by_type(URL_TYPE_CATEGORY).index) - {"/"}
    assert cat_urls.issubset(homepage_targets)


def test_pagination_only_when_overflowing():
    site = generate_site(
        n_products=200,
        n_categories=5,
        facet_combos_per_category=5,
        products_per_page=100,  # large => few overflow pages
        seed=4,
    )
    # at most 5 categories * (ceil(200/100) - 1) = 5 pagination URLs in expectation
    n_pag = (site.urls["url_type"] == URL_TYPE_PAGINATION).sum()
    assert n_pag <= 5 * 5  # generous upper bound


def test_value_tier_distribution_present():
    site = generate_site(n_products=200, n_categories=8, facet_combos_per_category=10, seed=5)
    tiers = site.urls["value_tier"].unique()
    assert set(tiers).issubset({1, 2, 3})
