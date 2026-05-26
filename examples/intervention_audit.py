"""Intervention audit on a larger synthetic catalog.

Walks the URL-cleanup decision tree from the article:

1. Block faceted parameters that have no SEO value (color, size,
   material, price-bucket, rating).
2. Canonical-consolidate the sort and view parameters.
3. Block internal search.
4. URL-rewrite pagination from ``?page=N`` to ``/page/N`` (purely a
   shape change, no budget effect by itself; included to show the
   transform).

Run from the repo root:

    python examples/intervention_audit.py
"""

from __future__ import annotations

import pandas as pd

from crawl_budget_simulator import (
    CanonicalRule,
    CrawlAllocator,
    FacetParamRule,
    RobotsBlock,
    URLRewrite,
    apply_pipeline,
    crawl_waste,
    coverage_by_value_tier,
    generate_site,
    plot_before_after,
    recommend_interventions,
    simulate_bot_log,
)


def main() -> None:
    site = generate_site(
        n_products=6_000,
        n_categories=40,
        facet_combos_per_category=150,
        max_attrs_per_combo=5,
        include_search_urls=250,
        seed=42,
    )
    print(f"Synthetic catalog: {len(site):,} URLs")
    type_counts = site.urls["url_type"].value_counts()
    print(type_counts.to_string())
    print()

    baseline = CrawlAllocator(site, daily_budget=400_000).run()
    baseline_log = simulate_bot_log(baseline, days=28, seed=101)
    base_waste = crawl_waste(baseline_log)
    print(f"Baseline waste share: {base_waste['waste_share'] * 100:.1f}%")
    print(f"Baseline canonical (product+category) share: {base_waste['share_canonical'] * 100:.1f}%")
    print()

    # rank single-rule interventions
    value_map = {
        "product": 1.0,
        "category": 1.0,
        "pagination": 0.4,
        "facet": 0.05,
        "parameter": 0.02,
        "search": 0.0,
    }
    candidates = [
        FacetParamRule(param="color", action="disallow", name="block-color"),
        FacetParamRule(param="size", action="disallow", name="block-size"),
        FacetParamRule(param="brand", action="canonical", name="canonical-brand"),
        FacetParamRule(param="material", action="disallow", name="block-material"),
        FacetParamRule(param="price", action="disallow", name="block-price-bucket"),
        FacetParamRule(param="rating", action="disallow", name="block-rating"),
        FacetParamRule(param="sort", action="canonical", name="canonical-sort"),
        FacetParamRule(param="view", action="canonical", name="canonical-view"),
        RobotsBlock(pattern="/search?", name="block-internal-search"),
    ]
    recs = recommend_interventions(baseline, value_map, candidates)
    print("Single-rule rankings:")
    rows = [r.to_dict() for r in recs]
    print(
        pd.DataFrame(rows)[
            ["name", "valuable_share_recovered", "waste_share_before", "waste_share_after"]
        ]
        .assign(
            valuable_share_recovered=lambda d: (d["valuable_share_recovered"] * 100).round(2),
            waste_share_before=lambda d: (d["waste_share_before"] * 100).round(2),
            waste_share_after=lambda d: (d["waste_share_after"] * 100).round(2),
        )
        .to_string(index=False)
    )
    print()

    # stack the full remediation
    pipeline = [
        FacetParamRule(param="color", action="disallow"),
        FacetParamRule(param="size", action="disallow"),
        FacetParamRule(param="material", action="disallow"),
        FacetParamRule(param="price", action="disallow"),
        FacetParamRule(param="rating", action="disallow"),
        FacetParamRule(param="brand", action="canonical"),
        FacetParamRule(param="sort", action="canonical"),
        FacetParamRule(param="view", action="canonical"),
        RobotsBlock(pattern="/search?"),
        URLRewrite(pattern=r"\?page=(\d+)", replacement=r"/page/\1"),
    ]
    post_site = apply_pipeline(site, pipeline)
    post = CrawlAllocator(post_site, daily_budget=400_000).run()
    post_log = simulate_bot_log(post, days=28, seed=102)
    post_waste = crawl_waste(post_log)

    print("After full remediation:")
    print(f"  URL universe: {len(post_site):,} (was {len(site):,})")
    print(
        f"  Waste share: {post_waste['waste_share'] * 100:.1f}% "
        f"(was {base_waste['waste_share'] * 100:.1f}%)"
    )
    print(
        f"  Canonical (product+category) share: {post_waste['share_canonical'] * 100:.1f}% "
        f"(was {base_waste['share_canonical'] * 100:.1f}%)"
    )

    cov_before = coverage_by_value_tier(baseline_log, site)
    cov_after = coverage_by_value_tier(post_log, post_site)
    print()
    print("Tier-1 (high-value) coverage:")
    t1b = cov_before.loc[cov_before["value_tier"] == 1, "coverage"].iloc[0]
    t1a = cov_after.loc[cov_after["value_tier"] == 1, "coverage"].iloc[0]
    print(f"  before: {t1b * 100:.1f}%   after: {t1a * 100:.1f}%")

    fig = plot_before_after(baseline, post, title="Crawl-share by URL type: before vs after")
    fig.savefig("intervention_audit_before_after.png", dpi=120, bbox_inches="tight")
    print("Saved: intervention_audit_before_after.png")


if __name__ == "__main__":
    main()
