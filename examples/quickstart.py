"""Quickstart: generate a synthetic catalog, model crawl allocation,
simulate a Googlebot log, and identify the waste.

Run from the repo root:

    python examples/quickstart.py
"""

from __future__ import annotations

from crawl_budget_simulator import (
    CrawlAllocator,
    FacetParamRule,
    RobotsBlock,
    crawl_waste,
    coverage_by_value_tier,
    generate_site,
    plot_before_after,
    plot_fetch_distribution,
    recommend_interventions,
    simulate_bot_log,
)


def main() -> None:
    print("Crawl-budget simulator: quickstart")
    print("=" * 60)

    # 1. Generate a medium synthetic catalog (~10k URLs by default)
    site = generate_site(
        n_products=2_500,
        n_categories=25,
        facet_combos_per_category=80,
        include_search_urls=80,
        seed=7,
    )
    print(f"Generated synthetic site: {len(site):,} URLs")
    print(site.urls["url_type"].value_counts().to_string())
    print()

    # 2. Allocate crawl share
    baseline = CrawlAllocator(site, daily_budget=120_000).run()
    print("Baseline crawl share by URL type:")
    print((baseline.share_by_type() * 100).round(2).to_string())
    print()
    print("Baseline expected daily fetches by URL type:")
    print(baseline.fetches_by_type().to_string())
    print()

    # 3. Simulate a 28-day Googlebot log
    log = simulate_bot_log(baseline, days=28, seed=11)
    waste = crawl_waste(log)
    print(
        f"Simulated 28-day log: {waste['total_fetches']:,} total fetches, "
        f"{waste['waste_share'] * 100:.1f}% on facet/parameter/search URLs"
    )
    print()
    print("Coverage by value tier:")
    cov = coverage_by_value_tier(log, site)
    print(cov.to_string(index=False))
    print()

    # 4. Score candidate interventions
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
        RobotsBlock(pattern="/search?", name="block-internal-search"),
        FacetParamRule(param="sort", action="disallow", name="block-sort"),
        FacetParamRule(param="view", action="disallow", name="block-view"),
    ]
    recs = recommend_interventions(baseline, value_map, candidates)
    print("Intervention recommendations (ranked by valuable-share recovered):")
    for r in recs:
        print(
            f"  {r.name:<28} valuable +{r.valuable_share_recovered * 100:+.2f}pp"
            f"   waste {r.waste_share_after * 100:.1f}%  (was {r.waste_share_before * 100:.1f}%)"
        )
    print()

    # 5. Apply the top-3 interventions stack and report the before/after
    from crawl_budget_simulator import apply_pipeline

    top = [r.intervention for r in recs[:3]]
    post_site = apply_pipeline(site, top)
    post = CrawlAllocator(post_site, daily_budget=120_000).run()
    waste_after = crawl_waste(simulate_bot_log(post, days=28, seed=13))
    print(
        "After top-3 interventions: "
        f"{waste_after['waste_share'] * 100:.1f}% waste "
        f"(was {waste['waste_share'] * 100:.1f}%)"
    )

    # 6. Save plots
    fig1 = plot_fetch_distribution(baseline, title="Baseline daily fetches by type")
    fig1.savefig("quickstart_fetches.png", dpi=120, bbox_inches="tight")
    fig2 = plot_before_after(baseline, post, title="Before vs after top-3 interventions")
    fig2.savefig("quickstart_before_after.png", dpi=120, bbox_inches="tight")
    print("Saved: quickstart_fetches.png, quickstart_before_after.png")


if __name__ == "__main__":
    main()
