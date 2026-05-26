"""Synthetic Googlebot log replay.

Given a fitted ``CrawlAllocator``, we model the daily fetch realisation
as a multinomial draw of ``daily_budget`` samples over the crawl-share
distribution. Real Googlebot does not draw IID multinomially -- the
within-day order depends on the host scheduler and the previous day's
results -- but the daily totals are well-approximated by the
multinomial, which is what the diagnostics consume.

The output is a long-format DataFrame with one row per (date, URL) where
``fetches > 0``, plus the URL metadata columns. This shape matches what
log-file parsers like Splunk or ELK produce when grouped by day and
URL, and is what the article's "28-day log analysis" workflow operates
on.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Optional, Union

import numpy as np
import pandas as pd

from .crawl_model import CrawlAllocator


def simulate_bot_log(
    allocator: CrawlAllocator,
    days: int = 28,
    start_date: Optional[date] = None,
    daily_jitter: float = 0.06,
    seed: int = 0,
) -> pd.DataFrame:
    """Replay ``days`` of synthetic Googlebot fetches.

    Parameters
    ----------
    allocator:
        A fitted ``CrawlAllocator``. If not yet fitted, ``.run()`` will
        be called once.
    days:
        Number of consecutive days to simulate.
    start_date:
        First date in the log. Defaults to 28 days before today
        (matching the standard 28-day rolling window used in real
        log-file analysis).
    daily_jitter:
        Standard deviation of the lognormal multiplier applied to each
        day's budget, modelling the day-to-day variation Googlebot
        shows in practice.
    seed:
        RNG seed.

    Returns
    -------
    pandas.DataFrame
        Columns: ``date``, ``url``, ``fetches``, ``url_type``,
        ``category``, ``value_tier``. One row per (date, URL) pair where
        ``fetches > 0``.
    """
    if allocator.crawl_share_ is None:
        allocator.run()
    share = allocator.crawl_share.values.astype(float)
    share = share / share.sum()  # safety renormalise
    urls = allocator.site.urls.index.values
    meta = allocator.site.urls[["url_type", "category", "value_tier"]]

    rng = np.random.default_rng(seed)
    if start_date is None:
        start_date = date.today() - timedelta(days=days)

    daily_budget = int(allocator.daily_budget)
    frames = []
    for d in range(days):
        jitter = float(rng.lognormal(mean=0.0, sigma=daily_jitter))
        budget = max(1, int(round(daily_budget * jitter)))
        counts = rng.multinomial(budget, share)
        nz = np.where(counts > 0)[0]
        if nz.size == 0:
            continue
        day_date = start_date + timedelta(days=d)
        frame = pd.DataFrame({
            "date": np.repeat(np.datetime64(day_date), nz.size),
            "url": urls[nz],
            "fetches": counts[nz].astype(int),
        })
        frames.append(frame)

    if not frames:
        return pd.DataFrame(
            columns=["date", "url", "fetches", "url_type", "category", "value_tier"]
        )

    out = pd.concat(frames, ignore_index=True)
    joined = out.merge(meta, left_on="url", right_index=True, how="left")
    joined["date"] = pd.to_datetime(joined["date"])
    return joined[["date", "url", "fetches", "url_type", "category", "value_tier"]]
