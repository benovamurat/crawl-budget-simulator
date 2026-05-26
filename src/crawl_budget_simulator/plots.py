"""Matplotlib visualisations.

* ``plot_fetch_distribution`` -- horizontal bar of fetches per URL type,
  modelled on the article's "Daily Googlebot Fetch Distribution by URL
  Type" chart.
* ``plot_crawl_share_heatmap`` -- url-type by value-tier heatmap.
* ``plot_before_after`` -- side-by-side fetches-by-type comparison
  between a baseline and a post-intervention allocator.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg", force=False)  # only set if no backend already
import matplotlib.pyplot as plt

from .crawl_model import CrawlAllocator


_BLUE = "#1e3a5f"
_MID = "#3c6e9a"
_RED = "#c44536"


def plot_fetch_distribution(
    allocator: CrawlAllocator,
    title: str = "Daily Googlebot fetches by URL type",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Horizontal bar of fetches per URL type."""
    fetches = allocator.fetches_by_type().sort_values(ascending=True)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 3 + 0.3 * len(fetches)))
    else:
        fig = ax.figure
    colors = [_RED if t in {"facet", "parameter", "search"} else _BLUE for t in fetches.index]
    ax.barh(fetches.index, fetches.values, color=colors)
    for i, (label, value) in enumerate(zip(fetches.index, fetches.values)):
        ax.text(
            value,
            i,
            f"  {int(value):,}",
            va="center",
            ha="left",
            fontsize=9,
        )
    ax.set_xlabel("fetches per day")
    ax.set_ylabel("URL type")
    ax.set_title(title)
    ax.grid(True, axis="x", linestyle=":", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_crawl_share_heatmap(
    allocator: CrawlAllocator,
    title: str = "Crawl-share by URL type and value tier",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """URL-type x value-tier heatmap of crawl share."""
    df = allocator.site.urls.assign(share=allocator.crawl_share)
    pivot = (
        df.groupby(["url_type", "value_tier"])["share"]
        .sum()
        .unstack(fill_value=0.0)
        .reindex(sorted(df["url_type"].unique()))
        .sort_index()
    )
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 3 + 0.3 * len(pivot)))
    else:
        fig = ax.figure
    cmap = plt.get_cmap("Blues")
    im = ax.imshow(pivot.values, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"tier {c}" for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            ax.text(
                j,
                i,
                f"{v * 100:.1f}%",
                ha="center",
                va="center",
                color="white" if v > pivot.values.max() * 0.55 else "black",
                fontsize=9,
            )
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="crawl share")
    plt.tight_layout()
    return fig


def plot_before_after(
    before: CrawlAllocator,
    after: CrawlAllocator,
    title: str = "Crawl-share by URL type, before vs after intervention",
    ax: Optional[plt.Axes] = None,
) -> plt.Figure:
    """Side-by-side bar of share-by-type for two allocators."""
    a = before.share_by_type()
    b = after.share_by_type()
    idx = sorted(set(a.index).union(b.index))
    a = a.reindex(idx, fill_value=0.0)
    b = b.reindex(idx, fill_value=0.0)
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 3 + 0.4 * len(idx)))
    else:
        fig = ax.figure
    width = 0.38
    y = np.arange(len(idx))
    ax.barh(y - width / 2, a.values * 100, height=width, color=_MID, label="before")
    ax.barh(y + width / 2, b.values * 100, height=width, color=_BLUE, label="after")
    ax.set_yticks(y)
    ax.set_yticklabels(idx)
    ax.set_xlabel("crawl share (%)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(True, axis="x", linestyle=":", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig
