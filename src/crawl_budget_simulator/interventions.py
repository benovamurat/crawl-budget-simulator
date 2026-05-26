"""Intervention transforms.

Each intervention takes a ``SiteGraph`` and returns a new ``SiteGraph``
with the URL universe transformed. The transforms model the four
remediation tools that appear in the URL-cleanup decision tree:

* ``RobotsBlock`` -- drop URLs that match a pattern (``Disallow``). The
  URLs disappear from the crawl universe; their inbound edges are
  removed.
* ``CanonicalRule`` -- rewrite the ``canonical_target`` of matched URLs
  to a destination URL. The URLs remain crawlable (so Googlebot still
  consumes budget reading them), but their value is consolidated. We
  model this by sharing their per-URL prior with the canonical target,
  reflecting that Google reduces recrawl frequency on consolidated URLs
  over time.
* ``FacetParamRule`` -- combined rule for facet/query parameters. Choose
  ``"disallow"`` (same as a robots block on the parameter), ``"canonical"``
  (rewrite canonical to the parameter-less URL), or ``"ignore"``
  (pass-through, used in tests/diagnostics to confirm a no-op).
* ``URLRewrite`` -- rewrite matching URLs to a new shape (e.g., collapse
  ``?page=N`` to ``/page/N``). Edges are rewired to the new URL.

All interventions are composable via ``InterventionPipeline``.

The pattern argument in each rule is a substring match by default, which
is the simplest model of a robots.txt or canonical rule. For users who
want regex, set ``regex=True``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence
import re

import numpy as np
import pandas as pd
import networkx as nx

from .url_graph import (
    SiteGraph,
    URL_TYPE_FACET,
    URL_TYPE_PARAMETER,
    URL_TYPE_SEARCH,
)


# ---------------------------------------------------------------------------
# matching helpers
# ---------------------------------------------------------------------------


def _matcher(pattern: str, regex: bool) -> Callable[[str], bool]:
    if regex:
        rx = re.compile(pattern)
        return lambda url: bool(rx.search(url))
    return lambda url: pattern in url


def _matched_index(urls: pd.Index, predicate: Callable[[str], bool]) -> pd.Index:
    mask = urls.to_series().map(predicate).astype(bool).values
    return urls[mask]


# ---------------------------------------------------------------------------
# base class
# ---------------------------------------------------------------------------


class Intervention(ABC):
    """Abstract base for URL-set transformations."""

    name: str = "intervention"

    @abstractmethod
    def apply(self, site: SiteGraph) -> SiteGraph:
        """Return a new ``SiteGraph`` with the rule applied."""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r})"


# ---------------------------------------------------------------------------
# concrete interventions
# ---------------------------------------------------------------------------


@dataclass
class RobotsBlock(Intervention):
    """Drop URLs matching ``pattern`` (a robots.txt ``Disallow``).

    The URLs are removed from the universe and the graph, modelling the
    fact that Googlebot will not crawl them. Their crawl-share goes back
    into the pool and is reallocated by the next ``CrawlAllocator`` run.

    Parameters
    ----------
    pattern:
        Substring (or regex if ``regex=True``) to match against URLs.
    regex:
        Treat ``pattern`` as a regex.
    name:
        Optional human-readable name for diagnostics.
    """

    pattern: str
    regex: bool = False
    name: str = "robots-block"

    def apply(self, site: SiteGraph) -> SiteGraph:
        out = site.copy()
        predicate = _matcher(self.pattern, self.regex)
        to_drop = _matched_index(out.urls.index, predicate)
        if len(to_drop) == 0:
            return out
        out.urls = out.urls.drop(index=to_drop)
        out.graph.remove_nodes_from(list(to_drop))
        return out


@dataclass
class CanonicalRule(Intervention):
    """Rewrite the ``canonical_target`` for URLs matching ``pattern``.

    Modelling note: a canonical tag does not remove the URL from the
    crawl universe. Googlebot still fetches the URL to read the tag, so
    budget is still consumed; but over time the consolidation reduces
    the per-URL prior. We model this by collapsing the prior of matched
    URLs toward their canonical target via ``share_factor`` (set to 0.2
    by default to reflect a substantial but not total reduction).

    Parameters
    ----------
    pattern:
        URL substring (or regex) to match.
    target:
        Destination URL the matched URLs should canonicalize to. If
        ``None``, each matched URL is rewritten to its parent category
        (the value already in the ``canonical_target`` column when the
        site was generated).
    share_factor:
        Multiplier applied to the prior of matched URLs after the
        rewrite. Lower values mean faster consolidation in the model.
    """

    pattern: str
    target: Optional[str] = None
    share_factor: float = 0.2
    regex: bool = False
    name: str = "canonical-rule"

    def apply(self, site: SiteGraph) -> SiteGraph:
        if not (0.0 < self.share_factor <= 1.0):
            raise ValueError("share_factor must be in (0, 1].")
        out = site.copy()
        predicate = _matcher(self.pattern, self.regex)
        matched = _matched_index(out.urls.index, predicate)
        if len(matched) == 0:
            return out
        if self.target is not None:
            out.urls.loc[matched, "canonical_target"] = self.target
        # consolidate the priors: scale freshness and popularity down so
        # the CrawlAllocator naturally redirects share to the canonical
        out.urls.loc[matched, "freshness"] = (
            out.urls.loc[matched, "freshness"].astype(float) * self.share_factor
        )
        out.urls.loc[matched, "popularity"] = (
            out.urls.loc[matched, "popularity"].astype(float) * self.share_factor
        )
        return out


@dataclass
class FacetParamRule(Intervention):
    """Combined rule for a faceted-navigation parameter.

    ``action`` is one of:

    * ``"disallow"`` -- equivalent to a ``RobotsBlock`` matching the
      parameter. The URLs are dropped from the universe.
    * ``"canonical"`` -- canonicalize the URLs to their category parent.
      Equivalent to a ``CanonicalRule`` with the parent target inferred
      from the ``canonical_target`` column.
    * ``"ignore"`` -- pass-through. Used in baselines.

    ``param`` is a parameter name (e.g., ``"color"``) and is converted
    into the substring ``param=`` for matching.

    Parameters
    ----------
    param:
        Parameter name (e.g., ``"color"``).
    action:
        ``"disallow"``, ``"canonical"``, or ``"ignore"``.
    share_factor:
        Used when ``action="canonical"``; see ``CanonicalRule``.
    """

    param: str
    action: str = "disallow"
    share_factor: float = 0.2
    name: str = "facet-param-rule"

    def __post_init__(self) -> None:
        if self.action not in {"disallow", "canonical", "ignore"}:
            raise ValueError(
                f"FacetParamRule.action must be one of disallow/canonical/ignore, got {self.action!r}"
            )

    def apply(self, site: SiteGraph) -> SiteGraph:
        if self.action == "ignore":
            return site.copy()
        pattern = f"{self.param}="
        if self.action == "disallow":
            return RobotsBlock(pattern=pattern, name=f"disallow:{self.param}").apply(site)
        # canonical
        return CanonicalRule(
            pattern=pattern,
            target=None,
            share_factor=self.share_factor,
            name=f"canonical:{self.param}",
        ).apply(site)


@dataclass
class URLRewrite(Intervention):
    """Rewrite URLs matching ``pattern`` using ``replacement``.

    Operates as a Python ``re.sub`` against each URL. Inbound and
    outbound edges are rewired to point at the new URL. If two source
    URLs collide after rewriting, the rows are merged by keeping the
    first.

    Parameters
    ----------
    pattern:
        Regex to match.
    replacement:
        Regex replacement string.
    """

    pattern: str
    replacement: str
    name: str = "url-rewrite"

    def apply(self, site: SiteGraph) -> SiteGraph:
        out = site.copy()
        rx = re.compile(self.pattern)

        rename_map = {}
        for url in out.urls.index:
            new = rx.sub(self.replacement, url)
            if new != url:
                rename_map[url] = new
        if not rename_map:
            return out

        # rewire graph
        out.graph = nx.relabel_nodes(out.graph, rename_map, copy=True)
        # rewire frame
        out.urls = out.urls.rename(index=rename_map)
        # update canonical_target column too
        out.urls["canonical_target"] = out.urls["canonical_target"].replace(rename_map)
        # dedup by keeping the first occurrence
        out.urls = out.urls[~out.urls.index.duplicated(keep="first")]
        return out


# ---------------------------------------------------------------------------
# pipeline
# ---------------------------------------------------------------------------


@dataclass
class InterventionPipeline:
    """Apply a sequence of interventions in order."""

    interventions: List[Intervention] = field(default_factory=list)
    name: str = "pipeline"

    def __len__(self) -> int:
        return len(self.interventions)

    def add(self, intervention: Intervention) -> "InterventionPipeline":
        self.interventions.append(intervention)
        return self

    def apply(self, site: SiteGraph) -> SiteGraph:
        current = site
        for iv in self.interventions:
            current = iv.apply(current)
        return current


def apply_pipeline(
    site: SiteGraph,
    interventions: Sequence[Intervention],
) -> SiteGraph:
    """Convenience function: apply a list of interventions to a site."""
    return InterventionPipeline(list(interventions)).apply(site)
