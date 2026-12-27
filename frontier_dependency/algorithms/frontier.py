"""Nearest-source frontiers and per-source shortest-path dependency."""

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from math import fsum, isfinite
from numbers import Integral

import networkx as nx

Node = int | str
Graph = nx.Graph | nx.DiGraph


def node_key(node: Node) -> tuple[int, int | str]:
    """Order integer IDs numerically, then string IDs lexicographically."""
    if isinstance(node, Integral):
        return (0, int(node))
    if isinstance(node, str):
        return (1, node)
    raise TypeError(f"unsupported node identifier {node!r}")


def checked_sources(graph: Graph, sources: Iterable[Node]) -> frozenset[Node]:
    if graph.is_multigraph() or nx.number_of_selfloops(graph):
        raise ValueError("selectors require simple graphs without self-loops")
    source_set = frozenset(sources)
    if not source_set.issubset(graph):
        raise ValueError("all detected sources must be present in the graph")
    return source_set


@dataclass
class Frontier:
    distance: dict[Node, int]
    predecessors: dict[Node, list[Node]]
    same_layer_count: dict[Node, int]


def _dag(
    graph: Graph, sources: Iterable[Node], h: int | None, *, count_lateral: bool
) -> Frontier:
    if h is not None and (not isinstance(h, Integral) or h < 0):
        raise ValueError("h must be a nonnegative integer or None")
    distance = dict.fromkeys(sorted(sources, key=node_key), 0)
    predecessors = {source: [] for source in distance}
    lateral = dict.fromkeys(distance, 0)
    queue = deque(distance)
    while queue:
        node = queue.popleft()
        layer = distance[node]
        at_boundary = layer == h
        if at_boundary and not count_lateral:
            continue
        # On a DiGraph graph[node] exposes outgoing arcs. Counting at the head
        # gives the incoming same-layer proxy and incoming predecessors.
        for neighbor in graph[node]:
            neighbor_layer = distance.get(neighbor)
            if neighbor_layer is None and not at_boundary:
                neighbor_layer = layer + 1
                distance[neighbor] = neighbor_layer
                predecessors[neighbor] = []
                lateral[neighbor] = 0
                queue.append(neighbor)
            if neighbor_layer == layer + 1:
                predecessors[neighbor].append(node)
            elif count_lateral and neighbor_layer == layer:
                lateral[neighbor] += 1
    return Frontier(distance, predecessors, lateral)


def multi_source_frontier(graph: Graph, sources: Iterable[Node], h: int = 3) -> Frontier:
    """Return nearest-source layers, predecessors and same-layer counts."""
    return _dag(graph, checked_sources(graph, sources), h, count_lateral=True)


def _dependency(frontier: Frontier, alpha: float, redundancy: float) -> dict[Node, float]:
    if not (0 < alpha <= 1 and 0 <= redundancy and isfinite(redundancy)):
        raise ValueError("FD requires 0 < alpha <= 1 and finite lambda >= 0")
    scores = {}
    contributions: dict[Node, list[float]] = {}
    for node in reversed(frontier.distance):
        if frontier.distance[node] == 0:
            break
        score = 1 + alpha * fsum(contributions.pop(node, ()))
        scores[node] = score
        if frontier.distance[node] > 1:
            parents = frontier.predecessors[node]
            discount = 1 + redundancy * frontier.same_layer_count[node]
            share = score / max(len(parents), 1) / discount
            for parent in parents:
                contributions.setdefault(parent, []).append(share)
    return scores


def frontier_dependency_scores(
    graph: Graph, sources: Iterable[Node], *, h: int = 3, alpha: float = 0.7,
    redundancy: float = 0.5,
) -> dict[Node, float]:
    """Compute manuscript Eqs. (10)–(15) on one residual snapshot."""
    frontier = _dag(graph, checked_sources(graph, sources), h, count_lateral=bool(redundancy))
    return _dependency(frontier, alpha, redundancy)


def _brandes_dependency(frontier: Frontier, excluded_targets: frozenset[Node]) -> dict[Node, float]:
    path_count: dict[Node, int] = {}
    for node, parents in frontier.predecessors.items():
        path_count[node] = sum(path_count[parent] for parent in parents) if parents else 1

    scores = {}
    contributions: dict[Node, list[float]] = {}
    for node in reversed(frontier.distance):
        if frontier.distance[node] == 0:
            break
        score = fsum(contributions.pop(node, ()))
        scores[node] = score
        # Each allowed target adds one unit of demand. Its endpoint never
        # receives that unit in the reported score.
        demand = score + (node not in excluded_targets)
        if frontier.distance[node] > 1 and demand:
            for parent in frontier.predecessors[node]:
                share = demand * (path_count[parent] / path_count[node])
                contributions.setdefault(parent, []).append(share)
    return scores


def source_betweenness_scores(
    graph: Graph, sources: Iterable[Node], *, h: int | None = None,
) -> dict[Node, float]:
    """Compute Eq. (1) by separate source BFS, with optional per-source h cap.

    All detected sources are excluded as targets and candidates. They can
    still be interior vertices of another source's paths.
    """
    source_set = checked_sources(graph, sources)
    return _source_betweenness(graph, source_set, h)


def _source_betweenness(
    graph: Graph, sources: frozenset[Node], h: int | None,
) -> dict[Node, float]:
    score_parts: dict[Node, list[float]] = {}
    for source in sorted(sources, key=node_key):
        frontier = _dag(graph, (source,), h, count_lateral=False)
        for node, score in _brandes_dependency(frontier, sources).items():
            if node not in sources and score:
                score_parts.setdefault(node, []).append(score)
    return {node: fsum(score_parts.get(node, ())) for node in graph if node not in sources}


def matched_frontier_scores(
    graph: Graph, sources: Iterable[Node], *, h: int = 3,
) -> dict[Node, float]:
    """Count multiplicity-weighted interior paths on the common frontier DAG.

    There is one unit of demand per reached non-source target, distributed
    over all equally short paths from its nearest source(s). Initializing one
    path at each source is equivalent to adding a virtual super-source at
    distance minus one and ignoring the extra hop in the horizon.
    """
    source_set = checked_sources(graph, sources)
    frontier = _dag(graph, source_set, h, count_lateral=False)
    return _brandes_dependency(frontier, source_set)
