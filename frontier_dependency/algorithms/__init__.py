"""Structural scoring and deterministic intervention selection."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from numbers import Integral
from random import Random

from .baselines import (
    Pair,
    PathCoverageSurrogate,
    global_betweenness_scores,
    netshield_nodes,
    sample_spid_pairs,
    selection_key,
)
from .frontier import (
    Graph,
    Node,
    _brandes_dependency,
    _dag,
    _dependency,
    _source_betweenness,
    checked_sources,
    frontier_dependency_scores,
    matched_frontier_scores,
    multi_source_frontier,
    node_key,
    source_betweenness_scores,
)

DEPENDENCY_METHODS = {"fd", "fd_static", "fd_residual_no_correction", "fd_static_no_correction"}
FRONTIER_METHODS = DEPENDENCY_METHODS | {"frontier_only", "mmfb"}
SOURCE_BETWEENNESS_METHODS = {"sc_full", "sc_bounded", "sc_residual"}
SPID_SURROGATES = {"spid_surrogate", "spid_plus_surrogate"}
RESIDUAL_METHODS = {"fd", "fd_residual_no_correction", "sc_residual", "mmfb", "spid_plus_surrogate"}
METHODS = (
    FRONTIER_METHODS | SOURCE_BETWEENNESS_METHODS | SPID_SURROGATES
    | {"random", "degree", "global_betweenness", "netshield"}
)

__all__ = [
    "METHODS", "SPID_SURROGATES", "SelectionResult", "select_nodes", "score_nodes",
    "frontier_dependency_scores", "source_betweenness_scores", "matched_frontier_scores",
    "global_betweenness_scores", "multi_source_frontier", "sample_spid_pairs",
]


@dataclass(frozen=True)
class SelectionResult:
    nodes: tuple[Node, ...]
    requested_budget: int
    frontier_sizes: tuple[int, ...]
    stop_reason: str


def _scores(
    graph: Graph, sources: frozenset[Node], method: str, *, h: int, alpha: float,
    redundancy: float, seed: int, global_pivots: int | None,
) -> dict[Node, float]:
    if method == "degree":
        degrees = graph.out_degree if graph.is_directed() else graph.degree
        return dict(degrees)
    if method == "global_betweenness":
        return global_betweenness_scores(graph, pivots=global_pivots, seed=seed)
    if method in SOURCE_BETWEENNESS_METHODS:
        return _source_betweenness(graph, sources, None if method == "sc_full" else h)
    if method in FRONTIER_METHODS:
        correction = 0.0 if method.endswith("_no_correction") else redundancy
        frontier = _dag(
            graph, sources, h, count_lateral=method in DEPENDENCY_METHODS and bool(correction),
        )
        if method == "mmfb":
            return _brandes_dependency(frontier, sources)
        if method == "frontier_only":
            # Static proximity ranking is a reconstruction choice for Table 11.
            return {node: -distance for node, distance in frontier.distance.items() if distance}
        return _dependency(frontier, alpha, correction)
    raise ValueError(f"{method!r} does not define a standalone structural score")


def score_nodes(
    graph: Graph, sources: Iterable[Node], method: str, *, h: int = 3, alpha: float = 0.7,
    redundancy: float = 0.5, seed: int = 0, global_pivots: int | None = None,
) -> dict[Node, float]:
    """Score an explicitly supplied graph snapshot, without making removals.

    On the initial graph, `sc_residual` and `sc_bounded` have identical scores.
    FD and MMFB return scores only for reached non-source nodes.
    """
    return _scores(
        graph, checked_sources(graph, sources), method, h=h, alpha=alpha,
        redundancy=redundancy, seed=seed, global_pivots=global_pivots,
    )


def select_nodes(
    graph: Graph, sources: Iterable[Node], budget: int, method: str, *,
    protected: Iterable[Node] = (), h: int = 3, alpha: float = 0.7,
    redundancy: float = 0.5, seed: int = 0, global_pivots: int | None = None,
    pairs: Sequence[Pair] | None = None,
) -> SelectionResult:
    """Select nodes under shared protection and the method's candidate rule.

    Protected vertices remain in the graph and in score calculations. The
    frontier sizes count eligible candidates, including a zero for exhaustion.
    A static frontier method reports one size for its initial snapshot.
    """
    if method not in METHODS:
        raise ValueError(f"unknown selection method {method!r}")
    if not isinstance(budget, Integral) or budget < 0:
        raise ValueError("budget must be a nonnegative integer")
    source_set = checked_sources(graph, sources)
    protected_set = source_set.union(protected)
    if not protected_set.issubset(graph):
        raise ValueError("all protected nodes must be present in the graph")
    if not budget:
        return SelectionResult((), budget, (), "budget_reached")

    eligible = set(graph).difference(protected_set)
    if method == "random":
        selected = Random(seed).sample(sorted(eligible, key=node_key), min(budget, len(eligible)))
        sizes = ()
    elif method == "netshield":
        selected = netshield_nodes(graph, eligible, budget)
        sizes = ()
    else:
        selected, sizes = _structural_selection(
            graph, source_set, eligible, budget, method, h=h, alpha=alpha,
            redundancy=redundancy, seed=seed, global_pivots=global_pivots, pairs=pairs,
        )
    if len(selected) == budget:
        stop_reason = "budget_reached"
    elif method in FRONTIER_METHODS:
        stop_reason = "frontier_exhausted"
    else:
        stop_reason = "eligible_exhausted"
    return SelectionResult(tuple(selected), budget, tuple(sizes), stop_reason)


def _structural_selection(
    graph: Graph, sources: frozenset[Node], eligible: set[Node], budget: int, method: str, *,
    h: int, alpha: float, redundancy: float, seed: int, global_pivots: int | None,
    pairs: Sequence[Pair] | None,
) -> tuple[list[Node], tuple[int, ...]]:
    residual = method in RESIDUAL_METHODS
    snapshot = graph.copy() if residual else graph
    coverage = None
    if method in SPID_SURROGATES:
        pair_list = sample_spid_pairs(graph, sources, seed=seed) if pairs is None else pairs
        coverage = PathCoverageSurrogate(snapshot, sources, pair_list)

    selected: list[Node] = []
    sizes: list[int] = []
    while len(selected) < budget:
        if coverage is not None:
            scores = coverage.scores
        else:
            scores = _scores(
                snapshot, sources, method, h=h, alpha=alpha, redundancy=redundancy,
                seed=seed, global_pivots=global_pivots,
            )
        if method in FRONTIER_METHODS:
            candidates = eligible.intersection(scores)
            sizes.append(len(candidates))
        else:
            candidates = eligible
        if not candidates:
            break
        if not residual:
            selected = sorted(
                candidates, key=lambda node: selection_key(snapshot, node, scores.get(node, 0)),
            )[:budget]
            break

        chosen = min(candidates, key=lambda node: selection_key(snapshot, node, scores.get(node, 0)))
        selected.append(chosen)
        eligible.remove(chosen)
        snapshot.remove_node(chosen)
        if coverage is not None and len(selected) < budget and eligible:
            coverage.update_after_removal(snapshot, chosen)
        if not eligible and method not in FRONTIER_METHODS:
            break
    return selected, tuple(sizes)
