"""Global brokerage, spectral shielding and an explicitly provisional SPID surrogate."""

from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Sequence
from math import isclose
from numbers import Integral
from random import Random

import networkx as nx
import numpy as np
from scipy.sparse.linalg import eigsh

from .frontier import Graph, Node, checked_sources, node_key

Pair = tuple[Node, Node]


def selection_key(graph: Graph, node: Node, score: float) -> tuple:
    degree = graph.out_degree[node] if graph.is_directed() else graph.degree[node]
    return (-score, -degree, node_key(node))


def global_betweenness_scores(
    graph: Graph, *, pivots: int | None = None, seed: int = 0,
) -> dict[Node, float]:
    """All-target Brandes accumulation, with optional uniform source pivots.

    A fixed pivot count and seed schedule are reconstruction choices. Scaling
    by n / k gives the source-sampling estimator of the unnormalized score.
    """
    nodes = sorted(graph, key=node_key)
    if pivots is not None and (not isinstance(pivots, Integral) or pivots <= 0):
        raise ValueError("global_betweenness pivots must be positive or None")
    if pivots is None or pivots >= len(nodes):
        return nx.betweenness_centrality_subset(graph, nodes, nodes, normalized=False)
    sources = sorted(Random(seed).sample(nodes, pivots), key=node_key)
    scores = nx.betweenness_centrality_subset(graph, sources, nodes, normalized=False)
    return {node: score * len(nodes) / pivots for node, score in scores.items()}


def _component_perron(adjacency, component_rows: np.ndarray) -> tuple[float, np.ndarray]:
    size = len(component_rows)
    if size == 1:
        return 0.0, np.ones(1)
    if size == 2:
        return 1.0, np.ones(2) / np.sqrt(2)
    block = adjacency[component_rows][:, component_rows]
    values, vectors = eigsh(block, k=1, which="LA", v0=np.ones(size), tol=1e-12)
    # Each nontrivial connected component has a unique positive Perron direction.
    return float(values[0]), np.abs(vectors[:, 0])


def netshield_nodes(graph: Graph, eligible: set[Node], budget: int) -> tuple[Node, ...]:
    """Greedily maximize the NetShield shield-value objective on the input graph.

    With multiple maximal spectral components, project the all-ones vector on
    the top eigenspace and normalize. Eligibility constrains selection only.
    See Chen et al. (2016), doi:10.1109/TKDE.2015.2465378.
    """
    if graph.is_directed():
        raise ValueError("NetShield is defined here only for undirected graphs")
    if not eligible or not budget:
        return ()

    nodes = sorted(graph, key=node_key)
    index = {node: row for row, node in enumerate(nodes)}
    adjacency = nx.to_scipy_sparse_array(graph, nodelist=nodes, weight=None, dtype=float)
    components = []
    for component in nx.connected_components(graph):
        rows = np.array(sorted(index[node] for node in component))
        eigenvalue, eigenvector = _component_perron(adjacency, rows)
        components.append((eigenvalue, eigenvector, rows))
    eigenvalue = max(value for value, _, _ in components)
    eigenvector = np.zeros(len(nodes))
    for value, vector, rows in components:
        if isclose(value, eigenvalue, rel_tol=1e-12, abs_tol=1e-12):
            eigenvector[rows] = vector * vector.sum()
    eigenvector /= np.linalg.norm(eigenvector)

    marginal = 2 * eigenvalue * eigenvector**2
    remaining = np.zeros(len(nodes), dtype=bool)
    remaining[[index[node] for node in eligible]] = True
    result = []
    for _ in range(min(budget, len(eligible))):
        maximum = marginal[remaining].max()
        # Eigensolver round-off can split mathematically equal marginal gains.
        tied = np.flatnonzero(remaining & np.isclose(marginal, maximum, rtol=1e-12, atol=1e-14))
        chosen = min(
            tied, key=lambda row: selection_key(graph, nodes[row], 0.0),
        )
        result.append(nodes[chosen])
        remaining[chosen] = False
        for neighbor in graph[nodes[chosen]]:
            neighbor_row = index[neighbor]
            marginal[neighbor_row] -= 2 * eigenvector[chosen] * eigenvector[neighbor_row]
    return tuple(result)


def sample_spid_pairs(
    graph: Graph, sources: Iterable[Node], *, seed: int, count: int = 5000,
) -> tuple[Pair, ...]:
    """Draw fixed, uniform source/non-source-target pairs with replacement."""
    if not isinstance(count, Integral) or count < 0:
        raise ValueError("SPID pair count must be a nonnegative integer")
    source_set = checked_sources(graph, sources)
    starts = sorted(source_set, key=node_key)
    targets = sorted(set(graph) - source_set, key=node_key)
    if not starts or not targets:
        return ()
    rng = Random(seed)
    return tuple((rng.choice(starts), rng.choice(targets)) for _ in range(count))


def _canonical_paths(
    graph: Graph, order: dict[Node, list[Node]], source: Node, targets: set[Node],
) -> dict[Node, tuple[Node, ...]]:
    remaining = targets.intersection(graph)
    parent = {source: None}
    queue = deque([source])
    paths = {}
    while queue and remaining:
        node = queue.popleft()
        if node in remaining:
            path = [node]
            previous = parent[node]
            while previous is not None:
                path.append(previous)
                previous = parent[previous]
            paths[node] = tuple(reversed(path))
            remaining.remove(node)
        for neighbor in order[node]:
            if neighbor in graph and neighbor not in parent:
                parent[neighbor] = node
                queue.append(neighbor)
    return paths


class PathCoverageSurrogate:
    """Neutral unit-weight representative shortest-path coverage.

    Sorted BFS picks the lexicographically first shortest path. Only interior
    vertices receive coverage. Unreachable pairs contribute zero, and repeated
    draws retain their multiplicity. The cited SPID chapter is subscription-only
    and the neutral weighting, pair support and path rules remain unverified.
    """

    def __init__(self, graph: Graph, sources: frozenset[Node], pairs: Sequence[Pair]):
        self.multiplicity = Counter(pairs)
        self.order = {node: sorted(graph[node], key=node_key) for node in graph}
        self.paths: dict[Pair, tuple[Node, ...]] = {}
        self.by_node: dict[Node, set[Pair]] = defaultdict(set)
        self.scores: Counter[Node] = Counter()
        grouped: dict[Node, set[Node]] = defaultdict(set)
        for source, target in self.multiplicity:
            if source not in sources or target in sources or target not in graph:
                raise ValueError("each surrogate pair must be (detected source, non-source node)")
            grouped[source].add(target)
        for source, targets in grouped.items():
            self._add_paths(graph, source, targets)

    def _add_paths(self, graph: Graph, source: Node, targets: set[Node]) -> None:
        for target, path in _canonical_paths(graph, self.order, source, targets).items():
            pair = (source, target)
            self.paths[pair] = path
            for node in path[1:]:
                self.by_node[node].add(pair)
            for node in path[1:-1]:
                self.scores[node] += self.multiplicity[pair]

    def update_after_removal(self, graph: Graph, removed: Node) -> None:
        """Reroute the fixed pairs whose representative path used a deleted node."""
        grouped: dict[Node, set[Node]] = defaultdict(set)
        for pair in self.by_node.pop(removed, ()):
            path = self.paths.pop(pair)
            for node in path[1:-1]:
                self.scores[node] -= self.multiplicity[pair]
            for node in path[1:]:
                if node != removed:
                    self.by_node[node].remove(pair)
            source, target = pair
            if target in graph:
                grouped[source].add(target)
        for source, targets in grouped.items():
            self._add_paths(graph, source, targets)
