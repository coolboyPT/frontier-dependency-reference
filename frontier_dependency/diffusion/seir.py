"""Synchronous discrete-time SEIR with node-keyed common random numbers."""

from dataclasses import dataclass
from numbers import Integral
from typing import Iterable

import networkx as nx
import numpy as np
from scipy.sparse import csr_array

from ..utilities.seeds import derive_seed

S, E, I, R, REMOVED = range(5)


@dataclass(frozen=True)
class SEIRParameters:
    beta: float = 0.015
    delta: float = 0.25
    gamma: float = 0.10
    max_steps: int = 200

    def __post_init__(self):
        if not all(0 <= rate <= 1 for rate in (self.beta, self.delta, self.gamma)):
            raise ValueError("SEIR probabilities must lie in [0, 1]")
        if not isinstance(self.max_steps, Integral) or self.max_steps < 0:
            raise ValueError("max_steps must be a nonnegative integer")


@dataclass(frozen=True)
class DiffusionGraph:
    nodes: tuple[int, ...]
    positions: dict[int, int]
    node_keys: np.ndarray
    incoming: csr_array
    largest_indegree: int

    @classmethod
    def from_graph(cls, graph: nx.Graph):
        """Prepare a simple graph whose stable node identifiers are integers."""
        if graph.is_multigraph() or nx.number_of_selfloops(graph):
            raise ValueError("SEIR requires a simple graph without self-loops")
        if any(not isinstance(node, Integral) for node in graph):
            raise ValueError("SEIR requires integer node identifiers")
        nodes = tuple(sorted(graph))
        positions = {node: i for i, node in enumerate(nodes)}
        keys = np.array([derive_seed(0, "node-key", int(node)) for node in nodes], dtype=np.uint64)
        if nodes:
            incoming = nx.to_scipy_sparse_array(graph, nodelist=nodes, weight=None, dtype=np.int32)
            incoming = incoming.T.tocsr()
        else:
            incoming = csr_array((0, 0), dtype=np.int32)
        indegrees = np.diff(incoming.indptr)
        return cls(nodes, positions, keys, incoming, int(indegrees.max(initial=0)))


@dataclass(frozen=True)
class TrialOutcome:
    ever_affected: int
    peak_infectious: int
    time_to_peak: int
    termination_status: str
    simulation_steps: int
    initial_infectious: int
    intervention_step: int | None


def node_uniforms(keys: np.ndarray, trial_seed: int, family: str, step: int) -> np.ndarray:
    """SplitMix64 finalizer on a keyed uint64 counter, returning 53-bit uniforms."""
    key = np.uint64(derive_seed(trial_seed, family, step))
    bits = (keys ^ key) + np.uint64(0x9E3779B97F4A7C15)
    bits = (bits ^ (bits >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    bits = (bits ^ (bits >> 27)) * np.uint64(0x94D049BB133111EB)
    bits ^= bits >> 31
    return (bits >> 11).astype(np.float64) * (2.0 ** -53)


def _node_positions(graph: DiffusionGraph, nodes: Iterable[int]) -> np.ndarray:
    return np.array([graph.positions[node] for node in set(nodes)], dtype=np.intp)


def simulate(
    graph: DiffusionGraph,
    sources: Iterable[int],
    removed: Iterable[int] = (),
    *,
    seed: int,
    parameters: SEIRParameters,
    delay: int = 0,
) -> TrialOutcome:
    """Apply removal at time d after d complete updates, before the next update."""
    if not isinstance(delay, Integral) or delay < 0:
        raise ValueError("intervention delay must be a nonnegative integer")
    state = np.full(len(graph.nodes), S, dtype=np.int8)
    state[_node_positions(graph, sources)] = I
    blocked = _node_positions(graph, removed)
    intervention_step = None
    if delay == 0 and blocked.size:
        state[blocked] = REMOVED
        intervention_step = 0

    affected = np.count_nonzero(state == I)
    initial_infectious = int(affected)
    peak = int(affected)
    time_to_peak = 0
    steps = 0
    exposure_probability = 1.0 - (1.0 - parameters.beta) ** np.arange(graph.largest_indegree + 1)

    while steps < parameters.max_steps:
        if steps == delay and delay > 0 and blocked.size:
            state[blocked] = REMOVED
            intervention_step = steps
        infectious = state == I
        exposed = np.flatnonzero(state == E)
        if not infectious.any() and not exposed.size:
            break

        infected_nodes = np.flatnonzero(infectious)
        neighbors = graph.incoming @ infectious.astype(np.int32)
        susceptible = np.flatnonzero((state == S) & (neighbors > 0))
        new_exposed = susceptible[
            node_uniforms(graph.node_keys[susceptible], seed, "S->E", steps)
            < exposure_probability[neighbors[susceptible]]
        ]
        new_infectious = exposed[
            node_uniforms(graph.node_keys[exposed], seed, "E->I", steps) < parameters.delta
        ]
        recovered = infected_nodes[
            node_uniforms(graph.node_keys[infected_nodes], seed, "I->R", steps) < parameters.gamma
        ]
        # All three index arrays originated from the state at the start of this step.
        state[new_exposed] = E
        state[new_infectious] = I
        state[recovered] = R

        affected += new_exposed.size
        steps += 1
        count_infectious = infected_nodes.size + new_infectious.size - recovered.size
        if count_infectious > peak:
            peak = int(count_infectious)
            time_to_peak = steps

    if steps == delay and delay > 0 and blocked.size and intervention_step is None:
        state[blocked] = REMOVED
        intervention_step = steps
    status = "horizon" if np.any((state == I) | (state == E)) else "extinct"
    return TrialOutcome(int(affected), peak, time_to_peak, status, steps, initial_infectious, intervention_step)


def total_reduction(uncontrolled: int, controlled: int) -> float | None:
    return 100.0 * (uncontrolled - controlled) / uncontrolled if uncontrolled else None
