# Source-conditioned frontier dependency

This repository contains a reference implementation of *A source-conditioned frontier-dependency method for early rumor containment in social networks* and the experimental result records used for the paired bootstrap.

## Setup

Use Python 3.11 or later. From the repository directory, install the dependencies.

```sh
python -m pip install -r requirements.txt
```

## Structural selection

`frontier_dependency.algorithms` implements the bounded nearest-source BFS, predecessor sharing, same-layer correction, backward dependency, and residual removal in Eqs. (10)–(16) and Algorithm 1. The defaults are `h=3`, `alpha=0.7`, and `redundancy=0.5` (λ). `score_nodes` scores one snapshot. `select_nodes` returns the selected nodes in order, the requested budget, the eligible frontier sizes, and the stop reason.

This example uses the graph with a surviving bypass. With λ = 0.5, the scores of `a` and `b` are 1.70 and 1.93, respectively. With λ = 0, both scores are 2.05.

```python
import networkx as nx

from frontier_dependency.algorithms import score_nodes, select_nodes

graph = nx.Graph([
    ("s", "a"), ("s", "b"), ("a", "c"), ("a", "d"),
    ("b", "d"), ("b", "e"), ("c", "d"),
])
scores = score_nodes(graph, {"s"}, "fd")
print(round(scores["a"], 2), round(scores["b"], 2))
print(select_nodes(graph, {"s"}, 1, "fd").nodes)
```

| Method identifier | Selection rule |
| --- | --- |
| `fd` | Residual frontier dependency with the same-layer correction |
| `fd_static` | One frontier dependency ranking with the correction |
| `fd_residual_no_correction` | Residual frontier dependency with λ = 0 |
| `fd_static_no_correction` | One frontier dependency ranking with λ = 0 |
| `frontier_only` | Static ranking by nearest-source hop distance |
| `sc_full`, `sc_bounded`, `sc_residual` | Per-source Brandes dependency under Eq. (1), with full, bounded, or residual bounded scoring |
| `mmfb` | Residual Brandes dependency on the bounded nearest-source frontier |
| `random`, `degree`, `global_betweenness`, `netshield` | Global reference baselines |
| `spid_surrogate`, `spid_plus_surrogate` | Fixed-pair shortest-path coverage with unit weights, optionally rerouted after removals |

The reference implementation breaks structural score ties by higher degree and then ascending node identifier. It uses out-degree on directed graphs. Directed BFS follows outgoing arcs, and the predecessor and same-layer counts use incoming arcs. A directed experiment can use the edge list as supplied or pass its reversal as a separate graph. Edges on input graphs are treated as unweighted.

The matched Brandes comparator constructs the same nearest-source frontier as FD on a given residual graph. It distributes target demand according to shortest-path multiplicities. Each method continues from the residual graph produced by its own selections. The per-source comparators count shortest paths separately from each detected source. The `protected` parameter adds nodes to the exclusion set for selection, which supports the protected-source comparison with a contaminated detected-source set.

Global betweenness uses exact scoring by default and accepts a deterministic pivot count through `global_pivots`. The SPID surrogate uses canonical shortest paths, a fixed pair sample of 5,000 by default, and unit path-coverage weights. These conventions specify the behavior of the reference implementation.

## SEIR model

`frontier_dependency.diffusion` contains the synchronous SEIR model in Eqs. (4)–(7), with defaults β = 0.015, δ = 0.25, and γ = 0.10. `DiffusionGraph.from_graph` prepares a graph with stable integer node IDs. `simulate` accepts a seed, a horizon through `SEIRParameters`, and an intervention delay. Reusing a seed for paired trajectories preserves node-, time-, and transition-indexed variates. Select intervention nodes before calling the model.

The manuscript uses horizons of 800 steps for BA, ER, and SBM, 1,600 for WS, 400 for Facebook, and 200 for Email-Eu-core, Wiki-Vote, and PHEME. The bootstrap command reads the archived result records independently of the simulator.

## Bootstrap from experimental records

Run the following from the repository directory. The first command reports the primary FD–RBSCB comparisons. The second reports all supported contrasts.

```sh
python bootstrap_archive.py data/archived_results_log.zip
python bootstrap_archive.py data/archived_results_log.zip --analysis all
```

The input can also be a directory containing the CSVs extracted from the archive. Run `python bootstrap_archive.py --help` for the available analyses and options. The output is CSV on standard output, with mean differences and percentile interval endpoints in percentage points. The defaults are 100,000 resamples and 95% intervals.

Each bootstrap sample draws paired differences with replacement within a network and contrast. For synthetic networks in the archive, the unit is the graph-level summary and resampling has one level. For observed networks, the unit is the source set and the interval is conditional on the observed graph. The command uses records with `graph` or `source_set` units for the primary comparison. The archive README lists the source worksheet and row range of each input table.
