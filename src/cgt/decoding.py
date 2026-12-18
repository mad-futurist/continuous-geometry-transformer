"""General-graph, optional-cardinality matching and comparable greedy decoding."""
from __future__ import annotations

import networkx as nx
import numpy as np


def gain(scores: np.ndarray, none: np.ndarray) -> np.ndarray:
    """Joint logit gain over choosing NONE independently for both endpoints."""
    return 2*scores-none[:,None]-none[None,:]


def decode(weights: np.ndarray, same: np.ndarray, tau: float = 0.,
           algorithm: str = "matching") -> set[tuple[int,int]]:
    """Only positive-gain edges; maximum cardinality is never forced."""
    i,j = np.where(np.triu(~same,1))
    keep = weights[i,j] > tau
    edges = [(int(a),int(b),float(weights[a,b]-tau)) for a,b in zip(i[keep],j[keep])]
    if algorithm == "greedy":
        used, chosen = set(), set()
        for a,b,w in sorted(edges,key=lambda e:(-e[2],e[0],e[1])):
            if a not in used and b not in used:
                chosen.add((a,b))
                used.update((a,b))
        return chosen
    if algorithm != "matching":
        raise ValueError(algorithm)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(same)))
    graph.add_weighted_edges_from(edges)
    return {tuple(sorted(e)) for e in nx.max_weight_matching(graph,maxcardinality=False)}


def true_edges(target: np.ndarray) -> set[tuple[int,int]]:
    return {(i,int(j)) for i,j in enumerate(target) if j > i}

