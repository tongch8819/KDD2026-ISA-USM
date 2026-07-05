import numpy as np
from typing import Tuple, Dict, Iterable, Optional
from collections import defaultdict, deque
from application.influence_maximization import InfluenceMaximizationUSMModularCost
import os
GRAPH_PATH = os.path.join(os.path.dirname(
    __file__), "citation", "cit-HepPh.txt")


def load_cit_hepph_edges(path: str, comment_prefix: str = "#") -> np.ndarray:
    """
    Returns edges as int64 array shape (m,2). Edge u->v means 'u cites v'.
    """
    out = []
    with open(path, "r") as f:
        for line in f:
            if not line or line.startswith(comment_prefix):
                continue
            u, v = line.strip().split()
            out.append((int(u), int(v)))
    return np.array(out, dtype=np.int64)


def compact_ids(edges_uv: np.ndarray) -> Tuple[np.ndarray, Dict[int, int], np.ndarray]:
    """
    Map original ids -> 0..n-1 for dense adjacency.
    """
    ids = np.union1d(edges_uv[:, 0], edges_uv[:, 1])
    orig2local = {int(u): i for i, u in enumerate(ids)}
    local2orig = ids.copy()
    e = np.empty_like(edges_uv, dtype=np.int64)
    e[:, 0] = [orig2local[int(u)] for u in edges_uv[:, 0]]
    e[:, 1] = [orig2local[int(v)] for v in edges_uv[:, 1]]
    return e, orig2local, local2orig


def edges_to_adj_directed(n: int, edges_uv: np.ndarray) -> np.ndarray:
    A = np.zeros((n, n), dtype=bool)
    if edges_uv.size:
        A[edges_uv[:, 0], edges_uv[:, 1]] = True
    np.fill_diagonal(A, False)
    return A


def largest_weakly_connected_component(A: np.ndarray) -> np.ndarray:
    """
    Return indices of nodes in the largest weakly-connected component.
    """
    n = A.shape[0]
    UG = A | A.T
    seen = np.zeros(n, dtype=bool)
    best = np.array([], dtype=int)
    for s in range(n):
        if seen[s]:
            continue
        comp = []
        q = deque([s])
        seen[s] = True
        while q:
            u = q.popleft()
            comp.append(u)
            nbrs = np.flatnonzero(UG[u])
            mask = ~seen[nbrs]
            add = nbrs[mask]
            seen[add] = True
            q.extend(add.tolist())
        if len(comp) > len(best):
            best = np.array(comp, dtype=int)
    return np.sort(best)


def sample_nodes(
    A: np.ndarray,
    sample_n: int = 5000,
    strategy: str = "topk_in",
    rng_seed: int = 7
) -> np.ndarray:
    n = A.shape[0]
    rng = np.random.default_rng(rng_seed)
    if strategy == "topk_in":
        indeg = A.sum(axis=0).astype(int)
        order = np.argsort(-indeg)
        S = order[:min(sample_n, n)]
    elif strategy == "topk_out":
        outdeg = A.sum(axis=1).astype(int)
        order = np.argsort(-outdeg)
        S = order[:min(sample_n, n)]
    elif strategy == "giant_component":
        gc = largest_weakly_connected_component(A)
        if gc.size <= sample_n:
            S = gc
        else:
            S = np.sort(rng.choice(gc, size=sample_n, replace=False))
    else:
        S = np.sort(rng.choice(n, size=min(sample_n, n), replace=False))
    return S


def induced_adjacency(A: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    return A[np.ix_(nodes, nodes)]


def build_citation_model_from_snap(
    edge_file: str,
    sample_n: int = 5000,
    sampling: str = "topk_in",
    coverage_mode: str = "cited_by",
    llambda: float = 0.1,
    include_self: bool = False,
    rng_seed: int = 7,
    return_mapping: bool = True,
    return_adjacency: bool = False,
    model_type: str = "usm_uc",
):
    edges = load_cit_hepph_edges(edge_file)
    edges_local, orig2local, local2orig_all = compact_ids(edges)
    n = local2orig_all.size
    A = edges_to_adj_directed(n, edges_local)
    nodes = sample_nodes(A, sample_n=sample_n,
                         strategy=sampling, rng_seed=rng_seed)
    A_sub = induced_adjacency(A, nodes)
    local2orig = local2orig_all[nodes]
    if coverage_mode == "cited_by":
        A_cov = A_sub.T
    elif coverage_mode == "references":
        A_cov = A_sub
    else:
        raise ValueError("coverage_mode must be 'cited_by' or 'references'")
    if model_type == "usm_mc":
        model = InfluenceMaximizationUSMModularCost(
            num_nodes=A_cov.shape[0],
            adjacency=A_cov,
            directed=True,
            include_self=include_self,
            llambda=llambda,
            debug=False,
            generator="sbm"
        )
    else:
        raise ValueError("model_type must be 'usm_mc'.")
    outs = [model]
    if return_mapping:
        outs.append(local2orig)
    if return_adjacency:
        outs.append(A_cov)
    return tuple(outs) if len(outs) > 1 else model


def build_default_citation_model_modular_cost():
    return build_citation_model_from_snap(
        edge_file=GRAPH_PATH,
        sample_n=5000,
        sampling="topk_in",
        coverage_mode="cited_by",
        llambda=0.1,
        include_self=False,
        rng_seed=7,
        return_mapping=False,
        return_adjacency=False,
        model_type="usm_mc",
    )
    
def build_default_citation_model_modular_cost_small():
    return build_citation_model_from_snap(
        edge_file=GRAPH_PATH,
        sample_n=20,
        sampling="topk_in",
        coverage_mode="cited_by",
        llambda=0.1,
        include_self=False,
        rng_seed=7,
        return_mapping=False,
        return_adjacency=False,
        model_type="usm_mc",
    )


if __name__ == "__main__":
    edge_path = GRAPH_PATH
    model, local2orig, Acov = build_citation_model_from_snap(
        edge_file=edge_path,
        sample_n=5000,
        sampling="topk_in",
        coverage_mode="cited_by",
        llambda=0.1,
        include_self=False,
        rng_seed=7,
        return_mapping=True,
        return_adjacency=True,
        model_type="usm_mc"
    )
    print("Subgraph nodes:", len(local2orig))
    print("Objective([0,1,2,3,4]) =", model.objective([0, 1, 2, 3, 4]))
    print("Ground set size:", len(model.ground_set))
    num_edges = Acov.sum()
    print("Number of edges:", num_edges)
