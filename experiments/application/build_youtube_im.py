import os
import numpy as np
from typing import List, Tuple, Optional, Iterable, Dict

from application.influence_maximization import InfluenceMaximizationUSMModularCost


COMMUNITY_FILE_PATH = os.path.join(os.path.dirname(
    __file__), "youtube", "com-youtube.top5000.cmty.txt")
EDGE_FILE_PATH = os.path.join(os.path.dirname(
    __file__), "youtube", "com-youtube.ungraph.txt")


def load_youtube_communities(path: str) -> List[np.ndarray]:
    """
    SNAP: com-youtube.top5000.cmty.txt
    Each line: whitespace-separated node IDs = one community.
    Returns a list of 1D int arrays (sorted unique).
    """
    comms: List[np.ndarray] = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ids = np.fromstring(line, dtype=np.int64, sep=" ")
            if ids.size > 0:
                ids = np.unique(ids)
                comms.append(ids)
    return comms


def load_youtube_edges_stream(path: str, comment_prefix: str = "#"):
    """
    Generator over all edges (u, v) with original YouTube IDs (ints).
    SNAP: com-youtube.ungraph.txt (undirected).
    """
    with open(path, "r") as f:
        for line in f:
            if not line or line.startswith(comment_prefix):
                continue
            u_str, v_str = line.strip().split()
            yield int(u_str), int(v_str)


def pick_topK_communities(communities: List[np.ndarray], K: int = 50) -> List[np.ndarray]:
    communities = sorted(communities, key=lambda a: a.size, reverse=True)
    return communities[:K]


def sample_users_from_topK(
    topK_comms: List[np.ndarray],
    n_total: int = 1500,
    rng_seed: int = 42
) -> np.ndarray:
    """
    Proportional sampling from the top-K communities, with rounding fixup
    to hit exactly n_total. If communities are too small, we top up from
    the union pool without replacement.
    """
    rng = np.random.default_rng(rng_seed)
    sizes = np.array([c.size for c in topK_comms], dtype=float)
    sizes = np.maximum(sizes, 1.0)

    alloc = np.floor(n_total * (sizes / sizes.sum())).astype(int)
    short = n_total - int(alloc.sum())
    if short > 0:
        
        extra_idx = np.argsort(-sizes)[:short]
        for i in extra_idx:
            alloc[i] += 1

    sampled_chunks = []
    for c, k in zip(topK_comms, alloc):
        k = min(k, c.size)
        if k > 0:
            sampled_chunks.append(rng.choice(c, size=k, replace=False))

    if len(sampled_chunks) == 0:
        return np.array([], dtype=np.int64)

    S = np.unique(np.concatenate(sampled_chunks))

    
    if S.size < n_total:
        pool = np.setdiff1d(np.unique(np.concatenate(
            topK_comms)), S, assume_unique=False)
        need = min(n_total - S.size, pool.size)
        if need > 0:
            S = np.concatenate([S, rng.choice(pool, size=need, replace=False)])
    return np.sort(S.astype(np.int64))


def build_induced_adjacency_from_edges(
    edge_file: str,
    selected_nodes_orig: np.ndarray,
    directed: bool = False
) -> Tuple[np.ndarray, Dict[int, int], np.ndarray]:
    """
    Stream the edge file and build the adjacency only for the selected nodes.
    Returns:
        A : (n x n) bool adjacency on the selected nodes
        orig2local : mapping from original ID -> local index [0..n-1]
        local2orig : array where local2orig[i] is the original ID of node i
    """
    local2orig = np.array(selected_nodes_orig, dtype=np.int64)
    orig2local = {int(u): i for i, u in enumerate(local2orig)}
    n = local2orig.size
    A = np.zeros((n, n), dtype=bool)

    selected_set = set(int(u) for u in local2orig)
    for u, v in load_youtube_edges_stream(edge_file):
        if (u in selected_set) and (v in selected_set):
            i = orig2local[u]
            j = orig2local[v]
            if i != j:
                A[i, j] = True
                if not directed:
                    A[j, i] = True
    np.fill_diagonal(A, False)
    return A, orig2local, local2orig


def build_influence_model_from_snap(
    cmty_file: str,
    edge_file: str,
    sample_n: int = 1500,
    topK: int = 50,
    rng_seed: int = 42,
    directed: bool = False,
    include_self: bool = False,
    llambda: float = 0.1,
    return_mapping: bool = False,
    return_adjacency: bool = False,
    model_type: str = "usm-uc",
):
    """
    End-to-end pipeline for the SNAP YouTube graph (coverage model).
    - cmty_file : com-youtube.top5000.cmty.txt
    - edge_file : com-youtube.ungraph.txt
    Returns:
        model,
        (optional) local2orig : np.ndarray mapping local idx -> original YouTube ID
        (optional) A : adjacency (bool) on sampled set
    """
    
    communities = load_youtube_communities(cmty_file)
    topK_comms = pick_topK_communities(communities, K=topK)
    sampled_users_orig = sample_users_from_topK(
        topK_comms, n_total=sample_n, rng_seed=rng_seed)

    
    A, _, local2orig = build_induced_adjacency_from_edges(
        edge_file, selected_nodes_orig=sampled_users_orig, directed=directed
    )

    
    if model_type == "usm_mc":
        model = InfluenceMaximizationUSMModularCost(
            num_nodes=A.shape[0],
            adjacency=A,
            directed=directed,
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
        outs.append(A)
    return tuple(outs) if len(outs) > 1 else model




def build_default_youtube_model_modular_cost():
    return build_influence_model_from_snap(
        cmty_file=COMMUNITY_FILE_PATH,
        edge_file=EDGE_FILE_PATH,
        sample_n=1500,
        topK=50,
        model_type="usm_mc",
        rng_seed=7,
        directed=False,
        include_self=False,
        llambda=0.1,
        return_mapping=False,
        return_adjacency=False
    )


def build_default_youtube_model_modular_cost_small():
    return build_influence_model_from_snap(
        cmty_file=COMMUNITY_FILE_PATH,
        edge_file=EDGE_FILE_PATH,
        sample_n=20,
        topK=50,
        model_type="usm_mc",
        rng_seed=7,
        directed=False,
        include_self=False,
        llambda=0.1,
        return_mapping=False,
        return_adjacency=False
    )



if __name__ == "__main__":
    

    model, local2orig, A = build_influence_model_from_snap(
        cmty_file=COMMUNITY_FILE_PATH,
        edge_file=EDGE_FILE_PATH,
        sample_n=1500,
        topK=50,
        rng_seed=7,
        directed=False,
        include_self=False,
        llambda=0.1,
        return_mapping=True,
        return_adjacency=True,
        model_type="usm_mc",
    )

    print("Sampled nodes:", len(local2orig))
    print("Edges in induced graph:", int(
        A.sum() // (1 if model.directed else 2)))
    
    print("Objective([0,1,2,3,4]) =", model.objective([0, 1, 2, 3, 4]))
    print(len(model.ground_set))
