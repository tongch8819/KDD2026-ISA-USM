

from scipy.sparse.csgraph import connected_components
from scipy import sparse as sp
from application.revenue_maximization import RevenueMaxUSMModularCost


import numpy as np
import pandas as pd
from typing import Tuple
from scipy import sparse as sp  
import os


EGOFACEBOOK_PATH = os.path.join(os.path.dirname(
    __file__), "ego-Facebook/facebook_combined.txt")
MUSAEFACEBOOK_PATH = os.path.join(os.path.dirname(
    __file__), "musae-Facebook/musae_facebook_edges.csv")

def _load_ego_facebook_combined(path_txt: str) -> np.ndarray:
    u, v = [], []
    with open(path_txt, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line[0] in "#%":
                continue
            a, b = line.split()[:2]
            u.append(int(a))
            v.append(int(b))
    return np.column_stack([u, v]).astype(np.int64)


def _load_musae_facebook_edges(path_csv: str) -> np.ndarray:
    df = pd.read_csv(path_csv)
    cols = list(df.columns)[:2]
    return df[cols].to_numpy(dtype=np.int64)


def _compact_edges_to_sparse(edges: np.ndarray, undirected: bool = True) -> Tuple[sp.csr_matrix, np.ndarray]:
    """Return adjacency as CSR (bool) and local->original ids."""
    ids = np.union1d(edges[:, 0], edges[:, 1])
    id2idx = {int(x): i for i, x in enumerate(ids)}
    u = np.fromiter((id2idx[int(x)] for x in edges[:, 0]),
                    count=edges.shape[0], dtype=np.int64)
    v = np.fromiter((id2idx[int(x)] for x in edges[:, 1]),
                    count=edges.shape[0], dtype=np.int64)
    n = ids.size
    data = np.ones_like(u, dtype=np.bool_)
    A = sp.csr_matrix((data, (u, v)), shape=(n, n))
    
    if undirected:
        A = (A + A.T).astype(bool)

    
    A = A.tolil(copy=False)
    A.setdiag(0)          
    A = A.tocsr(copy=False)
    A.eliminate_zeros()
    return A, ids


def _make_weight_matrix_sparse(A: sp.csr_matrix, mode: str = "uniform",
                               low: float = 1.0, high: float = 2.0, seed: int = 7) -> sp.csr_matrix:
    """Create W with values only on nonzeros of A (CSR)."""
    A = A.tocsr(copy=True)
    n = A.shape[0]
    nnz = A.nnz
    if mode == "uniform":
        rng = np.random.default_rng(seed)
        vals = rng.uniform(low, high, size=nnz).astype(np.float32)
    elif mode == "ones":
        vals = np.ones(nnz, dtype=np.float32)
    elif mode == "degree_norm":
        
        indeg = np.asarray(A.sum(axis=1)).ravel().astype(np.float32)
        indeg[indeg == 0] = 1.0
        
        rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(A.indptr))
        vals = (1.0 / indeg[rows]).astype(np.float32)
    else:
        raise ValueError("Unknown weight mode.")
    W = sp.csr_matrix((vals, A.indices.copy(), A.indptr.copy()), shape=A.shape)
    return W


def build_snap_facebook_revenue(dataset: str,
                                path: str,
                                model_type: str = "cardinality",
                                k: int = 25,
                                llambda: float = 0.1,
                                alpha: float = 0.9,
                                weight_mode: str = "uniform",
                                seed: int = 7,
                                node_sampler: str | None = None,
                                node_param: int | None = None,
                                edge_cap: int | None = None):
    if dataset == "ego":
        edges = _load_ego_facebook_combined(path)
        undirected = True
    elif dataset == "musae":
        edges = _load_musae_facebook_edges(path)
        undirected = True
    else:
        raise ValueError("dataset must be 'ego' or 'musae'.")

    A, local2orig = _compact_edges_to_sparse(edges, undirected=undirected)
    
    keep_map = None
    if node_sampler is not None:
        if node_sampler == "lcc":
            A, keep_map = sample_lcc(A)
        elif node_sampler == "topk":
            assert node_param is not None and node_param > 0
            A, keep_map = sample_topk_degree(A, node_param)
        elif node_sampler == "kcore":
            assert node_param is not None and node_param > 0
            A, keep_map = kcore(A, node_param)
        elif node_sampler == "rw":
            assert node_param is not None and node_param > 0
            A, keep_map = random_walk_sample(A, node_param)
        else:
            raise ValueError("unknown node_sampler")
        
        local2orig = local2orig[keep_map]

    W = _make_weight_matrix_sparse(A, mode=weight_mode, seed=seed)
    
    if edge_cap is not None and edge_cap > 0:
        W = cap_outdegree(W, edge_cap)

    if model_type == "usm_mc":
        model = RevenueMaxUSMModularCost(
            W, llambda=llambda, alpha=alpha, debug=False)
    else:
        raise ValueError("model_type must be 'usm_mc'.")

    return model, W, A, local2orig


def _subgraph_csr(A: sp.csr_matrix, keep: np.ndarray) -> sp.csr_matrix:
    keep = np.asarray(keep, dtype=np.int64)
    A2 = A[keep][:, keep]  
    A2.eliminate_zeros()
    return A2


def sample_lcc(A: sp.csr_matrix):
    n_components, labels = connected_components(
        A, directed=False, return_labels=True)
    
    largest = np.argmax(np.bincount(labels))
    keep = np.where(labels == largest)[0]
    return _subgraph_csr(A, keep), keep


def sample_topk_degree(A: sp.csr_matrix, k: int):
    deg = np.asarray(A.sum(axis=1)).ravel()
    if k >= A.shape[0]:
        keep = np.arange(A.shape[0], dtype=np.int64)
    else:
        
        idx = np.argpartition(-deg, kth=k-1)[:k]
        keep = np.sort(idx)
    return _subgraph_csr(A, keep), keep


def kcore(A: sp.csr_matrix, k: int):
    A = A.tocsr(copy=True)
    deg = np.asarray(A.sum(axis=1)).ravel().astype(np.int64)
    keep = np.ones(A.shape[0], dtype=bool)
    changed = True
    while changed:
        to_drop = np.where((deg < k) & keep)[0]
        if to_drop.size == 0:
            changed = False
        else:
            keep[to_drop] = False
            
            A = A[keep][:, keep]
            deg = np.asarray(A.sum(axis=1)).ravel().astype(np.int64)
    keep_idx = np.where(keep)[0]
    return A, keep_idx


def random_walk_sample(A: sp.csr_matrix, target: int, seed: int = 7):
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    start = rng.integers(0, n)
    visited = {int(start)}
    cur = int(start)
    indptr, indices = A.indptr, A.indices
    while len(visited) < min(target, n):
        nbrs = indices[indptr[cur]:indptr[cur+1]]
        if nbrs.size == 0:
            
            cur = int(rng.choice(list(visited))) if visited else int(
                rng.integers(0, n))
            continue
        nxt = int(nbrs[rng.integers(0, nbrs.size)])
        visited.add(nxt)
        cur = nxt
    keep = np.array(sorted(visited), dtype=np.int64)
    return _subgraph_csr(A, keep), keep


def cap_outdegree(A: sp.csr_matrix, dmax: int):
    """For each column j, keep at most dmax entries with largest boolean value (ties arbitrary).
       Since A is unweighted (bool), this just caps count; apply AFTER building weighted W."""
    
    
    X = A.tocsc(copy=True)  
    indptr, indices, data = X.indptr, X.indices, X.data
    new_indptr = [0]
    new_indices = []
    new_data = []
    for j in range(X.shape[1]):
        start, end = indptr[j], indptr[j+1]
        col_idx = indices[start:end]
        col_dat = data[start:end]
        if end - start > dmax:
            
            take = np.argpartition(-col_dat, dmax-1)[:dmax]
            col_idx = col_idx[take]
            col_dat = col_dat[take]
            order = np.argsort(col_idx)
            col_idx = col_idx[order]
            col_dat = col_dat[order]
        new_indices.extend(col_idx.tolist())
        new_data.extend(col_dat.tolist())
        new_indptr.append(len(new_indices))
    Xc = sp.csc_matrix((np.array(new_data), np.array(
        new_indices), np.array(new_indptr)), shape=X.shape)
    return Xc.tocsr()




def build_default_snap_facebook_revenue_ego_modular_cost():
    model, *_ = build_snap_facebook_revenue(
        dataset="ego",
        path=EGOFACEBOOK_PATH,
        model_type="usm_mc", k=25, alpha=0.9, weight_mode="uniform",
        node_sampler="topk", node_param=4039,   
        edge_cap=50                              
    )
    return model

def build_default_snap_facebook_revenue_ego_modular_cost_small():
    model, *_ = build_snap_facebook_revenue(
        dataset="ego",
        path=EGOFACEBOOK_PATH,
        model_type="usm_mc", k=25, alpha=0.9, weight_mode="uniform",
        node_sampler="topk", node_param=20,   
        edge_cap=50                              
    )
    return model

def build_default_snap_facebook_revenue_musae_modular_cost():
    model, *_ = build_snap_facebook_revenue(
        dataset="musae",
        path=MUSAEFACEBOOK_PATH,
        model_type="usm_mc", k=50, alpha=0.9, weight_mode="ones",
        node_sampler="rw", node_param=5000,     
        edge_cap=50
    )
    return model

def build_default_snap_facebook_revenue_musae_modular_cost_small():
    model, *_ = build_snap_facebook_revenue(
        dataset="musae",
        path=MUSAEFACEBOOK_PATH,
        model_type="usm_mc", k=50, alpha=0.9, weight_mode="ones",
        node_sampler="rw", node_param=20,     
        edge_cap=50
    )
    return model


if __name__ == "__main__":
    
    model, W, A, map_ids = build_snap_facebook_revenue(
        dataset="ego", path=EGOFACEBOOK_PATH,
        model_type="usm_mc", k=25, alpha=0.9, weight_mode="uniform",
        node_sampler="rw", node_param=4039,     
        edge_cap=50
    )
    print("Size of ground set:", len(model.ground_set))
    print("(Ego Facebook) Objective of first 5 elements:",
          model.objective([0, 1, 2, 3, 4]))

    
    model, W, A, map_ids = build_snap_facebook_revenue(
        dataset="musae", path=MUSAEFACEBOOK_PATH,
        model_type="usm_mc", k=50, alpha=0.9, weight_mode="ones",
        node_sampler="rw", node_param=5000,     
        edge_cap=50
    )

    print("Size of ground set:", len(model.ground_set))
    print("(Musae Facebook) Objective of first 5 elements:",
          model.objective([0, 1, 2, 3, 4]))
