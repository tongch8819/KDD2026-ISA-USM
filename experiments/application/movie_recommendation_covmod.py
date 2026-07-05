import os
import numpy as np
import pandas as pd
from typing import Optional, Tuple, List, Dict, Iterable, Set

from application.base_model import BaseModel
from application.constraint import CardinalityConstraint, KnapsackConstraint

RATING_PATH = os.path.join(os.path.dirname(__file__), "ml-100k", "u.data")





def _load_movielens_ratings(path: str) -> pd.DataFrame:
    """Return df with columns: user (0..U-1), movie (0..M-1), rating (float)."""
    fname = os.path.basename(path).lower()
    if fname.endswith(".csv"):
        df = pd.read_csv(path)  
        uid = {u: i for i, u in enumerate(sorted(df["userId"].unique()))}
        mid = {m: i for i, m in enumerate(sorted(df["movieId"].unique()))}
        return pd.DataFrame({
            "user": df["userId"].map(uid).astype(int),
            "movie": df["movieId"].map(mid).astype(int),
            "rating": df["rating"].astype(float),
        })
    
    df = pd.read_csv(path, sep="\t", names=["user", "movie", "rating", "ts"], engine="python")
    df["user"] = df["user"].astype(int) - 1
    df["movie"] = df["movie"].astype(int) - 1
    df["rating"] = df["rating"].astype(float)
    return df[["user", "movie", "rating"]]

def _iterative_filter(df: pd.DataFrame, min_user_r: int, min_movie_r: int, max_passes: int = 5) -> pd.DataFrame:
    cur = df.copy()
    for _ in range(max_passes):
        u_ok = cur.groupby("user")["movie"].count()
        m_ok = cur.groupby("movie")["user"].count()
        keep_u = set(u_ok[u_ok >= min_user_r].index)
        keep_m = set(m_ok[m_ok >= min_movie_r].index)
        nxt = cur[cur["user"].isin(keep_u) & cur["movie"].isin(keep_m)]
        if len(nxt) == len(cur): break
        cur = nxt
    return cur

def _remap_compact(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    users = sorted(df["user"].unique())
    movies = sorted(df["movie"].unique())
    u_map = {u: i for i, u in enumerate(users)}
    m_map = {m: i for i, m in enumerate(movies)}
    df2 = pd.DataFrame({
        "user": df["user"].map(u_map).astype(int),
        "movie": df["movie"].map(m_map).astype(int),
        "rating": df["rating"].astype(float),
    })
    return df2, np.array(users, int), np.array(movies, int)

def _top_active(df: pd.DataFrame, max_users: Optional[int], max_movies: Optional[int], users_first=True) -> pd.DataFrame:
    cur = df
    if users_first:
        if max_users is not None:
            topu = cur.groupby("user")["movie"].count().sort_values(ascending=False).head(max_users).index
            cur = cur[cur["user"].isin(topu)]
        if max_movies is not None:
            topm = cur.groupby("movie")["user"].count().sort_values(ascending=False).head(max_movies).index
            cur = cur[cur["movie"].isin(topm)]
    else:
        if max_movies is not None:
            topm = cur.groupby("movie")["user"].count().sort_values(ascending=False).head(max_movies).index
            cur = cur[cur["movie"].isin(topm)]
        if max_users is not None:
            topu = cur.groupby("user")["movie"].count().sort_values(ascending=False).head(max_users).index
            cur = cur[cur["user"].isin(topu)]
    return cur

def _binary_like_matrix(df: pd.DataFrame, thr: float, movies: int, users: int) -> np.ndarray:
    """B[i,u]=1 if user u rated movie i >= thr; else 0."""
    B = np.zeros((movies, users), dtype=bool)
    rows = df.index[df["rating"] >= thr]
    mi = df.loc[rows, "movie"].to_numpy()
    ui = df.loc[rows, "user"].to_numpy()
    if mi.size:
        B[mi, ui] = True
    return B

def _bayesian_movie_quality(df: pd.DataFrame, m0: float = 20.0) -> np.ndarray:
    """
    Bayesian-smoothed average rating per movie:
      q_i = (mu*m0 + sum_r_i) / (m0 + n_i)
    where mu is global mean, n_i is 
    """
    mu = df["rating"].mean() if len(df) else 0.0
    g = df.groupby("movie")["rating"].agg(["sum", "count"]).rename(columns={"sum":"s","count":"n"})
    q = (mu * m0 + g["s"]) / (m0 + g["n"])
    
    max_movie = int(df["movie"].max()) if len(df) else -1
    out = np.full(max_movie + 1, mu, dtype=float)
    out[q.index.to_numpy()] = q.to_numpy()
    return out




class MovieRecCovModBase(BaseModel):
    """
    f(S) = w_cov * (
         + w_qual * sum_{i in S} q[i]
    """
    def __init__(self, B_like: np.ndarray, q_quality: np.ndarray,
                 w_cov: float = 1.0, w_qual: float = 1.0, debug: bool = False):
        super().__init__()
        assert B_like.shape[0] == q_quality.shape[0]
        self.B = B_like.astype(bool)                
        self.q = q_quality.astype(float)            
        self.w_cov = float(w_cov)
        self.w_qual = float(w_qual)
        self.debug = debug
        self.num_movies, self.num_users = self.B.shape

    def __repr__(self): return "MovieRec (Coverage + Quality)"

    @property
    def ground_set(self): return np.arange(self.num_movies)

    def _objective_mono_part(self, S: Iterable[int]) -> float:
        S = list(S) if isinstance(S, (set, tuple, list, np.ndarray)) else [S]
        if len(S) == 0: return 0.0
        covered = np.any(self.B[S, :], axis=0)      
        cov_val = float(covered.sum())
        qual_val = float(self.q[S].sum())
        fS = self.w_cov * cov_val + self.w_qual * qual_val
        if self.debug:
            print(f"coverage={cov_val}, quality={qual_val}, f(S)={fS}, |S|={len(S)}")
        return fS

class MovieRecCovModKnapsack(MovieRecCovModBase):
    """
    Maximize f(S) subject to sum_i w_i <= budget.
    Used as the constrained counterpart for MSM-based upper bounds.
    """
    def __init__(self, B_like: np.ndarray, q_quality: np.ndarray,
                 costs: Optional[Iterable[float]] = None,
                 budget: float = 1.0,
                 w_cov: float = 1.0, w_qual: float = 1.0, debug: bool = False):
        super().__init__(B_like, q_quality, w_cov, w_qual, debug)
        if costs is None:
            self.costs = np.ones(self.num_movies, dtype=float).tolist()
        else:
            self.costs = np.asarray(list(costs), dtype=float).tolist()
            assert len(self.costs) == self.num_movies
        self.budget = float(budget)
        self.constraint = KnapsackConstraint(costs, budget)

    def _cost_function(self, S: Iterable[int]) -> float:
        S = list(S if isinstance(S, Iterable) else [S])
        return float(sum(self.costs[i] for i in S))

    def objective(self, S: Iterable[int], has_param: bool = False):
        super().objective()
        S = list(S if isinstance(S, Iterable) else [S])
        fS = self._objective_mono_part(S)
        return fS





class MovieRecCovModUSMModularCost(MovieRecCovModBase):
    def __init__(self, B_like: np.ndarray, q_quality: np.ndarray,
        llambda: float = 0.1,
        costs: Optional[Iterable[float]] = None,
        cost_range: Tuple[float, float] = (1.0, 5.0),
        cost_scale: float = 1.0,
        cost_variability: float = 0.25,
        seed: Optional[int] = None,
        w_cov: float = 1.0, w_qual: float = 1.0, debug: bool = False):
        super().__init__(B_like, q_quality, w_cov, w_qual, debug)
        self.llambda = float(llambda)
        if costs is None:
            if seed is not None:
                np.random.seed(seed)
            
            
            
            beta_samples = np.random.beta(a=10, b=2, size=self.num_movies)
            
            
            min_cost, max_cost = cost_range
            w = min_cost + beta_samples * (max_cost - min_cost)
            

            
            w *= cost_scale * (1.0 + cost_variability * np.random.randn(self.num_movies))
            w = np.clip(w, 1e-6, None)
            self.costs = w.tolist()
        else:
            self.costs = np.asarray(list(costs), dtype=float).tolist()
            assert len(self.costs) == self.num_movies

    def _cost_function(self, S: Iterable[int]) -> float:
        S = list(S if isinstance(S, Iterable) else [S])
        return float(sum(self.costs[i] for i in S))

    def objective(self, S: Iterable[int], has_param: bool = False):
        super().objective()
        S = list(S if isinstance(S, Iterable) else [S])
        if len(S) == 0:
            return 0.0 if not has_param else (0.0, (0.0, 0.0))
        fS = self._objective_mono_part(S)
        cS = self._cost_function(S)
        val = fS - self.llambda * cS
        return (val, (fS, cS)) if has_param else val

    def get_equivalent_model(self, budget: float) -> MovieRecCovModKnapsack:
        """
        Constrained counterpart for MSM UBs: maximize f(S) s.t. sum_i w_i  leq  budget.
        """
        return MovieRecCovModKnapsack(
            self.B, self.q, costs=self.costs, budget=float(budget),
            w_cov=self.w_cov, w_qual=self.w_qual, debug=self.debug
        )

    def get_confined_model(self, A, B):
        """
        A, B specifies a sublattice to remap the original problem instance into a smaller one.
        """
        return MovieRecCovModUSMModularCostConfined(self, A, B)






from typing import Union
import numpy as np

SetLike = Union[Iterable[int], np.ndarray, set, list, tuple, int]

def _as_sorted_unique(arr: SetLike) -> np.ndarray:
    if isinstance(arr, (set, list, tuple, np.ndarray)):
        x = np.array(list(arr), dtype=int)
    else:
        x = np.array([int(arr)], dtype=int)
    return np.array(sorted(set(int(v) for v in x.tolist())), dtype=int)





class MovieRecCovModUSMModularCostConfined(MovieRecCovModBase):
    """
    Confined view of MovieRecCovModUSMModularCost on [A,B].
    Domain: T  subset  U = B setminus A (ORIGINAL indices).
    Objective: (f(A  cup  T) - f(A)) -  lambda  * sum_{i in T} cost[i].
    """

    def __init__(
        self,
        base: "MovieRecCovModUSMModularCost",
        A: SetLike,
        B: SetLike,
    ):
        
        self._parent = base
        self.query_count = base.query_count
        
        self.llambda = float(base.llambda)
        self.B = base.B
        self.q = base.q
        self.costs = list(base.costs)  
        self.w_cov = base.w_cov
        self.w_qual = base.w_qual
        self.debug = getattr(base, "debug", False)
        self.num_movies, self.num_users = self.B.shape

        
        self._A_set = _as_sorted_unique(A)
        self._B_set = _as_sorted_unique(B)
        full_V = set(range(self.num_movies))
        if not set(self._A_set.tolist()).issubset(set(self._B_set.tolist())):
            raise ValueError("Require A  subset  B.")
        if not set(self._B_set.tolist()).issubset(full_V):
            raise ValueError("B must be a subset of the original ground set V.")

        self._U_set = np.array(sorted(set(self._B_set.tolist()) - set(self._A_set.tolist())), dtype=int)

        
        self._fA = self._objective_mono_part(self._A_set.tolist()) if self._A_set.size > 0 else 0.0

    def __repr__(self):
        return f"MovieRecCovModUSMModularCostConfined(A={self._A_set.tolist()}, B={self._B_set.tolist()})"

    @property
    def ground_set(self) -> np.ndarray:
        return self._U_set  

    
    def _objective_mono_part(self, S: List[int]) -> float:
        return self._parent._objective_mono_part(S)

    def _cost_function(self, T: SetLike) -> float:
        T = _as_sorted_unique(T)
        if T.size == 0:
            return 0.0
        return float(sum(self.costs[i] for i in T.tolist()))

    def objective(self, T: SetLike, has_param: bool = False):
        """
        value(T) = f(A  cup  T) - f(A) -  lambda  * sum_{i in T} cost[i],  for T  subset  U.
        """
        super().objective()
        T = _as_sorted_unique(T)
        if T.size == 0:
            return (0.0, (0.0, 0.0)) if has_param else 0.0
        if not set(T.tolist()).issubset(set(self._U_set.tolist())):
            raise ValueError("Input contains elements outside U = B\\A.")

        A_union_T = np.concatenate([self._A_set, T]).astype(int).tolist()
        f_AU = self._objective_mono_part(A_union_T)
        f_marg = float(f_AU - self._fA)
        c_T = self._cost_function(T)

        val = f_marg - self.llambda * c_T
        if self.debug:
            print(f"[Confined USM-MC | MovieRec] f(A cup T)={f_AU:.6g}, f(A)={self._fA:.6g}, "
                  f" delta f={f_marg:.6g}, cost(T)={c_T:.6g},  lambda ={self.llambda:.6g} -> {val:.6g}")
        return (val, (f_marg, c_T)) if has_param else val

    def get_equivalent_model(self, budget: float) -> "MovieRecCovModKnapsackConfined":
        return MovieRecCovModKnapsackConfined(self, float(budget))


class MovieRecCovModKnapsackConfined(BaseModel):
    """
    Knapsack 'equivalent' model on [A,B]:
    F(S) = f(A  cup  S) - f(A) over S  subset  U = B setminus A,
    with sum_{i in S} cost[i]  leq  budget.
    Thin adapter for MSM upper bounds; constants don't affect argmax.
    """

    def __init__(self, parent_confined: "MovieRecCovModUSMModularCostConfined", budget: float):
        self._parent = parent_confined
        self.query_count = parent_confined.query_count
        
        self.query_count = parent_confined.query_count
        
        self.budget = float(budget)
        
        self.costs = list(parent_confined.costs)
        
        self.constraint = KnapsackConstraint(self.costs, self.budget)

    @property
    def ground_set(self) -> np.ndarray:
        return self._parent.ground_set  

    def objective(self, S: SetLike) -> float:
        """
        F(S) = f(A  cup  S) - f(A); constraint is handled by the solver using self.constraint.
        """
        super().objective()
        S = _as_sorted_unique(S)
        if S.size == 0:
            return 0.0
        if not set(S.tolist()).issubset(set(self._parent._U_set.tolist())):
            raise ValueError("Input contains elements outside U = B\\A.")
        A_union_S = np.concatenate([self._parent._A_set, S]).astype(int).tolist()
        f_AS = self._parent._objective_mono_part(A_union_S)
        return float(f_AS - self._parent._fA)

    
    def cost(self, S: SetLike) -> float:
        S = _as_sorted_unique(S)
        if S.size == 0:
            return 0.0
        return float(sum(self.costs[i] for i in S.tolist()))










def build_movielens_rec_covmod(
    ratings_path: str,
    like_threshold: float = 4.0,            
    bayes_m0: float = 20.0,                 
    min_user_ratings: int = 5,
    min_movie_ratings: int = 5,
    max_users: Optional[int] = None,
    max_movies: Optional[int] = None,
    users_first: bool = True,
    w_cov: float = 1.0,
    w_qual: float = 1.0,
    model_type: str = "usm_uc",             
    llambda: float = 0.1,                   
    k: Optional[int] = None,                
    return_mapping: bool = True,
    return_matrices: bool = False,
):
    """
    Build 'movie recommendation (coverage + quality)' instance from MovieLens.
    """
    df = _load_movielens_ratings(ratings_path)
    df = _iterative_filter(df, min_user_ratings, min_movie_ratings)
    df = _top_active(df, max_users=max_users, max_movies=max_movies, users_first=users_first)
    df, local2orig_users, local2orig_movies = _remap_compact(df)

    n_users = int(df["user"].max()) + 1 if len(df) else 0
    n_movies = int(df["movie"].max()) + 1 if len(df) else 0

    B = _binary_like_matrix(df, like_threshold, n_movies, n_users)
    q = _bayesian_movie_quality(df, m0=bayes_m0)

    if model_type == "usm_mc":
        model = MovieRecCovModUSMModularCost(B, q, llambda=llambda, w_cov=w_cov, w_qual=w_qual, debug=False)
    else:
        raise ValueError("model_type must be 'usm_mc' or 'cardinality'.")

    outs: List = [model]
    if return_mapping:
        outs += [local2orig_movies, local2orig_users]
    if return_matrices:
        outs += [B, q]
    return tuple(outs) if len(outs) > 1 else model


def build_default_movie_recommendation_covmod_modular_cost():
    return build_movielens_rec_covmod(
        ratings_path=RATING_PATH,
        like_threshold=4.0,
        bayes_m0=20.0,
        min_user_ratings=5,
        min_movie_ratings=5,
        max_users=500,              
        max_movies=800,             
        w_cov=1.0,
        w_qual=0.05,                
        model_type="usm_mc",        
        llambda=0.05,
        k=None,
        return_mapping=False,
        return_matrices=False
    )

def build_default_movie_recommendation_covmod_modular_cost_small():
    return build_movielens_rec_covmod(
        ratings_path=RATING_PATH,
        like_threshold=4.0,
        bayes_m0=20.0,
        min_user_ratings=5,
        min_movie_ratings=5,
        max_users=50,              
        max_movies=20,             
        w_cov=1.0,
        w_qual=0.05,                
        model_type="usm_mc",        
        llambda=0.05,
        k=None,
        return_mapping=False,
        return_matrices=False
    )

if __name__ == "__main__":
    model, mov_map, usr_map, B_like, q_quality = build_movielens_rec_covmod(
        ratings_path=RATING_PATH,
        like_threshold=4.0,
        bayes_m0=20.0,
        min_user_ratings=5,
        min_movie_ratings=5,
        max_users=500,              
        max_movies=1349,             
        w_cov=1.0,
        w_qual=0.05,                
        model_type="usm_mc",        
        llambda=0.05,
        k=None,
        return_mapping=True,
        return_matrices=True
    )

    print("Facilities (movies):", len(mov_map))
    print("Customers (users):  ", len(usr_map))
    print("Objective([0,1,2,3,4]) =", model.objective([0,1,2,3,4]))
