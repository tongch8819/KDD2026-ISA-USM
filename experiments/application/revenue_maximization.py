from typing import Union
from application.base_model import BaseModel
from application.constraint import CardinalityConstraint, KnapsackConstraint
import numpy as np
from typing import Iterable
from scipy import sparse as sp


class RevenueMaxBase(BaseModel):
    """
    f(S) = sum_i V( sum_{j in S} W[i,j] ),   V(y) = y^alpha,  0<alpha<1
    W may be dense ndarray or scipy.sparse CSR/CSC. Prefer CSR.
    """

    def __init__(self, W, alpha: float = 0.9, debug: bool = False):
        super().__init__()
        if sp.issparse(W):
            W = W.tocsr().astype(np.float32, copy=False)
        else:
            W = np.asarray(W, dtype=np.float32)
            np.fill_diagonal(W, 0.0)
        self.W = W
        self.n = W.shape[0]
        assert 0.0 < alpha < 1.0
        self.alpha = np.float32(alpha)
        self.debug = debug

    def __repr__(self):
        return "Revenue Maximization (concave-over-coverage)"

    @property
    def ground_set(self):
        return np.arange(self.n, dtype=np.int64)

    def _exposure_sum_sparse(self, S_idx: np.ndarray) -> np.ndarray:
        if S_idx.size == 0:
            return np.zeros(self.n, dtype=np.float32)
        col_subset = self.W[:, S_idx]
        return np.asarray(col_subset.sum(axis=1)).ravel().astype(np.float32)

    def _objective_mono_part(self, S: Iterable[int]) -> float:
        S_idx = np.fromiter(S, dtype=np.int64) if not isinstance(
            S, (list, np.ndarray)) else np.asarray(S, dtype=np.int64)
        if S_idx.size == 0:
            return 0.0
        if sp.issparse(self.W):
            exposure = self._exposure_sum_sparse(S_idx)
        else:
            exposure = self.W[:, S_idx].sum(
                axis=1).astype(np.float32, copy=False)
        np.power(exposure, self.alpha, out=exposure)
        fS = float(exposure.sum(dtype=np.float32))
        if self.debug:
            print(f"f(S)={fS:.6g} | |S|={S_idx.size}")
        return fS


class RevenueMaxKnapsack(RevenueMaxBase):
    """
    Maximize f(S) subject to sum_i w_i <= budget.
    Used as the constrained counterpart for MSM-based upper bounds.
    """

    def __init__(self, W, costs=None, budget: float = 1.0, alpha: float = 0.9, debug: bool = False):
        super().__init__(W, alpha=alpha, debug=debug)
        if costs is None:
            self.costs = np.ones(self.n, dtype=float).tolist()
        else:
            self.costs = np.asarray(list(costs), dtype=float).tolist()
            assert len(self.costs) == self.n
        self.budget = float(budget)
        self.constraint = KnapsackConstraint(self.costs, self.budget)

    def _cost_function(self, S: Iterable[int]) -> float:
        S = list(S if isinstance(S, Iterable) else [S])
        return float(sum(self.costs[i] for i in S))

    def objective(self, S: Iterable[int], has_param: bool = False):
        super().objective()
        S = list(S if isinstance(S, Iterable) else [S])
        fS = self._objective_mono_part(S)
        return fS


class RevenueMaxUSMModularCost(RevenueMaxBase):
    def __init__(self, W, llambda: float = 0.1, costs=None,
                 cost_range=(1.0, 5.0), cost_scale: float = 1.0, cost_variability: float = 0.25,
                 seed=None, alpha: float = 0.9, debug: bool = False):
        super().__init__(W, alpha=alpha, debug=debug)
        self.llambda = float(llambda)
        if costs is None:
            if seed is not None:
                np.random.seed(seed)
            w = np.random.uniform(
                low=cost_range[0], high=cost_range[1], size=self.n)
            # w *= cost_scale * (1.0 + cost_variability * np.random.randn(self.n))
            w = np.clip(w, 1e-6, None)
            self.costs = w.tolist()
        else:
            self.costs = np.asarray(list(costs), dtype=float).tolist()
            assert len(self.costs) == self.n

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

    def get_equivalent_model(self, budget: float) -> RevenueMaxKnapsack:
        """
        Constrained counterpart for MSM UBs: maximize f(S) s.t. sum_i w_i  leq  budget.
        """
        return RevenueMaxKnapsack(
            self.W, costs=self.costs, budget=float(budget),
            alpha=float(self.alpha), debug=self.debug
        )

    def get_confined_model(self, A, B):
        """
        A, B specifies a sublattice to remap the original problem instance into a smaller one.
        """
        return RevenueMaxUSMModularCostConfined(self, A, B)


SetLike = Union[Iterable[int], np.ndarray, set, list, tuple, int]


def _as_sorted_unique(arr: SetLike) -> np.ndarray:
    if isinstance(arr, (set, list, tuple, np.ndarray)):
        x = np.array(list(arr), dtype=int)
    else:
        x = np.array([int(arr)], dtype=int)
    return np.array(sorted(set(int(v) for v in x.tolist())), dtype=int)


class RevenueMaxUSMModularCostConfined(RevenueMaxBase):
    """
    Confined view of RevenueMaxUSMModularCost on [A,B].
    Domain: T  subset  U = B setminus A (ORIGINAL indices).
    Objective: (f(A  cup  T) - f(A)) -  lambda  * sum_{i in T} cost[i].
    """

    def __init__(self, base: "RevenueMaxUSMModularCost", A: SetLike, B: SetLike):
        self._parent = base
        self.query_count = base.query_count
        
        self.llambda = float(base.llambda)
        self.W = base.W
        self.n = base.n
        self.alpha = np.float32(base.alpha)
        self.costs = list(base.costs)
        self.debug = getattr(base, "debug", False)
        self._A_set = _as_sorted_unique(A)
        self._B_set = _as_sorted_unique(B)
        full_V = set(range(self.n))
        if not set(self._A_set.tolist()).issubset(set(self._B_set.tolist())):
            raise ValueError("Require A  subset  B.")
        if not set(self._B_set.tolist()).issubset(full_V):
            raise ValueError(
                "B must be a subset of the original ground set V.")
        self._U_set = np.array(
            sorted(set(self._B_set.tolist()) - set(self._A_set.tolist())), dtype=int)
        self._fA = self._objective_mono_part(
            self._A_set.tolist()) if self._A_set.size > 0 else 0.0

    def __repr__(self):
        return f"RevenueMaxUSMModularCostConfined(A={self._A_set.tolist()}, B={self._B_set.tolist()})"

    @property
    def ground_set(self) -> np.ndarray:
        return self._U_set

    def _objective_mono_part(self, S: Iterable[int]) -> float:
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
            print(f"[Confined USM-MC | Rev] f(A cup T)={f_AU:.6g}, f(A)={self._fA:.6g}, "
                  f" delta f={f_marg:.6g}, cost(T)={c_T:.6g},  lambda ={self.llambda:.6g} -> {val:.6g}")
        return (val, (f_marg, c_T)) if has_param else val

    def get_equivalent_model(self, budget: float) -> "RevenueMaxKnapsackConfined":
        return RevenueMaxKnapsackConfined(self, float(budget))


class RevenueMaxKnapsackConfined(BaseModel):
    """
    Knapsack 'equivalent' model on [A,B]:
    F(S) = f(A  cup  S) - f(A) over S  subset  U = B setminus A,
    with sum_{i in S} cost[i]  leq  budget.
    Thin adapter for MSM upper bounds; constants don't affect argmax.
    """

    def __init__(self, parent_confined: "RevenueMaxUSMModularCostConfined", budget: float):
        self._parent = parent_confined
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
        A_union_S = np.concatenate(
            [self._parent._A_set, S]).astype(int).tolist()
        f_AS = self._parent._objective_mono_part(A_union_S)
        return float(f_AS - self._parent._fA)

    def cost(self, S: SetLike) -> float:
        S = _as_sorted_unique(S)
        if S.size == 0:
            return 0.0
        return float(sum(self.costs[i] for i in S.tolist()))
