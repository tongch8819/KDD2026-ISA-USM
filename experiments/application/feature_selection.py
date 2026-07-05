from application.base_model import BaseModel
from application.constraint import CardinalityConstraint, KnapsackConstraint
import os
import numpy as np
import pandas as pd
from typing import Iterable, Optional, Tuple, List, Dict, Sequence
from typing import Union
SetLike = Union[Iterable[int], Sequence[int], np.ndarray, set, list, tuple]


def _as_sorted_unique(arr: SetLike) -> np.ndarray:
    if isinstance(arr, (set, list, tuple, np.ndarray)):
        x = np.array(list(arr), dtype=int)
    else:
        x = np.array([int(arr)], dtype=int)
    return np.array(sorted(set(int(v) for v in x.tolist())), dtype=int)


class FeatureSelectionJointEntropyBase(BaseModel):
    """
    f(S) = H(X_S, Y) using empirical (plug-in) entropy, base-2.
    X is binary [m, d] (0/1 or bool), y are class labels (arbitrary hashable).
    """

    def __init__(self, X_bin: np.ndarray, y: np.ndarray, debug: bool = False):
        super().__init__()
        assert X_bin.dtype == bool or set(np.unique(X_bin)).issubset({0, 1})
        self.X = X_bin.astype(np.uint8, copy=False)
        _, y_inv = np.unique(y, return_inverse=True)
        self.y = y_inv.astype(np.int64, copy=False)
        self.m, self.d = self.X.shape
        self.L = int(self.y.max()) + 1
        self.debug = debug

    def __repr__(self):
        return "Feature Selection (Joint Entropy)"

    @property
    def ground_set(self):
        return np.arange(self.d)

    @staticmethod
    def _entropy_from_counts(counts: np.ndarray) -> float:
        counts = counts.astype(np.float64, copy=False)
        p = counts / counts.sum()
        p = p[p > 0]
        return float(-(p * np.log2(p)).sum())

    def _objective_mono_part(self, S: Iterable[int]) -> float:
        """
        Compute H(X_S, Y) from scratch (empirical) without any bit-packing.
        Uses unique over rows to form the joint histogram exactly.
        """
        if not isinstance(S, Iterable):
            S = [S]
        S = list(S)
        if len(S) == 0:
            _, cnt = np.unique(self.y, return_counts=True)
            return self._entropy_from_counts(cnt)
        joint = np.column_stack((self.y, self.X[:, S]))
        _, counts = np.unique(joint, axis=0, return_counts=True)
        H = self._entropy_from_counts(counts)
        if self.debug:
            print(f"H(X_S,Y)={H:.6f} |S|={len(S)}")
        return H


class FeatureSelectionJointEntropyKnapsack(FeatureSelectionJointEntropyBase):
    """
    Monotone model: maximize H(X_S, Y) subject to sum_i cost[i] <= budget.
    Used as the constrained counterpart for MSM-based upper bounds.
    """

    def __init__(self, X_bin: np.ndarray, y: np.ndarray,
                 costs: Sequence[float], budget: float, debug: bool = False):
        super().__init__(X_bin, y, debug)
        self.costs = np.asarray(costs, dtype=float).tolist()
        assert len(self.costs) == self.d
        self.budget = float(budget)
        self.constraint = KnapsackConstraint(self.costs, self.budget)

    def _cost_function(self, S: Iterable[int]) -> float:
        S = list(S) if isinstance(S, Iterable) else [S]
        return float(sum(self.costs[i] for i in S))

    def objective(self, S: Iterable[int], has_param: bool = False):
        super().objective()
        S = list(S) if isinstance(S, Iterable) else [S]
        fS = self._objective_mono_part(S)
        return fS


class FeatureSelectionJointEntropyUSMMC(FeatureSelectionJointEntropyBase):
    def __init__(self, X_bin: np.ndarray, y: np.ndarray,
                 llambda: float = 0.1, costs: Optional[Sequence[float]] = None,
                 debug: bool = False):
        super().__init__(X_bin, y, debug)
        self.llambda = float(llambda)
        self.costs = (np.asarray(costs, dtype=float).tolist()
                      if costs is not None else self._generate_costs())

    def _generate_costs(self, cost_range: Tuple[float, float] = (1.0, 5.0),
                        cost_scale: float = 1.0, cost_variability: float = 0.25,
                        seed: Optional[int] = None) -> List[float]:
        if seed is not None:
            np.random.seed(seed)
        w = np.random.uniform(
            low=cost_range[0], high=cost_range[1], size=self.d)
        # w *= cost_scale * (1.0 + cost_variability * np.random.randn(self.d))
        w = np.clip(w, 1e-6, None)
        return w.tolist()

    def _cost_function(self, S: Iterable[int]) -> float:
        S = list(S) if isinstance(S, Iterable) else [S]
        return float(sum(self.costs[i] for i in S))

    def objective(self, S: Iterable[int], has_param: bool = False):
        super().objective()
        S = list(S) if isinstance(S, Iterable) else [S]
        fS = self._objective_mono_part(S)
        cS = self._cost_function(S)
        val = fS - self.llambda * cS
        return (val, (fS, cS)) if has_param else val

    def get_equivalent_model(self, budget: float) -> FeatureSelectionJointEntropyKnapsack:
        """
        Constrained counterpart (for MSM upper bounds): maximize H(X_S, Y) s.t. sum_i w_i  leq  budget.
        """
        return FeatureSelectionJointEntropyKnapsack(self.X, self.y, costs=self.costs,
                                                    budget=float(budget), debug=self.debug)

    def get_confined_model(self, A, B):
        """
        A, B specifies a sublattice to remap the original problem instance into a smaller one.
        """
        return FeatureSelectionJointEntropyUSMMCConfined(self, A, B)


class FeatureSelectionJointEntropyUSMMCConfined(BaseModel):
    """
    View of FeatureSelectionJointEntropyUSMMC (modular cost) confined to [A,B].
    Domain: T  subset  U = B setminus A  (original feature indices).
    Objective: (H(X_{A  cup T}, Y) - H(X_A, Y)) -  lambda  * sum_{i in T} cost[i].
    """

    def __init__(self, base: "FeatureSelectionJointEntropyUSMMC", A: SetLike, B: SetLike):
        super().__init__()
        self._parent = base
        self.query_count = base.query_count
        
        self.llambda = float(base.llambda)
        self.d = base.d
        self.costs = list(base.costs)
        self.debug = getattr(base, "debug", False)
        self._A_set = _as_sorted_unique(A)
        self._B_set = _as_sorted_unique(B)
        full_V = set(range(self.d))
        if not set(self._A_set.tolist()).issubset(set(self._B_set.tolist())):
            raise ValueError("Require A  subset  B.")
        if not set(self._B_set.tolist()).issubset(full_V):
            raise ValueError(
                "B must be a subset of the original ground set V.")
        self._U_set = np.array(
            sorted(set(self._B_set.tolist()) - set(self._A_set.tolist())),
            dtype=int
        )
        self._fA = self._objective_mono_part(self._A_set.tolist()) if self._A_set.size > 0 else \
            self._objective_mono_part([])

    def __repr__(self):
        return f"FeatureSelectionJointEntropyUSMMCConfined(A={self._A_set.tolist()}, B={self._B_set.tolist()})"

    @property
    def ground_set(self) -> np.ndarray:
        """Confined ground set U = B \\ A, expressed in ORIGINAL indices."""
        return self._U_set

    def _objective_mono_part(self, S: List[int]) -> float:
        return self._parent._objective_mono_part(S)

    def _cost_function(self, T: SetLike) -> float:
        """Modular cost on the remapped domain: g(T|A) = sum_{i in T} cost[i]."""
        T = _as_sorted_unique(T)
        if T.size == 0:
            return 0.0
        return float(sum(self.costs[int(i)] for i in T.tolist()))

    def objective(self, T: SetLike, has_param: bool = False):
        """
        value(T) = H(X_{A  cup T}, Y) - H(X_A, Y) -  lambda  * sum_{i in T} cost[i],  for T  subset  U.
        """
        super().objective()
        T = _as_sorted_unique(T)
        if T.size == 0:
            return (0.0, (0.0, 0.0)) if has_param else 0.0
        if not set(T.tolist()).issubset(set(self._U_set.tolist())):
            raise ValueError("Input set contains elements outside U = B\\A.")
        A_union_T = np.concatenate([self._A_set, T]).astype(int).tolist()
        f_AU = self._objective_mono_part(A_union_T)
        f_marg = float(f_AU - self._fA)
        g_marg = self._cost_function(T)
        val = f_marg - self.llambda * g_marg
        if self.debug:
            print(f"[Confined USM-MC | FS] H(A  cup T,Y)={f_AU:.6g}, H(A,Y)={self._fA:.6g}, "
                  f" delta H={f_marg:.6g}, cost(T)={g_marg:.6g},  lambda ={self.llambda:.6g} -> {val:.6g}")
        return (val, (f_marg, g_marg)) if has_param else val

    def get_equivalent_model(self, budget: float) -> "FeatureSelectionJointEntropyKnapsackConfined":
        """
        Knapsack UB on the confined instance:
        maximize H(X_{A  cup T}, Y) - H(X_A, Y)  s.t. sum_{i in T} cost[i]  leq  budget, T  subset  U.
        """
        return FeatureSelectionJointEntropyKnapsackConfined(self, budget=float(budget))


class FeatureSelectionJointEntropyKnapsackConfined(BaseModel):
    """
    Knapsack-constrained 'equivalent' model on the sublattice [A,B],
    exposing F(T) = H(X_{A  cup T}, Y) - H(X_A, Y) over T  subset  U = B setminus A,
    with sum_{i in T} cost[i]  leq  budget.
    Thin adapter for upper bounds; constants don't affect argmax.
    """

    def __init__(self, parent_confined: "FeatureSelectionJointEntropyUSMMCConfined", budget: float):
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
        Knapsack equivalent uses the monotone part on the remapped instance:
            F(S) = H(X_{A  cup S}, Y) - H(X_A, Y),  for S  subset  U.
        (Constraint is handled via self.constraint or by reading self.costs/self.budget.)
        """
        super().objective()
        S = _as_sorted_unique(S)
        if S.size == 0:
            return 0.0
        if not set(S.tolist()).issubset(set(self._parent._U_set.tolist())):
            raise ValueError("Input set contains elements outside U = B\\A.")
        A_union_S = np.concatenate(
            [self._parent._A_set, S]).astype(int).tolist()
        f_AS = self._parent._objective_mono_part(A_union_S)
        return float(f_AS - self._parent._fA)

    def cost(self, S: SetLike) -> float:
        S = _as_sorted_unique(S)
        if S.size == 0:
            return 0.0
        return float(sum(self.costs[int(i)] for i in S.tolist()))
