from __future__ import annotations
from application.base_model import BaseModel
from application.constraint import CardinalityConstraint
import numpy as np
from typing import Iterable, List, Sequence, Union, Tuple
from collections.abc import Iterable
Index = Union[int, np.integer]
SetLike = Union[Iterable[Index], Sequence[Index], np.ndarray, set, list, tuple]


class FacilityLocationBase(BaseModel):
    """
    The Maximum Facility Location Problem (Max-FLP) is a combinatorial optimization problem where the goal is to select a subset of facilities to maximize the total utility while satisfying certain constraints.
    """

    def __init__(self, num_facilities, num_customers, profits=None, debug=False):
        """
        Initializes the Maximum Facility Location Problem with a knapsack constraint.
        Args:
            num_facilities (int): Number of available facilities.
            num_customers (int): Number of customers.
            profits (ndarray): A (num_facilities x num_customers) matrix where profits[i][j]
                               is the benefit of assigning customer j to facility i.
        """
        super().__init__()
        if profits is None:
            profits = self._generate_max_flp_instance(
                num_facilities, num_customers)
        assert profits.shape == (
            num_facilities, num_customers), "Profit matrix dimensions do not match."
        self.num_facilities = num_facilities
        self.num_customers = num_customers
        self.profits = profits
        self.debug = debug

    def __repr__(self):
        return f"Maximum Facility Location"

    @property
    def ground_set(self):
        return np.arange(self.num_facilities)

    def _objective_mono_part(self, selected_facilities: List[int]):
        """
        Computes the monotone part of the objective function for a given set of facilities.
        Args:
            selected_facilities (list): List of facility indices selected.
        Returns:
            float: The total profit of the selected facilities.
        """
        if len(selected_facilities) == 0:
            return 0
        if type(selected_facilities) == set:
            selected_facilities = list(selected_facilities)
        customer_profits = np.max(self.profits[selected_facilities, :], axis=0)
        fS = np.sum(customer_profits)
        if self.debug:
            print("f(S): ", fS, " | ", "|S|: ", len(selected_facilities))
        return fS

    def _generate_max_flp_instance(self, num_facilities, num_customers,
                                   profit_range=(5, 15), profit_scale=1.0, profit_variability=0.5,
                                   seed=None):
        """
        Generates a random Maximum Facility Location Problem instance.
        Args:
            num_facilities (int): Number of facilities.
            num_customers (int): Number of customers.
            profit_range (tuple): Min and max values for the base profit matrix.
            profit_scale (float): Scaling factor for profits.
            profit_variability (float): Controls how much profits vary per facility.
            seed (int, optional): Random seed for reproducibility.
        Returns:
            profits (ndarray): Generated profit matrix (num_facilities x num_customers).
        """
        if seed is not None:
            np.random.seed(seed)
        profits = np.random.uniform(low=profit_range[0], high=profit_range[1],
                                    size=(num_facilities, num_customers))
        profits *= profit_scale * \
            (1 + profit_variability * np.random.randn(num_facilities, 1))
        profits = np.clip(profits, 0, None)
        return profits


class FacilityLocationKnapsack(FacilityLocationBase):
    """
    Facility Location with Knapsack Constraint: max f(S) s.t. sum_{i in S} costs[i] <= budget.
    Equivalent to FacilityLocationUSMModularCost (USM-MC) for upper bounds.
    """

    def __init__(self, num_facilities, num_customers, profits=None, debug=False, costs: List[float] = None, budget: float = 100.0):
        super().__init__(num_facilities, num_customers, profits, debug)
        if costs is None:
            self.costs = self._generate_costs(seed=42)
        else:
            self.costs = costs
        self.budget = float(budget)
        try:
            from application.constraint import KnapsackConstraint
            self.constraint = KnapsackConstraint(self.costs, self.budget)
        except ImportError:
            self.constraint = None

    def _generate_costs(self, cost_range: tuple = (10, 50), cost_scale: float = 1.0, cost_variability: float = 0.5, seed: int = None) -> list:
        """Helper to generate random costs consistent with USMModularCost."""
        if seed is not None:
            np.random.seed(seed)
        costs = np.random.uniform(
            low=cost_range[0], high=cost_range[1], size=self.num_facilities)
        # costs *= cost_scale * (1 + cost_variability * np.random.randn(self.num_facilities))
        costs = np.clip(costs, 1, None).tolist()
        return costs

    def objective(self, selected_facilities: List[int]) -> float:
        """
        The objective is just the monotone part f(S).
        The constraint is handled by optimization algorithms.
        """
        super().objective()
        return self._objective_mono_part(selected_facilities)

    def _cost_function(self, selected_facilities: List[int]) -> float:
        """The cost is the sum of modular costs for the selected facilities."""
        if not isinstance(selected_facilities, Iterable):
            selected_facilities = [selected_facilities]
        return sum(self.costs[i] for i in selected_facilities)


class FacilityLocationUSMModularCost(FacilityLocationBase):
    def __init__(self, num_facilities, num_customers, profits=None, debug=False, llambda=0.1, costs=None):
        """
        Initializes the Maximum Facility Location Problem with a modular cost constraint.
        Args:
            num_facilities (int): Number of available facilities.
            num_customers (int): Number of customers.
            profits (ndarray): A (num_facilities x num_customers) matrix where profits[i][j]
                               is the benefit of assigning customer j to facility i.
            debug (bool): Whether to print debug information.
        """
        super().__init__(num_facilities, num_customers, profits, debug)
        self.costs = costs if costs is not None else self._generate_costs()
        self.llambda = llambda

    def _cost_function(self, selected_facilities: List[int]) -> float:
        """
        Computes the total cost for a given set of facilities.
        Args:
            selected_facilities (list): List of facility indices selected.
        Returns:
            float: The total cost of the selected facilities.
        """
        if not isinstance(selected_facilities, Iterable):
            selected_facilities = [selected_facilities]
        return sum(self.costs[i] for i in selected_facilities)

    def _generate_costs(self, cost_range: tuple = (10, 50), cost_scale: float = 1.0, cost_variability: float = 0.5,
                        seed: int = None) -> tuple:
        """Generates a random Max-FLP instance with knapsack constraint."""
        if seed is not None:
            np.random.seed(seed)
        costs = np.random.uniform(
            low=cost_range[0], high=cost_range[1], size=self.num_facilities)
        # costs *= cost_scale * (1 + cost_variability * np.random.randn(self.num_facilities))
        costs = np.clip(costs, 1, None).tolist()
        return costs

    def objective(self, selected_facilities: List[int], has_param=False):
        """
        Computes the objective value (total profit) for a given set of facilities.
        Args:
            selected_facilities (list): List of facility indices selected.
            has_param (bool): Whether to return additional parameters.
        Returns:
            float: The total profit of the selected facilities.
        """
        super().objective()
        if len(selected_facilities) == 0:
            return 0
        if type(selected_facilities) == set:
            selected_facilities = list(selected_facilities)
        fS = self._objective_mono_part(selected_facilities)
        cost_of_selected = self._cost_function(selected_facilities)
        gS = fS - self.llambda * cost_of_selected
        if has_param:
            return gS, (fS, cost_of_selected)
        else:
            return gS

    def get_equivalent_model(self, budget) -> FacilityLocationKnapsack:
        """
        Returns an equivalent model for the USM-MC problem.
        This is used to compute upper bounds.
        """
        return FacilityLocationKnapsack(
            num_facilities=self.num_facilities,
            num_customers=self.num_customers,
            profits=self.profits,
            costs=self.costs,
            budget=budget
        )

    def get_confined_model(self, A, B):
        """
        A, B specifies a sublattice to remap the original problem instance into a smaller one.
        """
        return FacilityLocationUSMModularCostConfined(self, A, B)


def _as_sorted_unique(arr: SetLike) -> np.ndarray:
    if isinstance(arr, (set, list, tuple, np.ndarray)):
        x = np.array(list(arr), dtype=int)
    else:
        x = np.array([int(arr)], dtype=int)
    return np.array(sorted(set(int(v) for v in x.tolist())), dtype=int)


class FacilityLocationUSMModularCostConfined(FacilityLocationBase):
    """
    View of FacilityLocationUSMModularCost confined to the sublattice [A,B].
    Domain: T  subset  U = B setminus A  (using original indices).
    Objective: (f(A  cup  T) - f(A)) -  lambda  * sum_{i in T} cost[i].
    """

    def __init__(self, base: "FacilityLocationUSMModularCost", A: SetLike, B: SetLike):
        self._parent = base
        self.query_count = base.query_count
        
        self.llambda = float(base.llambda)
        self.num_facilities = base.num_facilities
        self.num_customers = base.num_customers
        self.profits = base.profits
        self.costs = list(base.costs)
        self.debug = getattr(base, "debug", False)
        self._A_set = _as_sorted_unique(A)
        self._B_set = _as_sorted_unique(B)
        full_V = set(range(self.num_facilities))
        if not set(self._A_set.tolist()).issubset(set(self._B_set.tolist())):
            raise ValueError("Require A  subset  B.")
        if not set(self._B_set.tolist()).issubset(full_V):
            raise ValueError(
                "B must be a subset of the original ground set V.")
        self._U_set = np.array(
            sorted(set(self._B_set.tolist()) - set(self._A_set.tolist())),
            dtype=int
        )
        self._fA = self._objective_mono_part(
            self._A_set.tolist()) if self._A_set.size > 0 else 0.0

    def __repr__(self):
        return f"FacilityLocationUSMModularCostConfined(A={self._A_set.tolist()}, B={self._B_set.tolist()})"

    @property
    def ground_set(self) -> np.ndarray:
        """Confined ground set U = B setminus A, expressed in ORIGINAL indices."""
        return self._U_set

    def _cost_function(self, T: SetLike) -> float:
        """Modular cost on the remapped domain: g(T|A) = sum_{i in T} cost[i]."""
        T = _as_sorted_unique(T)
        if T.size == 0:
            return 0.0
        return float(sum(self.costs[int(i)] for i in T.tolist()))

    def objective(self, T: SetLike, has_param: bool = False):
        """
        Remapped objective on [A,B]:
            value(T) = f(A  cup  T) - f(A) -  lambda  * sum_{i in T} cost[i],  for T  subset  U.
        """
        super().objective()
        T = _as_sorted_unique(T)
        if T.size == 0:
            return (0.0, (0.0, 0.0)) if has_param else 0.0
        if not set(T.tolist()).issubset(set(self._U_set.tolist())):
            raise ValueError("Input set contains elements outside U = B\\A.")
        A_union_T = np.concatenate([self._A_set, T]).astype(int)
        f_AU = self._objective_mono_part(A_union_T.tolist())
        f_marg = float(f_AU - self._fA)
        g_marg = self._cost_function(T)
        val = f_marg - self.llambda * g_marg
        if self.debug:
            print(f"[Confined USM-MC] f(A cup T)={f_AU:.6g}, f(A)={self._fA:.6g}, f|A={f_marg:.6g}, "
                  f"cost(T)={g_marg:.6g},  lambda ={self.llambda:.6g} -> {val:.6g}")
        return (val, (f_marg, g_marg)) if has_param else val

    def get_equivalent_model(self, budget: float) -> "FacilityLocationKnapsackConfined":
        """
        Knapsack UB on the confined instance: maximize f(A  cup  T) - f(A) s.t. sum_{i in T} cost[i]  leq  budget, T  subset  U.
        """
        return FacilityLocationKnapsackConfined(self, budget=float(budget))

    def _objective_mono_part(self, selected_facilities: List[int]) -> float:
        return self._parent._objective_mono_part(selected_facilities)


class FacilityLocationKnapsackConfined(BaseModel):
    """
    Knapsack-constrained 'equivalent' model on the sublattice [A,B],
    exposing F(T) = f(A  cup  T) - f(A) over T  subset  U = B setminus A, with sum_{i in T} cost[i]  leq  budget.
    Thin adapter for upper bounds; constants don't affect argmax.
    """

    def __init__(self, parent_confined: "FacilityLocationUSMModularCostConfined", budget: float):
        self._parent = parent_confined
        self.query_count = parent_confined.query_count
        self.budget = float(budget)
        self.costs = list(parent_confined.costs)
        try:
            from application.constraint import KnapsackConstraint
            self.constraint = KnapsackConstraint(self.costs, self.budget)
        except Exception:
            self.constraint = None

    @property
    def ground_set(self) -> np.ndarray:
        return self._parent.ground_set

    def objective(self, S: SetLike) -> float:
        """
        Knapsack equivalent uses the monotone part on the remapped instance:
            F(S) = f(A  cup  S) - f(A),  for S  subset  U.
        (Constraint is handled externally via self.constraint or by reading self.costs/self.budget.)
        """
        super().objective()        
        S = _as_sorted_unique(S)
        if S.size == 0:
            return 0.0
        if not set(S.tolist()).issubset(set(self._parent._U_set.tolist())):
            raise ValueError("Input set contains elements outside U = B\\A.")
        A_union_S = np.concatenate([self._parent._A_set, S]).astype(int)
        f_AS = self._parent._objective_mono_part(A_union_S.tolist())
        return float(f_AS - self._parent._fA)

    def cost(self, S: SetLike) -> float:
        S = _as_sorted_unique(S)
        if S.size == 0:
            return 0.0
        return float(sum(self.costs[int(i)] for i in S.tolist()))
