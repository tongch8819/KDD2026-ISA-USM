from application.base_model import BaseModel
from application.constraint import CardinalityConstraint, KnapsackConstraint
from typing import List, Iterable, Optional, Tuple, Set, Union
import numpy as np


class InfluenceMaximizationBase(BaseModel):
    """
    Influence maximization under the one-hop coverage model.
    Objective (monotone submodular): f(S) = |N_G(S)| where N_G(S) is the union
    of open neighborhoods of S in graph G (i.e., neighbors, excluding S).
    """

    def __init__(
        self,
        num_nodes: int,
        adjacency: Optional[np.ndarray] = None,
        directed: bool = False,
        include_self: bool = False,
        debug: bool = False,
        generator: str = "sbm",
        sbm_num_communities: int = 50,
        sbm_p_intra: float = 0.05,
        sbm_p_inter: float = 0.001,
        er_p: float = 0.01,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.num_nodes = int(num_nodes)
        self.directed = directed
        self.include_self = include_self
        self.debug = debug
        if adjacency is None:
            if generator == "sbm":
                adjacency = self._generate_sbm_graph(
                    self.num_nodes,
                    sbm_num_communities,
                    sbm_p_intra,
                    sbm_p_inter,
                    directed=directed,
                    seed=seed,
                )
            else:
                adjacency = self._generate_er_graph(
                    self.num_nodes, er_p, directed=directed, seed=seed
                )
        assert adjacency.shape == (
            self.num_nodes, self.num_nodes), "Adjacency shape mismatch."
        self.adj = adjacency.astype(bool)
        np.fill_diagonal(self.adj, False)

    def __repr__(self):
        return "Influence Maximization (Coverage)"

    @property
    def ground_set(self):
        return np.arange(self.num_nodes)

    def _objective_mono_part(self, selected_nodes: List[int]) -> float:
        """
        Coverage value |N_G(S)| with optional inclusion of seeds.
        """
        if not isinstance(selected_nodes, Iterable):
            selected_nodes = [selected_nodes]
        selected_nodes = list(selected_nodes)
        if len(selected_nodes) == 0:
            return 0.0
        cov = np.any(self.adj[selected_nodes, :], axis=0)
        if self.include_self:
            cov[selected_nodes] = True
        fS = int(np.sum(cov))
        if self.debug:
            print(f"f(S)=|N_G(S)|: {fS}  |S|={len(selected_nodes)}")
        return float(fS)

    def _generate_er_graph(self, n: int, p: float, directed: bool, seed: Optional[int]):
        rng = np.random.default_rng(seed)
        A = rng.random((n, n)) < p
        if not directed:
            A = np.triu(A, 1)
            A = A | A.T
        np.fill_diagonal(A, False)
        return A

    def _generate_sbm_graph(
        self,
        n: int,
        num_comms: int,
        p_intra: float,
        p_inter: float,
        directed: bool,
        seed: Optional[int],
    ):
        """
        Simple stochastic block model to mimic '50 large communities' setups.
        """
        rng = np.random.default_rng(seed)
        sizes = np.full(num_comms, n // num_comms, dtype=int)
        sizes[: n - sizes.sum()] += 1
        idx = np.concatenate([[0], np.cumsum(sizes)])
        A = np.zeros((n, n), dtype=bool)
        for c in range(num_comms):
            a, b = idx[c], idx[c + 1]
            block = rng.random((b - a, b - a)) < p_intra
            if not directed:
                block = np.triu(block, 1)
                block = block | block.T
            np.fill_diagonal(block, False)
            A[a:b, a:b] = block
        for c1 in range(num_comms):
            for c2 in range(c1 + 1, num_comms) if not directed else range(num_comms):
                a1, b1 = idx[c1], idx[c1 + 1]
                a2, b2 = idx[c2], idx[c2 + 1]
                block = rng.random((b1 - a1, b2 - a2)) < p_inter
                A[a1:b1, a2:b2] = A[a1:b1, a2:b2] | block
                if not directed:
                    A[a2:b2, a1:b1] = A[a2:b2, a1:b1] | block.T
        np.fill_diagonal(A, False)
        return A


class InfluenceMaximizationKnapsack(InfluenceMaximizationBase):
    """
    Maximize f(S)=|N_G(S)| subject to sum_i w_i <= budget.
    Used as the constrained counterpart for MSM-based upper bounds.
    """

    def __init__(
        self,
        num_nodes: int,
        adjacency: Optional[np.ndarray] = None,
        costs: Optional[Iterable[float]] = None,
        budget: float = 1.0,
        **kwargs,
    ):
        super().__init__(num_nodes, adjacency, **kwargs)
        self.costs = np.asarray(list(costs) if costs is not None else np.ones(
            self.num_nodes), dtype=float).tolist()
        assert len(self.costs) == self.num_nodes
        self.budget = float(budget)
        self.constraint = KnapsackConstraint(self.costs, budget=self.budget)

    def _cost_function(self, selected_nodes: Iterable[int]) -> float:
        S = list(selected_nodes if isinstance(
            selected_nodes, Iterable) else [selected_nodes])
        return float(sum(self.costs[i] for i in S))

    def objective(self, selected_nodes: List[int], has_param: bool = False):
        super().objective()
        S = list(selected_nodes if isinstance(
            selected_nodes, Iterable) else [selected_nodes])
        fS = self._objective_mono_part(S)
        return fS


class InfluenceMaximizationUSMModularCost(InfluenceMaximizationBase):
    def __init__(
        self,
        num_nodes: int,
        adjacency: Optional[np.ndarray] = None,
        llambda: float = 0.1,
        costs: Optional[Iterable[float]] = None,
        cost_range: Tuple[float, float] = (1.0, 5.0),
        cost_scale: float = 1.0,
        cost_variability: float = 0.25,
        seed: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(num_nodes, adjacency, **kwargs)
        self.llambda = float(llambda)
        if costs is None:
            if seed is not None:
                np.random.seed(seed)
            w = np.random.uniform(
                low=cost_range[0], high=cost_range[1], size=self.num_nodes)
            # w *= cost_scale * (1.0 + cost_variability * np.random.randn(self.num_nodes))
            w = np.clip(w, 1e-6, None)
            self.costs = w.tolist()
        else:
            self.costs = np.asarray(list(costs), dtype=float).tolist()
            assert len(self.costs) == self.num_nodes

    def _cost_function(self, selected_nodes: Iterable[int]) -> float:
        S = list(selected_nodes if isinstance(
            selected_nodes, Iterable) else [selected_nodes])
        return float(sum(self.costs[i] for i in S))

    def objective(self, selected_nodes: List[int], has_param: bool = False):
        super().objective()
        S = list(selected_nodes if isinstance(
            selected_nodes, Iterable) else [selected_nodes])
        if len(S) == 0:
            return 0.0 if not has_param else (0.0, (0.0, 0.0))
        fS = self._objective_mono_part(S)
        cS = self._cost_function(S)
        val = fS - self.llambda * cS
        return (val, (fS, cS)) if has_param else val

    def get_equivalent_model(self, budget: float) -> InfluenceMaximizationKnapsack:
        """
        Constrained counterpart for MSM UBs: maximize f(S) s.t. sum_i w_i  leq  budget.
        """
        return InfluenceMaximizationKnapsack(
            num_nodes=self.num_nodes,
            adjacency=self.adj.copy(),
            costs=self.costs,
            budget=float(budget),
            directed=self.directed,
            include_self=self.include_self,
            debug=self.debug,
        )

    def get_confined_model(self, A: Iterable[int], B: Iterable[int]):
        """
        """
        return InfluenceMaximizationUSMModularCostConfined(self, A, B)


class InfluenceMaximizationUSMModularCostConfined(BaseModel):
    """
    View of InfluenceMaximizationUSMModularCost confined to the sublattice A  subset  S  subset  B.
    Domain: local indices 0..|U|-1 where U = B setminus A (mapped to ORIGINAL nodes via local2global).
    Objective: (f(A  cup  T) - f(A)) -  lambda  * sum_{i in T} cost[global(i)].
    """

    def __init__(
        self,
        parent: "InfluenceMaximizationUSMModularCost",
        A: Iterable[int],
        B: Iterable[int],
    ):
        super().__init__()
        base = parent
        self._parent = base
        self.query_count = base.query_count
        
        self.llambda = float(base.llambda)
        self.costs = list(base.costs)
        self.parent = parent
        self.A_global: Set[int] = set(A)
        self.B_global: Set[int] = set(B)
        assert self.A_global.issubset(self.B_global), "Require A  subset  B."
        V_prime = sorted(self.B_global.difference(self.A_global))
        self.local2global = np.array(V_prime, dtype=int)
        self.global2local = {g: i for i, g in enumerate(self.local2global)}
        self.costs_local = [self.parent.costs[g] for g in self.local2global]
        self._fA = self.parent._objective_mono_part(
            list(self.A_global)) if len(self.A_global) else 0.0
        self.debug = getattr(self.parent, "debug", False)

    def __repr__(self):
        return "Influence Maximization (USM-MC, confined)"

    @property
    def ground_set(self):
        return np.arange(len(self.local2global))

    def _cost_function(self, selected_local: Iterable[int]) -> float:
        if not isinstance(selected_local, Iterable):
            selected_local = [selected_local]
        S = list(selected_local)
        if len(S) == 0:
            return 0.0
        return float(sum(self.costs_local[i] for i in S))

    def objective(self, selected_local: Iterable[int], has_param: bool = False):
        """
        value(T) = f(A  cup  T) - f(A) -  lambda  * sum_{i in T} cost[global(i)],  for T  subset  U (LOCAL indices).
        """
        super().objective()
        if not isinstance(selected_local, Iterable):
            selected_local = [selected_local]
        T_local = list(selected_local)
        if len(T_local) == 0:
            return (0.0, (0.0, 0.0)) if has_param else 0.0
        T_global = set(self.local2global[T_local])
        A_union_T = list(self.A_global.union(T_global))
        f_AU = self.parent._objective_mono_part(A_union_T)
        f_marg = float(f_AU - self._fA)
        c_T = self._cost_function(T_local)
        val = f_marg - self.parent.llambda * c_T
        if self.debug:
            print(f"[Confined USM-MC | IM] f(A cup T)={f_AU:.6g}, f(A)={self._fA:.6g}, "
                  f" delta f={f_marg:.6g}, cost(T)={c_T:.6g},  lambda ={self.parent.llambda:.6g} -> {val:.6g}")
        return (val, (f_marg, c_T)) if has_param else val

    def get_equivalent_model(self, budget: float) -> "InfluenceMaximizationKnapsackConfined":
        """
        Knapsack UB on the confined instance:
        maximize f(A  cup  T) - f(A)  s.t. sum_{i in T} cost[global(i)]  leq  budget, T  subset  U (LOCAL indices).
        """
        return InfluenceMaximizationKnapsackConfined(self, budget=float(budget))


class InfluenceMaximizationKnapsackConfined(BaseModel):
    """
    Knapsack-constrained 'equivalent' model on the sublattice A  subset  S  subset  B.
    Domain: local indices 0..|U|-1 where U = B setminus A (mapped via parent.local2global).
    Objective: F(T) = f(A  cup  T) - f(A), with sum_{i in T} cost[global(i)]  leq  budget.
    Thin adapter for upper bounds; constants don't affect argmax.
    """

    def __init__(
        self,
        parent_confined: "InfluenceMaximizationUSMModularCostConfined",
        budget: float,
    ):
        self._parent = parent_confined
        self.query_count = parent_confined.query_count
        
        self.budget = float(budget)
        self.costs_local = list(parent_confined.costs_local)
        self.constraint = KnapsackConstraint(
            self.costs_local, budget=self.budget)
        self.debug = getattr(parent_confined, "debug", False)

    def __repr__(self):
        return "Influence Maximization (Knapsack, confined)"

    @property
    def ground_set(self):
        return np.arange(len(self.costs_local))

    def objective(self, selected_local: Iterable[int], has_param: bool = False):
        """
        F(T) = f(A  cup  T) - f(A), evaluated via the parent's monotone part.
        Constraint is enforced externally (via self.constraint or caller).
        """
        super().objective()
        if not isinstance(selected_local, Iterable):
            selected_local = [selected_local]
        T_local = list(selected_local)
        if len(T_local) == 0:
            return 0.0
        T_global = set(self._parent.local2global[T_local])
        A_union_T = list(self._parent.A_global.union(T_global))
        f_AU = self._parent.parent._objective_mono_part(A_union_T)
        return float(f_AU - self._parent._fA)

    def cost(self, selected_local: Iterable[int]) -> float:
        if not isinstance(selected_local, Iterable):
            selected_local = [selected_local]
        S = list(selected_local)
        if len(S) == 0:
            return 0.0
        return float(sum(self.costs_local[i] for i in S))
