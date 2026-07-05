from abc import ABC
from typing import List, Set
from copy import deepcopy
import itertools
import math
import random


class BaseModel(ABC):
    """
    USM-UC: Unconstrained Submodular Maximization with Uniform Cost

    A Model has 
    1. either constraint or not
    2. objective function
    3. ground set
    """

    def __init__(self):
        self.llambda = 0.1
        self.query_count = 0
        

    def objective(self):
        self.query_count += 1
        pass
    
    def reset_query_count(self):
        self.query_count = 0

    def marginal_gain(self, single: int, base: List[int]):
        """
        return f(singleton | base) - f(base)
        """
        if len(base) == 0:
            base2 = [single]
        else:
            base = list(base)
            base2 = list(set(base + [single]))
        fS1 = self.objective(base)
        fS2 = self.objective(base2)
        res = fS2 - fS1
        return res

    def density(self, singleton: int, base: List[int]):
        """
        return f(singleton | base) / c(singleton)
        """
        if self.constraint is None:
            raise ValueError("Constraint is not defined.")
        if not self.constraint.is_knapsack_constraint():  # type: ignore
            raise ValueError("Constraint is not knapsack.")
        mg = self.marginal_gain(singleton, base)
        cost = self.constraint.cost_of_singleton(singleton)
        return (mg * 100) / (cost * 100)

    def cutout_marginal_gain(self, singleton: int, base: Set[int]):
        """
        return f(singleton | base - singleton)
        """
        if type(base) is not set:
            base = set(base)
        assert singleton in base
        base2 = deepcopy(base)
        base2.remove(singleton)  # no return value
        fS2, fS1 = self.objective(base), self.objective(base2)
        res = fS2 - fS1
        assert res >= 0., f"f({base}) - f({base2}) = {fS2:.2f} - {fS1:.2f}\n{base - base2}"
        return res

    def cutout_density(self, singleton: int, base: Set[int]):
        return self.cutout_marginal_gain(singleton, base) / self.cost_of_singleton(singleton)

    def comp_total_curvature(self):
        """
        """
        if self.total_curvature is not None:
            return self.total_curvature

        V = self.ground_set
        min_ratio = 1
        for e in self.ground_set:
            nume = self.cutout_marginal_gain(e, V)
            denom = self.objective([e])
            assert denom >= nume
            ratio = nume / (denom + 1e-7)
            min_ratio = min(min_ratio, ratio)
        self.total_curvature = 1 - min_ratio
        return self.total_curvature

    def comp_monotonicity_ratio(self):
        """Compute Monotonicity Ratio."""
        ratio = 1
        for A, B in self.subset_pairs():
            fA, fB = self.objective(A), self.objective(B)
            ratio = min(ratio, fB / (fA + 1e-6))
        return ratio

    def comp_submodularity_ratio(self):
        raise NotImplementedError

    def subset_pairs(self):
        """Generates pairs of subsets (A, B) where A is a subset of B."""
        if self.ground_set is None:
            raise ValueError("Ground set must be defined.")
        all_subsets = list(self.enumerate_all_subsets())
        for B in all_subsets:
            for A in all_subsets:
                if A.issubset(B) and A != B:
                    yield A, B

    def enumerate_all_subsets(self):
        """Generates all subsets of the ground set."""
        if self.ground_set is None:
            raise ValueError("Ground set must be defined.")
        elements = list(self.ground_set)
        for r in range(len(elements) + 1):
            for subset in itertools.combinations(elements, r):
                yield set(subset)

    def comp_optimal_sol(self):
        """Computes the optimal solution by brute force (for small ground sets)."""
        if self.ground_set is None:
            raise ValueError("Ground set must be defined.")
        opt_subset, opt_value = None, float('-inf')
        for subset in self.enumerate_all_subsets():
            val = self.objective(subset)
            if val > opt_value:
                opt_value = val
                opt_subset = subset
        return opt_subset, opt_value

    def check_non_negativity(self, exhaustive: bool = False, num_samples: int = 100) -> bool:
        """Checks if the objective function is non-negative.
           exhaustive=True: Checks all subsets (slow for large ground sets).
           exhaustive=False: Uses random sampling (faster, but less certain).
        """
        if self.ground_set is None:
            raise ValueError("Ground set must be defined.")

        if exhaustive:
            for subset in self.enumerate_all_subsets():
                if self.objective(subset) < 0:
                    return False
            return True
        else:
            for _ in range(num_samples):
                subset = set(random.sample(list(self.ground_set),
                             random.randint(0, len(self.ground_set))))
                if self.objective(subset) < 0:
                    return False
            return True

    def check_monotonicity(self, exhaustive: bool = False, num_samples: int = 100) -> bool:
        """Checks if the objective function is monotone (non-decreasing).
           exhaustive=True: Checks all subset pairs (slow for large ground sets).
           exhaustive=False: Uses random sampling (faster, but less certain).
        """
        if self.ground_set is None:
            raise ValueError("Ground set must be defined.")

        if exhaustive:
            for A, B in self.subset_pairs():
                if self.objective(A) > self.objective(B):
                    return False
            return True
        else:
            for _ in range(num_samples):
                A = set(random.sample(list(self.ground_set),
                        random.randint(0, len(self.ground_set))))
                if len(set(self.ground_set) - A) > 0:  # Check if there are items not in A
                    item = random.choice(list(set(self.ground_set) - A))
                    B = A | {item}
                    if self.objective(A) > self.objective(B):
                        return False
            return True

    def check_submodularity(self, exhaustive: bool = False, num_samples: int = 100) -> bool:
        """Checks if the objective function is submodular.
           exhaustive=True: Checks all subset pairs (slow for large ground sets).
           exhaustive=False: Uses random sampling (faster, but less certain).
        """
        if self.ground_set is None:
            raise ValueError("Ground set must be defined.")

        if exhaustive:
            for A, B in self.subset_pairs():
                for item in self.ground_set - B:
                    if self.marginal_gain(item, A) < self.marginal_gain(item, B):
                        return False
            return True
        else:
            for _ in range(num_samples):
                A = set(random.sample(list(self.ground_set),
                        random.randint(0, len(self.ground_set))))
                B = set(random.sample(list(self.ground_set),
                        random.randint(0, len(self.ground_set))))
                if A.issubset(B):
                    if len(set(self.ground_set) - B) > 0:
                        item = random.choice(list(set(self.ground_set) - B))
                        if self.marginal_gain(item, A) < self.marginal_gain(item, B):
                            return False
            return True

    def comp_optimal_sol(self):
        """
        Compute Optimal Solution. It takes O(2^n) time. 
        Since USM-MC does not have constraint, so every subset is a feasible solution.

        Returns:
        1. an optimal solution as list
        2. the function value of the optimal solution, which is the 1st returned value
        """
        opt, opt_value = None, None
        for subset in self.enumerate_all_subsets():
            f_value = self.objective(subset)
            if opt is None or opt_value < f_value:
                opt, opt_value = subset, f_value
        return opt, opt_value

    def find_upb_llambda(self):
        """
        Compute the upper bound of parameter lambda in USM-UC.
        """
        upb = math.inf
        for subset in self.enumerate_all_subsets():
            size_subset = len(subset)
            if size_subset == 0:
                continue
            _, (f_value, size_subset) = self.objective(
                subset, has_param=True)  # bug
            upb = min(upb, f_value / size_subset)
        return upb


class SetFunctionProperty:
    def __init__(self, is_monotone=True, is_submodular=True, is_nonnegative=True):
        self.is_monotone = is_monotone
        self.is_submodular = is_submodular
        self.is_nonnegative = is_nonnegative

    def is_polymatroid(self):
        return self.is_nonnegative and self.is_submodular and self.is_monotone
