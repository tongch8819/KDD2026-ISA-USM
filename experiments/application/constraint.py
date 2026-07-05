from typing import List, Union
from enum import Enum
from collections.abc import Iterable

class ConstraintType(Enum):
    CARDINALITY = 1
    KNAPSACK = 2


class Constraint:
    """Base class for constraints."""

    def __init__(self, constraint_type: ConstraintType):
        self.constraint_type = constraint_type

    def is_cardinality_constraint(constraint) -> bool:
        """Checks if the given constraint is a cardinality constraint."""
        return constraint.constraint_type == ConstraintType.CARDINALITY

    def is_knapsack_constraint(constraint) -> bool:
        """Checks if the given constraint is a knapsack constraint."""
        return constraint.constraint_type == ConstraintType.KNAPSACK


class CardinalityConstraint(Constraint):
    """Represents a cardinality constraint."""

    def __init__(self, k: int):
        super().__init__(ConstraintType.CARDINALITY)
        self.k = k
        self.size = k
        if k <= 0:
            raise ValueError("Cardinality k must be positive.")

    def is_satisfied(self, subset: set) -> bool:
        return len(subset) <= self.k


class KnapsackConstraint(Constraint):
    """
    Represents a knapsack constraint.
    Properties:
        - costs: List of costs for each item.
        - budget: Total budget for the knapsack.
        - budget_ratio: Ratio of the budget to the total cost of all items.
    """

    def __init__(self, costs: List[float], budget: Union[float, None] = None, budget_ratio: Union[float, None] = None):
        super().__init__(ConstraintType.KNAPSACK)
        self.costs = costs
        # if any(c < 0 for c in costs):
        #     raise ValueError("Costs cannot be negative.")
        if budget is not None and budget_ratio is not None:
            raise ValueError(
                "Either budget or budget_ratio must be provided, not both.")
        if budget is not None:
            self.budget = budget
            self.budget_ratio = budget / \
                sum(costs) if sum(costs) > 0 else 1.0  # Handle empty cost list
        elif budget_ratio is not None:
            if not 0.0 <= budget_ratio <= 1.0:
                raise ValueError(
                    f"Invalid budget ratio: {budget_ratio}. Must be between 0 and 1.")
            self.budget_ratio = budget_ratio
            self.budget = sum(costs) * budget_ratio if sum(costs) > 0 else 0.0
        else:
            raise ValueError("Either budget or budget_ratio must be provided.")


    def cost_function(self, subset) -> float:
        """Computes the cost of a subset. This subset could be an element instead of iterable."""
        if not isinstance(subset, Iterable):
            return self.cost_of_singleton(subset)
        else:
            return self.cost_of_set(subset)

    def cost_of_set(self, subset: set) -> float:
        """Computes the cost of a subset."""
        return sum(self.costs[i] for i in subset)

    def cost_of_singleton(self, singleton: int) -> float:
        """Computes the cost of a singleton."""
        return self.costs[singleton]

    def is_satisfied(self, subset: set) -> bool:
        """Checks if a subset satisfies the knapsack constraint."""
        return self.cost_of_set(subset) <= self.budget

    def show_stat(self):
        """Returns statistics about the knapsack constraint."""
        cmin, cmax = min(self.costs), max(self.costs)
        budget_ratio = self.budget / \
            sum(self.costs) if sum(self.costs) > 0 else 1.0
        info = f"Min cost: {cmin}, Max cost: {cmax}, Budget ratio: {budget_ratio}, Budget: {self.budget}"
        return (cmin, cmax, budget_ratio), info

    def compute_cost_ratio(self) -> float:
        """Computes the cost ratio (max_cost / min_cost)."""
        cmin = min(self.costs)
        cmax = max(self.costs)
        return cmax / cmin if cmin > 0 else float('inf')

    def enforce_cost_ratio_and_budget(self, cost_ratio: float, budget: float):
        raise NotImplementedError(
            "This method is not implemented and not needed")


def construct_knapsack_constraint(
    cost_obj: List[float],
    budget: Union[float, None] = None,
    budget_ratio: Union[float, None] = None
) -> KnapsackConstraint:
    """
    Constructs a KnapsackConstraint based on either a budget or a budget ratio.
    """
    if (budget is None and budget_ratio is None) or (budget is not None and budget_ratio is not None):
        raise ValueError(
            "Exactly one of 'cost' or 'cost_ratio' must be provided.")
    if budget is not None:
        constraint = KnapsackConstraint(
            costs=cost_obj,
            budget=budget
        )
    else:
        constraint = KnapsackConstraint(
            costs=cost_obj,
            budget_ratio=budget_ratio
        )
    return constraint
