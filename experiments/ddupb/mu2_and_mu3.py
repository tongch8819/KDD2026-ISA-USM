from ddupb.double_greedy_iterative_prune import iterative_prune
from ddupb.double_greedy_iterative_prune import base_double_greedy, iterative_prune

from typing import Set


def greedy_cardinality(model) -> Set:
    """
    Greedy algorithm for submodular maximization under cardinality constraint
    Inputs:
    - model: application with objective and constraints

    :return: solution with type Set
    """
    assert model.constraint is not None, "Model must have a constraint defined."
    assert model.constraint.is_cardinality_constraint(
    ), "Constraint must be of type 'cardinality'."

    k = model.constraint.size

    # use list to preserve insertion sequence
    sol = []
    remaining_elements = set(model.ground_set)
    assert len(remaining_elements) >= k, "Ground set must have at least k elements: {}, {}".format(
        len(remaining_elements), k)

    for _ in range(k):
        u = max(remaining_elements,
                key=lambda e: model.marginal_gain(e, list(sol)))
        sol.append(u)
        remaining_elements.remove(u)

    return sol


def greedy_knapsack(model) -> Set:
    """
    Greedy algorithm for submodular maximization under knapsack constraint
    Inputs:
    - model: application with objective and constraints

    :return: solution with type Set
    """
    assert model.constraint is not None, "Model must have a constraint defined."
    assert model.constraint.is_knapsack_constraint(
    ), "Constraint must be of type knapsack."

    # use list to preserve insertion sequence
    sol = []
    remaining_elements = set(model.ground_set)

    while len(remaining_elements) > 0:
        u = max(remaining_elements, key=lambda e: model.density(e, list(sol)))
        if model.constraint.cost_function(sol + [u]) <= model.constraint.budget:
            sol.append(u)
        remaining_elements.remove(u)

    return sol


def modular_induced_upper_bound(model, version=1, prefix="greedy_cardinality"):
    """
    Inputs
    - model: problem instance
    - version: which version of modular upper bound it uses

    """
    if prefix == "greedy_cardinality":
        model_equivalent = model.get_equivalent_model(
            k=max(10, len(model.ground_set) // 2))
        solution_sequence = greedy_cardinality(model_equivalent)
    elif prefix == "greedy_knapsack":
        total_cost = sum(model.costs)
        # actually, the setting of the budget does not matter
        model_equivalent = model.get_equivalent_model(total_cost * 0.5)
        solution_sequence = greedy_knapsack(model_equivalent)
    elif prefix == "double_greedy":
        A, B = iterative_prune(model.marginal_gain, model.ground_set)
        solution_sequence = base_double_greedy(model.marginal_gain, list(
            set(B) - set(A)), A, B, randomized=False, prefix=True)
    tau = float("inf")
    threshold = 20
    for i in range(len(solution_sequence)):
        base_set = solution_sequence[:i + 1]
        upb = modular_induced_upper_bound_with_base_set(
            model, base_set, version)
        tau = min(upb, tau)
        if i >= threshold:
            break
    return tau


def modular_induced_upper_bound_with_base_set(model, base_set, version=1):
    """
    - model: USM-UC model
    - base_set: arbitrary set X
    """
    X = set(base_set)
    phi_X = model.objective(X)
    A_star, B_star = iterative_prune(model.marginal_gain, model.ground_set)
    if version == 1:
        m_X_empty_set = phi_X - \
            sum([model.marginal_gain(x, set(B_star) - set([x])) for x in X])

        def modular_component(x): return model.marginal_gain(
            x, set(B_star) - set([x])) if x in X else model.marginal_gain(x, X)
    elif version == 2:
        m_X_empty_set = phi_X - \
            sum([model.marginal_gain(x, set(X) - set([x])) for x in X])

        def modular_component(x): return model.marginal_gain(
            x, set(X) - set([x])) if x in X else model.marginal_gain(x, A_star)
    else:
        raise ValueError("Invalid version")
    mu_X = m_X_empty_set + sum(max(0, modular_component(x)) for x in B_star)
    return mu_X


def baseline_mu2(model):
    return modular_induced_upper_bound(model, version=1, prefix="double_greedy")


def baseline_mu3(model):
    return modular_induced_upper_bound(model, version=2, prefix="double_greedy")
