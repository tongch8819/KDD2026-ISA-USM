"""
Monotone Surrogate Method: Sum of Marginal Gains
"""
from application.base_model import BaseModel
from ddupb.dg_plus_ip import iterative_prune_on_model
from ddupb.dg_plus_ip import deterministic_double_greedy_on_model

from typing import Set, List
from itertools import accumulate
import bisect


def instantiation_sum_of_marginal_gains(model: BaseModel, base_set: Set[int], llambda: float, branching_params=None) -> float:
    if len(model.ground_set) == 0:
        return 0., 0., 0
    remaining_set = set(model.ground_set) - set(base_set)

    assert model.constraint.is_knapsack_constraint(), "Constraint should be knapsack."

    sorted_element_density_pair = sorted([(x, model.density(
        x, base_set)) for x in remaining_set], key=lambda x: x[1], reverse=True)
    cumsum_costs = list(accumulate([model.constraint.costs[x]
                        for x, _ in sorted_element_density_pair], initial=None))

    r = bisect.bisect_right(
        sorted_element_density_pair, -llambda, key=lambda x: -x[1])
    optimal_budget = cumsum_costs[r] if r < len(
        cumsum_costs) else cumsum_costs[-1]
    optimal_index = r if r < len(cumsum_costs) else len(cumsum_costs) - 1
    if branching_params is not None:
        gA = branching_params.get("gA", 0.)
        gB = branching_params.get("gB", 0.)
        if optimal_budget <= gA:
            optimal_budget = gA
            optimal_index = bisect.bisect_right(cumsum_costs, gA)
        elif optimal_budget >= gB:
            optimal_budget = gB
            optimal_index = bisect.bisect_right(cumsum_costs, gB)

    delta = 0.
    current_total_budget = 0.
    for i in range(r):
        delta += model.marginal_gain(
            sorted_element_density_pair[i][0], base_set)
        current_total_budget += model.constraint.costs[sorted_element_density_pair[i][0]]
    residual_budget_for_fractional_element = optimal_budget - current_total_budget
    if residual_budget_for_fractional_element > 0 and r < len(sorted_element_density_pair):
        delta += model.marginal_gain(sorted_element_density_pair[r][0], base_set) * \
            (residual_budget_for_fractional_element /
             model.constraint.costs[sorted_element_density_pair[r][0]])

    fS = model.objective(base_set)
    Delta = fS + delta

    return Delta - llambda * optimal_budget, optimal_budget, optimal_index


def msm_modular_cost(model, candidate_set_collection_type, iterative_prune_type, has_parameters=False):
    """
    - candidate_set_collection_type: empty, greedy
    - iterative_prune_type: true, false
    - surrogate_upper_bound_type: revisit, instance_specific
    """
    total_cost = sum(model.costs)
    constrained_budget = total_cost / 2
    A, B = iterative_prune_on_model(model)

    if iterative_prune_type == "true":
        A, B = iterative_prune_on_model(model)
        residual_model = model.get_confined_model(A, B)
        model_equivalent = residual_model.get_equivalent_model(
            constrained_budget)
    else:
        model_equivalent = model.get_equivalent_model(constrained_budget)
        residual_model = model

    if candidate_set_collection_type == "empty":
        candidate_set_collection = [set()]
    elif candidate_set_collection_type == "greedy":
        if iterative_prune_type == "true":
            candidate_set_collection = greedy_knapsack_on_usm_model(
                residual_model)
        else:
            candidate_set_collection = greedy_knapsack_on_usm_model(model)
    else:
        raise NotImplementedError

    corresponding_optimal_budget, corresponding_optimal_index = None, None
    for base_set in candidate_set_collection:
        tau = float("inf")
        upb_max, optimal_budget, optimal_index = instantiation_sum_of_marginal_gains(
            model_equivalent, base_set, llambda=model.llambda)
        if tau > upb_max:
            tau, corresponding_optimal_budget, corresponding_optimal_index = upb_max, optimal_budget, optimal_index

    if iterative_prune_type == "true":
        augmented_tau = tau + model.objective(A)
    else:
        augmented_tau = tau

    if not has_parameters:
        return augmented_tau
    else:
        cache = {
            "upb_on_residual_problem": tau,
            "optimal_value_of_g": corresponding_optimal_budget,
            "optimal_index_of_g": corresponding_optimal_index,
            "A": A if iterative_prune_type == "true" else None,
            "B": B if iterative_prune_type == "true" else None,
            "approximate_value_residual_problem": residual_model.objective(deterministic_double_greedy_on_model(residual_model)) if iterative_prune_type == "true" else None,
            "candidate_set_collection": candidate_set_collection
        }
        return augmented_tau, cache


def greedy_knapsack_on_usm_model(model_usm, is_full=False) -> List[Set[int]]:
    """
    Greedy algorithm for submodular maximization under knapsack constraint
    Inputs:
    - model: application with objective and constraints

    :return: solution with type Set
    """
    model = model_usm.get_equivalent_model(budget=0)

    assert model.constraint is not None, "Model must have a constraint defined."
    assert model.constraint.is_knapsack_constraint(
    ), "Constraint must be of type knapsack."

    sol = []
    remaining_elements = set(model.ground_set)
    candidate_set_collection = [set(sol)]

    while len(remaining_elements) > 0:
        u = max(remaining_elements, key=lambda e: model.density(e, list(sol)))
        if model.constraint.cost_function(sol + [u]) <= model.constraint.budget:
            sol.append(u)
            candidate_set_collection.append(set(sol))
        remaining_elements.remove(u)
        if not is_full:
            if len(remaining_elements) <= len(model.ground_set) // 2:
                break
    return candidate_set_collection


def msm_mg_without_ip(model):
    return msm_modular_cost(model, candidate_set_collection_type="greedy", iterative_prune_type="false", has_parameters=False)


def msm_mg_with_ip(model):
    return msm_modular_cost(model, candidate_set_collection_type="greedy", iterative_prune_type="true", has_parameters=False)


def msm_mg_stable_interval(model):
    x = model.llambda 
    tau = float("inf")

    def density_func(e, base_set): return (model._objective_mono_part(set(base_set) | {
        e}) - model._objective_mono_part(set(base_set))) / model._cost_function([e])
    while x > 0:
        model.llambda = x
        A, B = iterative_prune_on_model(model)
        A, B = set(A), set(B)
        r1, r2 = float("inf"), float("inf")
        l1, l2 = float("-inf"), float("-inf")
        for e in model.ground_set:
            if e in A:
                r1 = min(r1, density_func(e, B - {e}))
            else:
                l1 = max(l1, density_func(e, B - {e}))
            if e in B - A:
                r2 = min(r2, density_func(e, A))
            if e not in B:
                l2 = max(l2, density_func(e, A))
        x_plus = min(r1, r2)
        model.llambda = x_plus
        tau = min(tau, msm_mg_with_ip(model))
        # tail update
        x = max(l1, l2)
    return tau
