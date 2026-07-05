"""
Monotone Surrogate Method: Sum of Valid Partition Values
"""
import math

from ddupb.dg_plus_ip import iterative_prune_on_model
from ddupb.dg_plus_ip import deterministic_double_greedy_on_model

from typing import Set, List

from typing import Set, List
from itertools import accumulate
import bisect


def instantiation_sum_of_valid_partition_values(smk_model, base_set_T, llambda):
    model = smk_model
    assert model.constraint.is_knapsack_constraint(
    ), "The provided model does not have a knapsack constraint."
    f_T = model.objective(base_set_T)

    base_set = base_set_T
    remaining_set = set(model.ground_set) - set(base_set)
    sorted_element_density_pair = sorted([(x, model.density(
        x, base_set)) for x in remaining_set], key=lambda x: x[1], reverse=True)
    prefix_remainig_V = [x[0] for x in sorted_element_density_pair]
    singleton_cost_list = [model.constraint.costs[x[0]]
                           for x in sorted_element_density_pair]
    cumsum_costs = list(accumulate(singleton_cost_list, initial=None))
    r = bisect.bisect_right(sorted_element_density_pair,
                            -llambda, key=lambda x: -x[1])
    if len(cumsum_costs) == 0:
        optimal_budget = 0.0
    else:
        optimal_budget = cumsum_costs[r] if r < len(cumsum_costs) else cumsum_costs[-1]
    optimal_index = r if r < len(cumsum_costs) else len(cumsum_costs) - 1
    delta_value = 0.
    initial_base_set = list(base_set)
    hat_c_scaler = []
    for i in range(r):
        current_base_set = initial_base_set + prefix_remainig_V[:i]
        marginal_gain_based_on_T_plus_V = model.marginal_gain(
            sorted_element_density_pair[i][0], current_base_set)
        delta_value += marginal_gain_based_on_T_plus_V
        marginal_gain_based_on_T = model.marginal_gain(
            sorted_element_density_pair[i][0], base_set)
        hat_c_scaler.append(marginal_gain_based_on_T_plus_V /
                            marginal_gain_based_on_T if marginal_gain_based_on_T != 0 else 0)

    assert len(hat_c_scaler) == r, "Length of hat_c_scaler should be equal to r."
    current_total_hat_cost = sum(
        [scaler * singleton_cost for scaler, singleton_cost in zip(hat_c_scaler, singleton_cost_list)])

    residual_budget_for_fractional_element = optimal_budget - current_total_hat_cost
    if residual_budget_for_fractional_element > 0 and r < len(sorted_element_density_pair):
        current_base_set = initial_base_set + prefix_remainig_V[:r]
        marginal_gain_based_on_T_plus_V = model.marginal_gain(
            sorted_element_density_pair[r][0], current_base_set)
        marginal_gain_based_on_T = model.marginal_gain(
            sorted_element_density_pair[r][0], base_set)

        hat_c_element_r = marginal_gain_based_on_T_plus_V / \
            marginal_gain_based_on_T if marginal_gain_based_on_T != 0 else float("inf")
        if not math.isinf(hat_c_element_r):
            if hat_c_element_r == 0:
                delta_value += marginal_gain_based_on_T_plus_V
            else:
                delta_value += marginal_gain_based_on_T_plus_V * (residual_budget_for_fractional_element / hat_c_element_r)

    Delta = f_T + delta_value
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
        upb_max, optimal_budget, optimal_index = instantiation_sum_of_valid_partition_values(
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


def msm_vp_without_ip(model):
    return msm_modular_cost(model, candidate_set_collection_type="greedy", iterative_prune_type="false", has_parameters=False)


def msm_vp_with_ip(model):
    return msm_modular_cost(model, candidate_set_collection_type="greedy", iterative_prune_type="true", has_parameters=False)


def msm_vp_stable_interval(model):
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
        tau = min(tau, msm_vp_with_ip(model))
        # tail update
        x = max(l1, l2)
    return tau
