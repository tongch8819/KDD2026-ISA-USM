"""
This module implements the Data Dependent Upper Bound for ROI Greedy algorithm from Paper: 
"""
import math
import random

from copy import deepcopy
import logging
logging.basicConfig(level=logging.DEBUG)


def _roi_upper_bound(model, model_mono, S):
    """Applicable for both USM-UC and USM-MC."""
    cV = len(model_mono.ground_set)  # uniform cost = 1
    fV = model_mono.objective(model_mono.ground_set)
    # assert fV > 0, "f(V) must be positive, value {}".format(fV)
    mu = model.objective(S) + model.llambda * cV * math.log(fV + 1e-5) + math.exp(-1)
    return mu


def roi_greedy_uniform_cost(model, cache=False):
    model_mono = model.get_equivalent_model(k=10)
    n = len(model_mono.ground_set)
    remaining_elements = deepcopy(set(model_mono.ground_set))
    S = []
    for _ in range(n):
        optimal_element, max_marginal_gain = None, None
        # for loop is for argmax density, uniform cost implies marginal gain
        for v in remaining_elements:
            if max_marginal_gain is None or model_mono.marginal_gain(v, S) >= max_marginal_gain:
                optimal_element = v
                max_marginal_gain = model_mono.marginal_gain(v, S)
        # here the marginal gain is called on USM model, not monotone model
        if max_marginal_gain is None or optimal_element is None or model.marginal_gain(optimal_element, S) <= 0:
            break
        S.append(optimal_element)
        remaining_elements.remove(optimal_element)
    if cache:
        return S, {"model_mono": model_mono}
    else:
        return S


def roi_greedy_derived_upper_bound_uniform_cost(model):
    S, cache = roi_greedy_uniform_cost(model, cache=True)
    return _roi_upper_bound(model, cache["model_mono"], S)


def roi_greedy_modular_cost(model, cache=False):
    model_mono = model.get_equivalent_model(budget=1.0)
    assert model_mono.constraint.is_knapsack_constraint(
    ), "Model is not a knapsack constraint"
    n = len(model_mono.ground_set)
    remaining_elements = deepcopy(set(model_mono.ground_set))
    S = []
    for _ in range(n):
        optimal_element, max_density = None, None
        # for loop is for argmax density, uniform cost implies marginal gain
        for v in remaining_elements:
            if max_density is None or model_mono.density(v, S) >= max_density:
                optimal_element = v
                max_density = model_mono.density(v, S)

        if max_density is None or optimal_element is None:
            break
        # compute model.density indirectly since api density() requires a knapsack constraint object
        model_density = model.marginal_gain(optimal_element, S) / model._cost_function([optimal_element])
        if model_density <= 0:
            break
        S.append(optimal_element)
        remaining_elements.remove(optimal_element)
    if cache:
        return S, {"model_mono": model_mono}
    else:
        return S


def roi_greedy_derived_upper_bound_modular_cost(model):
    S, cache = roi_greedy_modular_cost(model, cache=True)
    return _roi_upper_bound(model, cache["model_mono"], S)

def baseline_roi(model):
    return roi_greedy_derived_upper_bound_modular_cost(model)


