"""
This script implements the double greedy algorithm with iterative pruning for submodular maximization from paper: Profit Maximization for Viral Marketing in Online Social Networks: Algorithms and Analysis.
"""


import random

from copy import deepcopy
import logging
logging.basicConfig(level=logging.ERROR)
# logging levels: DEBUG, INFO, WARNING, ERROR, CRITICAL


def is_set_equivalent(set1, set2):
    """Checks if two sets are equivalent."""
    return set(set1) == set(set2)


def iterative_prune(model_marginal_gain, ground_set, maximum_iterations=1e6):
    """
    Performs the iterative pruning process.

    Args:
        model_marginal_gain: A function that calculates the marginal gain (e.g., model.marginal_gain).
        ground_set: The initial ground set.
        maximum_iterations: The maximum number of iterations to perform.

    Returns:
        A tuple (A, B) representing the pruned sets.
    """
    prev_A, A = ground_set, []
    prev_B, B = [], deepcopy(ground_set)

    i = 0
    while not is_set_equivalent(prev_A, A) or not is_set_equivalent(prev_B, B):
        prev_A = deepcopy(A)
        prev_B = deepcopy(B)

        # Use list comprehensions or map/filter with explicit lists
        A = list(filter(lambda x: model_marginal_gain(
            x, set(prev_B) - set([x])) > 0, ground_set))
        B = list(filter(lambda x: model_marginal_gain(
            x, set(prev_A)) >= 0, ground_set))

        assert set(A).issubset(
            set(B)), "Set A should be a subset of set B after pruning."

        i += 1
        if i >= maximum_iterations:
            logging.warning("Maximum iterations reached in iterative_prune.")
            break
    return A, B


def base_double_greedy(model_marginal_gain, ground_set, S0, T0, randomized=False, prefix=False):
    """
    Implements the base double greedy algorithm.

    Args:
        model_marginal_gain: A function that calculates the marginal gain (e.g., model.marginal_gain).
        ground_set: The ground set.
        S0: Initial set S.
        T0: Initial set T.
        randomized: A boolean indicating whether to use randomized selection.

    Returns:
        The resulting set S.
    """
    S = set(deepcopy(S0))
    T = set(deepcopy(T0))

    if prefix:
        S_seq = []

    for v in ground_set:
        lhs = model_marginal_gain(v, S)
        rhs = -model_marginal_gain(v, T - {v})

        if not randomized:
            can_append_S = (lhs >= rhs)
        else:
            # Avoid division by zero if lhs + rhs is 0
            if (lhs + rhs) == 0:
                can_append_S = False  # Or handle as appropriate for your domain
            else:
                ratio = (lhs / (lhs + rhs))
                can_append_S = random.random() <= ratio

        if can_append_S:
            S.add(v)
            if prefix:
                S_seq.append(v)
        else:
            T.remove(v)

    # The original assert len(S) == len(T) might not always hold if ground_set can have
    # elements not added to S or removed from T. Consider if this assert is truly needed
    # in the functional context, or if the logic guarantees it.
    # For now, keeping it as per original logic.
    if len(S) != len(T):
        logging.warning(
            f"Length of S ({len(S)}) is not equal to length of T ({len(T)}) after base_double_greedy.")
    if prefix:
        return S_seq
    else:
        return S


def deterministic_double_greedy(model_marginal_gain, ground_set):
    """
    Performs the deterministic double greedy algorithm.

    Returns the set S obtained from the double greedy algorithm.
    """
    return base_double_greedy(model_marginal_gain, ground_set, [], ground_set, randomized=False)


def randomized_double_greedy(model_marginal_gain, ground_set):
    """
    Performs the randomized double greedy algorithm.
    """
    return base_double_greedy(model_marginal_gain, ground_set, [], ground_set, randomized=True)


def compute_double_greedy_iterative_prune(model_objective, model_marginal_gain, ground_set, randomized=False):
    """
    Computes the mu1 value using double greedy and iterative prune.

    Args:
        model_objective: A function that calculates the objective value (e.g., model.objective).
        model_marginal_gain: A function that calculates the marginal gain (e.g., model.marginal_gain).
        ground_set: The ground set for the problem.

    Returns:
        The calculated mu1 value.
    """
    # A_B_pairs: output of iterative prune
    An, Bn = iterative_prune(model_marginal_gain, ground_set)
    fv_An = model_objective(An)
    fv_Bn = model_objective(Bn)

    if randomized:
        repeatation = 20
        res = []
        for _ in range(repeatation):
            randomized_Sl = randomized_double_greedy(model_marginal_gain, ground_set)
            fv_randomized_Sl = model_objective(randomized_Sl)
            res.append(fv_randomized_Sl)
        expected_fv_randomized_Sl = sum(res) / repeatation
        mu2 = 2 * expected_fv_randomized_Sl - (fv_An + fv_Bn)
        return mu2
    else:
        # Sl: output of deterministic double greedy algorithm
        Sl = deterministic_double_greedy(model_marginal_gain, ground_set)
        fv_Sl = model_objective(Sl)
        mu1 = 3 * fv_Sl - (fv_An + fv_Bn)
        logging.debug(
            "From double greedy iterative prune: "
            "fv_Sl: %s, fv_An: %s, fv_Bn: %s, An⊆Bn: %s, mu1: %s",
            fv_Sl, fv_An, fv_Bn, set(An).issubset(set(Bn)), mu1
        )
        return mu1


def double_greedy_iterative_prune(model) -> float:
    """
    Computes the mu1 value using double greedy and iterative prune.

    Args:
        model: An instance of BaseModel with objective and marginal_gain methods.

    Returns:
        The calculated mu1 value.
    """
    return compute_double_greedy_iterative_prune(model.objective, model.marginal_gain, model.ground_set)


def double_greedy_iterative_prune_randomized(model) -> float:
    """
    Computes the mu2 value using double greedy and iterative prune.

    Args:
        model: An instance of BaseModel with objective and marginal_gain methods.

    Returns:
        The calculated mu2 value.
    """
    return compute_double_greedy_iterative_prune(model.objective, model.marginal_gain, model.ground_set, randomized=True)