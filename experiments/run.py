import json
import os

from application.application_registry import USM_MODULAR_COST_APPLICATIONS_ALL
from ddupb.dg_plus_ip import baseline_dg_plus_ip
from ddupb.roi import baseline_roi
from ddupb.mu2_and_mu3 import baseline_mu2
from ddupb.mu2_and_mu3 import baseline_mu3
from ddupb.msm_mg import msm_mg_without_ip, msm_mg_with_ip, msm_mg_stable_interval
from ddupb.msm_vp import msm_vp_without_ip, msm_vp_with_ip, msm_vp_stable_interval
from ddupb.dg_plus_ip import deterministic_double_greedy
import numpy as np
import datetime


baseline_functions = {
    "monotone_surrogate_revisit_without_ip": msm_mg_without_ip,
    "monotone_surrogate_revisit": msm_mg_with_ip,
    "monotone_surrogate_revisit_stable_interval": msm_mg_stable_interval,

    "monotone_surrogate_instance_specific_without_ip": msm_vp_without_ip,
    "monotone_surrogate_instance_specific": msm_vp_with_ip,
    "monotone_surrogate_instance_specific_stable_interval": msm_vp_stable_interval,

    "double_greedy_iterative_prune": baseline_dg_plus_ip,
    "modular_induced_upper_bound_v1_best": baseline_mu2,
    "modular_induced_upper_bound_v2_best":  baseline_mu3,
    "roi_greedy_best": baseline_roi,
}

output_dir = "result/output"
if os.path.exists(output_dir):
    print(f"Output directory '{output_dir}' already exists. Please remove it before running the experiments.")
    exit(1)
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

app_name_2_folder_name = {
    "Movie Recommendation (FL)":        "movie_recommendation_fl",
    "Movie Recommendation (CovMod)":    "movie_recommendation_covmod",
    "Influence Maximization (Youtube)": "influence_maximization_youtube",
    "Influence Maximization (Physics)": "influence_maximization_physics",
    "Uber Dispatch (FL)":               "uber_dispatch_fl",
    "Ego Facebook (RM)":                "ego_facebook_rm",
    "Musae Facebook (RM)":              "musae_facebook_rm",
    "Feature Selection (Adult Income)": "feature_selection_adult_income",
}

approximate_function = deterministic_double_greedy


def main():
    for app_name, build_model_func in USM_MODULAR_COST_APPLICATIONS_ALL.items():
        print(f"Running experiments for application: {app_name}")
        model = build_model_func()
        app_folder = f"{output_dir}/{app_name_2_folder_name[app_name]}"
        if not os.path.exists(app_folder):
            os.makedirs(app_folder)

        for baseline_name, baseline_func in baseline_functions.items():
            baseline_json_data = {
                "application": app_name,
                "method": baseline_name,
                "data": [],
                "query_count" : 0,
                "running_time": 0.0
            }
            for llambda in np.linspace(0.1, 1.0, 10):
                approximate_solution_S = approximate_function(model.marginal_gain, model.ground_set)
                approximate_value = model.objective(approximate_solution_S)

                model.llambda = llambda
                model.reset_query_count()
                start_time = datetime.datetime.now()
                upper_bound = baseline_func(model)
                end_time = datetime.datetime.now()
                
                running_time = (end_time - start_time).total_seconds()
                approx_ratio = approximate_value / upper_bound if upper_bound > 0 else 0.0

                baseline_json_data["data"].append({
                    "lambda": llambda,
                    "upper_bound": upper_bound,
                    "approx_ratio": approx_ratio,
                    "query_count" : model.query_count,
                    "running_time": running_time
                })
            with open(f"{app_folder}/{baseline_name}.json", "w") as f:
                json.dump(baseline_json_data, f)


if __name__ == "__main__":
    main()
