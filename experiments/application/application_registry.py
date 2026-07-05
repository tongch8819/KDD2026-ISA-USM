from application.build_youtube_im import build_default_youtube_model_modular_cost
from application.build_physics_citation_im import build_default_citation_model_modular_cost
from application.build_movielens_fl import build_default_movielens_model_modular_cost
from application.movie_recommendation_covmod import build_default_movie_recommendation_covmod_modular_cost
from application.build_uber_dispatch_fl import build_default_uber_dispatch_fl_modular_cost
from application.build_snap_facebook_revenue import (
    build_default_snap_facebook_revenue_ego_modular_cost,
    build_default_snap_facebook_revenue_musae_modular_cost,
)
from application.build_adult_joint_entropy import build_default_adult_joint_entropy_modular_cost

USM_MODULAR_COST_APPLICATIONS_ALL = {
    "Movie Recommendation (FL)":       build_default_movielens_model_modular_cost,
    "Movie Recommendation (CovMod)":   build_default_movie_recommendation_covmod_modular_cost,
    "Influence Maximization (Youtube)": build_default_youtube_model_modular_cost,
    "Influence Maximization (Physics)": build_default_citation_model_modular_cost,
    "Uber Dispatch (FL)":              build_default_uber_dispatch_fl_modular_cost,
    "Ego Facebook (RM)":               build_default_snap_facebook_revenue_ego_modular_cost,
    "Musae Facebook (RM)":             build_default_snap_facebook_revenue_musae_modular_cost,
    "Feature Selection (Adult Income)": build_default_adult_joint_entropy_modular_cost,
}
