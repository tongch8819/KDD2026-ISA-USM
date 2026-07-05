from application.build_adult_joint_entropy import build_adult_joint_entropy, ADULT_DATASET_PATH
from application.build_youtube_im import build_influence_model_from_snap, COMMUNITY_FILE_PATH, EDGE_FILE_PATH
from application.build_uber_dispatch_fl import build_uber_dispatch_fl, UBER_DATA_PATH
from application.build_snap_facebook_revenue import build_snap_facebook_revenue, EGOFACEBOOK_PATH, MUSAEFACEBOOK_PATH
from application.build_movielens_fl import build_facility_location_from_movielens, RATING_PATH
from application.movie_recommendation_covmod import build_movielens_rec_covmod
from application.build_physics_citation_im import build_citation_model_from_snap, GRAPH_PATH


def check_youtube():
    model, local2orig, A = build_influence_model_from_snap(
        cmty_file=COMMUNITY_FILE_PATH,
        edge_file=EDGE_FILE_PATH,
        sample_n=1500,
        topK=50,
        rng_seed=7,
        directed=False,
        include_self=False,
        llambda=0.1,
        return_mapping=True,
        return_adjacency=True,
        model_type="usm_mc",
    )

    # print("Sampled nodes:", len(local2orig))
    # print("Edges in induced graph:", int(
    #     A.sum() // (1 if model.directed else 2)))

    # print("Objective([0,1,2,3,4]) =", model.objective([0, 1, 2, 3, 4]))
    print("Influence Maximization (YouTube) ")
    print("|V|=", len(model.ground_set))


# Influence Maximization (YouTube) 
# Influence Maximization (Physics) 
# Movie Recommendation (CovMod)    
# Movie Recommendation (FL)        
# Ego Facebook (RM)                
# Musae Facebook (RM)              
# Uber Dispatch (FL)               
# Feature Selection (Adult Income) 

def check_physics():
    model, local2orig, Acov = build_citation_model_from_snap(
        edge_file=GRAPH_PATH,
        sample_n=5000,
        sampling="topk_in",
        coverage_mode="cited_by",
        llambda=0.1,
        include_self=False,
        rng_seed=7,
        return_mapping=True,
        return_adjacency=True,
        model_type="usm_mc"
    )

    # print("Subgraph nodes:", len(local2orig))
    # print("Objective([0,1,2,3,4]) =", model.objective([0, 1, 2, 3, 4]))
    # print("Ground set size:", len(model.ground_set))
    # num_edges = Acov.sum()
    # print("Number of edges:", num_edges)
    print("Influence Maximization (Physics) ")
    print("|V|=", len(model.ground_set))


def check_movie_covmod():
    model, mov_map, usr_map, B_like, q_quality = build_movielens_rec_covmod(
        ratings_path=RATING_PATH,
        like_threshold=4.0,
        bayes_m0=20.0,
        min_user_ratings=5,
        min_movie_ratings=5,
        max_users=500,
        max_movies=1349,
        w_cov=1.0,
        w_qual=0.05,
        model_type="usm_mc",
        llambda=0.05,
        k=None,
        return_mapping=True,
        return_matrices=True
    )

    # print("Facilities (movies):", len(mov_map))
    # print("Customers (users):  ", len(usr_map))
    # print("Objective([0,1,2,3,4]) =", model.objective([0, 1, 2, 3, 4]))
    print("Movie Recommendation (CovMod) ")
    print("|V|=", len(model.ground_set))


def check_movie_fl():
    model, mov_local2orig, usr_local2orig, P = build_facility_location_from_movielens(
        ratings_path=RATING_PATH,
        min_user_ratings=5,
        min_movie_ratings=5,
        max_users=500,
        max_movies=1349,
        prioritize_users=True,
        normalize="raw",
        binarize_at=None,
        model_type="usm_mc",
        k=None,
        llambda=0.05,
        return_mapping=True,
        return_profits=True
    )

    # print("Movies (facilities):", len(mov_local2orig))
    # print("Users (customers):  ", len(usr_local2orig))
    # print("Objective of first 5 movies:", model.objective([0, 1, 2, 3, 4]))
    print("Movie Recommendation (FL) ")
    print("|V|=", len(model.ground_set))


def check_facebook_ego():
    model, W, A, map_ids = build_snap_facebook_revenue(
        dataset="ego", path=EGOFACEBOOK_PATH,
        model_type="usm_mc", k=25, alpha=0.9, weight_mode="uniform",
        node_sampler="rw", node_param=5000,
        edge_cap=50
    )
    # print("Size of ground set:", len(model.ground_set))
    # print("(Ego Facebook) Objective of first 5 elements:",
    #       model.objective([0, 1, 2, 3, 4]))
    print("Ego Facebook (RM) ")
    print("|V|=", len(model.ground_set))


def check_facebook_musae():
    model, W, A, map_ids = build_snap_facebook_revenue(
        dataset="musae", path=MUSAEFACEBOOK_PATH,
        model_type="usm_mc", k=50, alpha=0.9, weight_mode="ones",
        node_sampler="rw", node_param=5000,
        edge_cap=50
    )

    # print("Size of ground set:", len(model.ground_set))
    # print("(Musae Facebook) Objective of first 5 elements:",
    #       model.objective([0, 1, 2, 3, 4]))
    print("Musae Facebook (RM) ")
    print("|V|=", len(model.ground_set))


def check_uber_dispatch():
    model, sites, hoods, w, P = build_uber_dispatch_fl(
        csv_path=UBER_DATA_PATH,
        n_neighborhoods=1000,
        n_sites=None,
        seed=7,
        profit_mode="coverage",
        radius_km=0.8,
        model_type="usm_mc",
        k=25,
        return_artifacts=True
    )
    # print("Facilities (sites):", P.shape[0],
    #       " | Customers (hoods):", P.shape[1])
    # print("Objective of first 5 sites:", model.objective([0, 1, 2, 3, 4]))
    print("Uber Dispatch (FL)   ")
    print("|V|=", len(model.ground_set))


def check_feature_selection():
    model, X_bin, y, names = build_adult_joint_entropy(
        csv_path=ADULT_DATASET_PATH,
        numeric_bins=5,
        min_category_count=50,
        target_dim=109,
        model_type="usm_mc",
        k=15,
        return_artifacts=True
    )

    # print("Samples:", X_bin.shape[0], "| Binary features:", X_bin.shape[1])
    # print("Objective of first 5 features:", model.objective([0, 1, 2, 3, 4]))
    # print(len(model.ground_set))
    print("Feature Selection (Adult Income)  ")
    print("|V|=", len(model.ground_set))


def main():
    check_youtube()
    check_physics()
    check_movie_covmod()
    check_movie_fl()
    check_facebook_ego()
    check_facebook_musae()
    check_uber_dispatch()
    check_feature_selection()

if __name__ == "__main__":
    main()