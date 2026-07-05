from application.facility_location_model import FacilityLocationUSMModularCost
import os
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional, Iterable
RATING_PATH = os.path.join(os.path.dirname(
    __file__), "ml-latest-small", "ratings.csv")


def _load_movielens_ratings(path: str) -> pd.DataFrame:
    """
    Load MovieLens ratings from either ML-100k (u.data) or CSV (ratings.csv).
    Returns a DataFrame with columns: user, movie, rating (0-indexed ids).
    """
    fname = os.path.basename(path).lower()
    if fname.endswith(".csv"):
        df = pd.read_csv(path)
        uid_map = {u: i for i, u in enumerate(sorted(df["userId"].unique()))}
        mid_map = {m: i for i, m in enumerate(sorted(df["movieId"].unique()))}
        df = pd.DataFrame({
            "user": df["userId"].map(uid_map).astype(int),
            "movie": df["movieId"].map(mid_map).astype(int),
            "rating": df["rating"].astype(float),
        })
        return df
    else:
        df = pd.read_csv(path, sep="\t", names=[
                         "user", "movie", "rating", "ts"], engine="python")
        df["user"] = df["user"].astype(int) - 1
        df["movie"] = df["movie"].astype(int) - 1
        df["rating"] = df["rating"].astype(float)
        df = df[["user", "movie", "rating"]]
        return df


def _filter_by_min_counts(
    df: pd.DataFrame,
    min_user_ratings: int = 5,
    min_movie_ratings: int = 5,
    max_passes: int = 5,
) -> pd.DataFrame:
    """
    Iteratively filter users/movies with too few ratings.
    """
    cur = df.copy()
    for _ in range(max_passes):
        u_counts = cur.groupby("user")["movie"].count()
        m_counts = cur.groupby("movie")["user"].count()
        keep_users = set(u_counts[u_counts >= min_user_ratings].index.tolist())
        keep_movies = set(
            m_counts[m_counts >= min_movie_ratings].index.tolist())
        nxt = cur[cur["user"].isin(keep_users) &
                  cur["movie"].isin(keep_movies)]
        if len(nxt) == len(cur):
            break
        cur = nxt
    return cur


def _remap_to_compact(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Remap user/movie ids to compact 0..U-1 and 0..M-1 after filtering.
    Returns (df_remapped, local2orig_users, local2orig_movies).
    """
    users = sorted(df["user"].unique())
    movies = sorted(df["movie"].unique())
    u_map = {u: i for i, u in enumerate(users)}
    m_map = {m: i for i, m in enumerate(movies)}
    df2 = pd.DataFrame({
        "user": df["user"].map(u_map).astype(int),
        "movie": df["movie"].map(m_map).astype(int),
        "rating": df["rating"].astype(float),
    })
    return df2, np.array(users, dtype=int), np.array(movies, dtype=int)


def _sample_top_active(
    df: pd.DataFrame,
    max_users: Optional[int],
    max_movies: Optional[int],
    by_users_first: bool = True,
) -> pd.DataFrame:
    """
    Optionally reduce problem size by keeping most active users/movies.
    """
    cur = df
    if by_users_first:
        if max_users is not None:
            top_u = (cur.groupby("user")["movie"].count()
                     .sort_values(ascending=False)
                     .head(max_users).index)
            cur = cur[cur["user"].isin(top_u)]
        if max_movies is not None:
            top_m = (cur.groupby("movie")["user"].count()
                     .sort_values(ascending=False)
                     .head(max_movies).index)
            cur = cur[cur["movie"].isin(top_m)]
    else:
        if max_movies is not None:
            top_m = (cur.groupby("movie")["user"].count()
                     .sort_values(ascending=False)
                     .head(max_movies).index)
            cur = cur[cur["movie"].isin(top_m)]
        if max_users is not None:
            top_u = (cur.groupby("user")["movie"].count()
                     .sort_values(ascending=False)
                     .head(max_users).index)
            cur = cur[cur["user"].isin(top_u)]
    return cur


def _normalize(
    df: pd.DataFrame,
    mode: str = "raw",
) -> pd.DataFrame:
    cur = df.copy()
    if mode == "raw":
        return cur
    if mode == "user_mean_center":
        mu = cur.groupby("user")["rating"].mean()
        cur["rating"] = cur["rating"] - cur["user"].map(mu).values
        cur["rating"] = cur["rating"].clip(lower=0)
        return cur
    if mode == "zscore_user":
        stats = cur.groupby("user")["rating"].agg(["mean", "std"]).rename(
            columns={"mean": "mu", "std": "sigma"})
        cur = cur.join(stats, on="user")
        cur["sigma"].replace(0.0, 1.0, inplace=True)
        cur["rating"] = (cur["rating"] - cur["mu"]) / cur["sigma"]
        cur["rating"] = cur["rating"].clip(lower=0)
        cur = cur.drop(columns=["mu", "sigma"])
        return cur
    if mode == "minmax_0_1":
        rmin = cur["rating"].min()
        rmax = cur["rating"].max()
        if rmax > rmin:
            cur["rating"] = (cur["rating"] - rmin) / (rmax - rmin)
        else:
            cur["rating"] = 0.0
        return cur
    raise ValueError("Unknown normalize mode.")


def _binarize(df: pd.DataFrame, threshold: Optional[float] = None) -> pd.DataFrame:
    """
    If threshold is set (e.g., 4.0), turn ratings >= threshold into 1, else 0.
    """
    if threshold is None:
        return df
    cur = df.copy()
    cur["rating"] = (cur["rating"] >= threshold).astype(float)
    return cur


def _to_profit_matrix(df: pd.DataFrame, num_movies: int, num_users: int) -> np.ndarray:
    """
    Build dense profit matrix [num_movies x num_users], unrated = 0.
    """
    P = np.zeros((num_movies, num_users), dtype=float)
    rows = df["movie"].to_numpy()
    cols = df["user"].to_numpy()
    vals = df["rating"].to_numpy(dtype=float)
    P[rows, cols] = vals
    return P


def build_facility_location_from_movielens(
    ratings_path: str,
    min_user_ratings: int = 5,
    min_movie_ratings: int = 5,
    max_users: Optional[int] = None,
    max_movies: Optional[int] = None,
    prioritize_users: bool = True,
    normalize: str = "raw",
    binarize_at: Optional[float] = None,
    model_type: str = "usm_uc",
    k: Optional[int] = None,
    llambda: float = 0.1,
    return_mapping: bool = True,
    return_profits: bool = False,
):
    """
    End-to-end pipeline:
      - loads ratings
      - filters cold users/movies
      - (optional) keeps top active users/movies
      - optional normalization and/or binarization
      - builds dense profit matrix [movies x users]
      - returns a Facility Location model + (optional) mappings and profit matrix
    """
    df = _load_movielens_ratings(ratings_path)
    df = _filter_by_min_counts(
        df, min_user_ratings=min_user_ratings, min_movie_ratings=min_movie_ratings)
    df = _sample_top_active(
        df, max_users=max_users, max_movies=max_movies, by_users_first=prioritize_users)
    df, local2orig_users, local2orig_movies = _remap_to_compact(df)
    df = _normalize(df, mode=normalize)
    df = _binarize(df, threshold=binarize_at)
    n_users = int(df["user"].max()) + 1 if len(df) else 0
    n_movies = int(df["movie"].max()) + 1 if len(df) else 0
    profits = _to_profit_matrix(df, num_movies=n_movies, num_users=n_users)
    if model_type == "usm_mc":
        model = FacilityLocationUSMModularCost(
            num_facilities=n_movies,
            num_customers=n_users,
            profits=profits,
            llambda=llambda,
            debug=False
        )
    else:
        raise ValueError("model_type must be 'usm_mc'.")
    outs = [model]
    if return_mapping:
        outs.append(local2orig_movies)
        outs.append(local2orig_users)
    if return_profits:
        outs.append(profits)
    return tuple(outs) if len(outs) > 1 else model


def build_default_movielens_model_modular_cost():
    return build_facility_location_from_movielens(
        ratings_path=RATING_PATH,
        min_user_ratings=5,
        min_movie_ratings=5,
        max_users=500,
        max_movies=800,
        prioritize_users=True,
        normalize="raw",
        binarize_at=None,
        model_type="usm_mc",
        k=None,
        llambda=0.1,
        return_mapping=False,
        return_profits=False
    )
    
def build_default_movielens_model_modular_cost_small():
    return build_facility_location_from_movielens(
        ratings_path=RATING_PATH,
        min_user_ratings=5,
        min_movie_ratings=5,
        max_users=50,
        max_movies=20,
        prioritize_users=True,
        normalize="raw",
        binarize_at=None,
        model_type="usm_mc",
        k=None,
        llambda=0.1,
        return_mapping=False,
        return_profits=False
    )


if __name__ == "__main__":
    ratings_path = RATING_PATH
    model, mov_local2orig, usr_local2orig, P = build_facility_location_from_movielens(
        ratings_path=ratings_path,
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
    print("Movies (facilities):", len(mov_local2orig))
    print("Users (customers):  ", len(usr_local2orig))
    print("Objective of first 5 movies:", model.objective([0, 1, 2, 3, 4]))
