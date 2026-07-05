import os
import numpy as np
import pandas as pd
from typing import Iterable, Optional, Tuple, List, Dict
from application.feature_selection import (
    FeatureSelectionJointEntropyUSMMC,
)
ADULT_DATASET_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "UCI_adult",
    "adult.data"
)


def _load_adult_csv(path: str, sample_num=None) -> pd.DataFrame:
    """
    Accepts Kaggle 'adult.csv' or UCI 'adult.data'/'adult.test' (comma-separated).
    Expected label column names:
      - Kaggle: 'income' with values '>50K' or '<=50K'
      - UCI: last column is label.
    """
    if sample_num is not None:
        df = pd.read_csv(path).sample(n=sample_num, random_state=7)
    else:
        df = pd.read_csv(path)
    df.columns = [c.strip().lower().replace("-", "_") for c in df.columns]
    df = df.replace("?", np.nan).dropna()
    if "income" in df.columns:
        y_raw = df["income"].astype(str).str.strip()
    else:
        y_raw = df.iloc[:, -1].astype(str).str.strip()
    y = (y_raw.str.contains(">50")).astype(np.int64)
    if "income" in df.columns:
        X_df = df.drop(columns=["income"])
    else:
        X_df = df.iloc[:, :-1]
    return X_df, y.to_numpy()


def _binarize_dataframe(
    X_df: pd.DataFrame,
    numeric_bins: int = 5,
    min_category_count: int = 50,
    target_dim: Optional[int] = 109,
) -> Tuple[np.ndarray, List[str]]:
    """
    One-hot encode categoricals; discretize numeric to quantile bins then one-hot.
    Rare categories (<min_category_count) are grouped into 'other'.
    If target_dim is set, we gently adjust numeric_bins to land near that dimension.
    """
    X_df = X_df.copy()
    num_cols = [c for c in X_df.columns if np.issubdtype(
        X_df[c].dtype, np.number)]
    cat_cols = [c for c in X_df.columns if c not in num_cols]
    if target_dim is not None and len(num_cols) > 0:
        approx_cat_dim = 0
        for c in cat_cols:
            vc = X_df[c].astype(str).value_counts()
            approx_cat_dim += (vc[vc >= min_category_count].size + 1)
        per_num = max(
            2, int(max(2, round((target_dim - approx_cat_dim) / max(1, len(num_cols))))))
        numeric_bins = max(2, min(10, per_num))
    cat_parts = []
    cat_names = []
    for c in cat_cols:
        vc = X_df[c].astype(str).value_counts()
        keep = vc[vc >= min_category_count].index
        Xc = X_df[c].astype(str)
        Xc = Xc.where(Xc.isin(keep), other="__other__")
        oh = pd.get_dummies(Xc, prefix=c, dtype=np.uint8)
        cat_parts.append(oh)
        cat_names.extend(list(oh.columns))
    num_parts = []
    num_names = []
    for c in num_cols:
        q = np.linspace(0, 1, numeric_bins + 1)
        try:
            bins = pd.qcut(X_df[c], q=np.unique(q), duplicates="drop")
        except ValueError:
            bins = pd.cut(X_df[c], bins=2)
        oh = pd.get_dummies(bins, prefix=c, dtype=np.uint8)
        num_parts.append(oh)
        num_names.extend(list(oh.columns))
    if len(cat_parts) + len(num_parts) == 0:
        raise ValueError("No features after preprocessing.")
    X_bin_df = pd.concat(cat_parts + num_parts, axis=1)
    feature_names = cat_names + num_names
    X_bin = X_bin_df.to_numpy(dtype=np.uint8)
    return X_bin, feature_names


def build_adult_joint_entropy(
    csv_path: str,
    numeric_bins: int = 5,
    min_category_count: int = 50,
    target_dim: Optional[int] = 109,
    model_type: str = "cardinality",
    k: int = 10,
    llambda: float = 0.1,
    return_artifacts: bool = True,
    sample_num: Optional[int] = None
):
    """
    Pipeline:
      - load & clean Adult CSV
      - binarize to ~target_dim features (default ~109)
      - construct joint-entropy model
    """
    X_df, y = _load_adult_csv(csv_path, sample_num=sample_num)
    X_bin, feat_names = _binarize_dataframe(
        X_df, numeric_bins=numeric_bins, min_category_count=min_category_count, target_dim=target_dim
    )
    X_bin = (X_bin > 0).astype(np.uint8)
    if model_type == "usm_mc":
        model = FeatureSelectionJointEntropyUSMMC(
            X_bin, y, llambda=llambda, debug=False)
    else:
        raise ValueError("model_type must be or 'usm_uc'.")
    return (model, X_bin, y, feat_names) if return_artifacts else model


def build_default_adult_joint_entropy_modular_cost():
    model, X_bin, y, names = build_adult_joint_entropy(
        csv_path=ADULT_DATASET_PATH,
        numeric_bins=5,
        min_category_count=50,
        target_dim=99,
        model_type="usm_mc",
        k=15,
        return_artifacts=True
    )
    return model

def build_default_adult_joint_entropy_modular_cost_small():
    model, X_bin, y, names = build_adult_joint_entropy(
        csv_path=ADULT_DATASET_PATH,
        numeric_bins=2,          
        min_category_count=50000, 
        target_dim=20,
        model_type="usm_mc",
        k=15,
        return_artifacts=True,
        sample_num=200
    )
    return model


if __name__ == "__main__":
    model, X_bin, y, names = build_adult_joint_entropy(
        csv_path=ADULT_DATASET_PATH,
        numeric_bins=5,
        min_category_count=50,
        target_dim=109,
        model_type="usm_mc",
        k=15,
        return_artifacts=True
    )
    print("Samples:", X_bin.shape[0], "| Binary features:", X_bin.shape[1])
    print("Objective of first 5 features:", model.objective([0, 1, 2, 3, 4]))
    print(len(model.ground_set))
