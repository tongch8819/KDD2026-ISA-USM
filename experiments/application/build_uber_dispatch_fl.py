
import os
import numpy as np
import pandas as pd
from typing import Optional, Tuple

from application.facility_location_model import FacilityLocationUSMModularCost

UBER_DATA_PATH = os.path.join(os.path.dirname(
    __file__), "uber", "uber-raw-data-sep14.csv")




def load_uber_pickups(csv_path: str) -> np.ndarray:
    """
    Load pickup latitude/longitude from common Kaggle/FiveThirtyEight Uber files.
    Returns array of shape (m, 2): [lat, lon].
    Tries common column names; add more if your file differs.
    """
    df = pd.read_csv(csv_path)
    cand_lat = [c for c in df.columns if "lat" in c.lower()]
    cand_lon = [c for c in df.columns if "lon" in c.lower()
                or "lng" in c.lower()]
    if not cand_lat or not cand_lon:
        
        raise ValueError(
            "Could not find lat/lon columns. Seen columns: " + ", ".join(df.columns))
    lat = df[cand_lat[0]].astype(float).to_numpy()
    lon = df[cand_lon[0]].astype(float).to_numpy()
    mask = np.isfinite(lat) & np.isfinite(lon)
    return np.stack([lat[mask], lon[mask]], axis=1)




def haversine_km(a_lat, a_lon, b_lat, b_lon):
    """Vectorized haversine distance in kilometers."""
    R = 6371.0088
    dlat = np.radians(b_lat - a_lat)
    dlon = np.radians(b_lon - a_lon)
    lat1 = np.radians(a_lat)
    lat2 = np.radians(b_lat)
    h = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(h))




def kmeans_or_grid(points: np.ndarray, k: int, seed: int = 7) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (centers [k,2], labels [m]) using MiniBatchKMeans if available,
    otherwise a simple equal-size grid fallback.
    """
    try:
        from sklearn.cluster import MiniBatchKMeans
        km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=4096)
        labels = km.fit_predict(points)
        centers = km.cluster_centers_
        return centers, labels
    except Exception:
        
        m = int(np.sqrt(k))
        lat_min, lon_min = points.min(axis=0)
        lat_max, lon_max = points.max(axis=0)
        lat_edges = np.linspace(lat_min, lat_max, m+1)
        lon_edges = np.linspace(lon_min, lon_max, m+1)
        
        lat_idx = np.clip(np.digitize(points[:, 0], lat_edges)-1, 0, m-1)
        lon_idx = np.clip(np.digitize(points[:, 1], lon_edges)-1, 0, m-1)
        labels = lat_idx * m + lon_idx
        
        uniq, counts = np.unique(labels, return_counts=True)
        top = uniq[np.argsort(-counts)[:k]]
        remap = {c: i for i, c in enumerate(top)}
        keep_mask = np.isin(labels, top)
        labels = np.array([remap[x] for x in labels[keep_mask]])
        pts = points[keep_mask]
        
        centers = np.zeros((len(top), 2))
        for cid, i in remap.items():
            cell_pts = pts[labels == i]
            centers[i] = cell_pts.mean(axis=0)
        
        full_labels = np.full(points.shape[0], -1, dtype=int)
        full_labels[keep_mask] = labels
        return centers, full_labels




def build_profit_matrix(
    site_xy: np.ndarray,        
    hood_xy: np.ndarray,        
    hood_w: np.ndarray,         
    mode: str = "coverage",     
    radius_km: float = 1.0,     
    beta_km: float = 2.0        
) -> np.ndarray:
    """
    profits[i,j] = hood_w[j] * k(distance(site_i, hood_j)), where k() in [0,1].
    """
    n, m = site_xy.shape[0], hood_xy.shape[0]
    
    d = haversine_km(
        site_xy[:, None, 0], site_xy[:, None, 1],
        hood_xy[None, :, 0], hood_xy[None, :, 1]
    )
    if mode == "coverage":
        K = (d <= radius_km).astype(float)
    elif mode == "exp_decay":
        K = np.exp(-d / beta_km)
    elif mode == "inverse":
        K = 1.0 / (1.0 + d)      
    else:
        raise ValueError("Unknown mode.")
    return (hood_w[None, :] * K).astype(float)




def build_uber_dispatch_fl(
    csv_path: str,
    n_neighborhoods: int = 1000,
    n_sites: Optional[int] = None,     
    seed: int = 7,
    profit_mode: str = "coverage",     
    radius_km: float = 1.0,
    beta_km: float = 2.0,
    model_type: str = "cardinality",   
    k: int = 20,                       
    llambda: float = 0.1,              
    return_artifacts: bool = True
):
    """
    End-to-end:
      - Load pickups -> cluster to neighborhoods (with weights = 
      - Choose candidate sites (by default, same as neighborhood centers)
      - Build profits matrix using coverage/decay kernel
      - Construct Facility Location model (your classes)
    """
    pts = load_uber_pickups(csv_path)                 
    hood_centers, labels = kmeans_or_grid(pts, n_neighborhoods, seed=seed)
    
    valid = labels >= 0
    counts = np.bincount(
        labels[valid], minlength=hood_centers.shape[0]).astype(float)
    
    w = counts / counts.sum() * counts.size  

    
    if n_sites is None:
        site_centers = hood_centers
    else:
        top = np.argsort(-counts)[:n_sites]
        site_centers = hood_centers[top]

    profits = build_profit_matrix(
        site_centers, hood_centers, w,
        mode=profit_mode, radius_km=radius_km, beta_km=beta_km
    )

    
    if model_type == "usm_mc":
        model = FacilityLocationUSMModularCost(
            num_facilities=profits.shape[0],
            num_customers=profits.shape[1],
            profits=profits,
            llambda=llambda,
            debug=False
        )
    else:
        raise ValueError("model_type must be 'usm_mc'.")

    if return_artifacts:
        return model, site_centers, hood_centers, w, profits
    return model




def build_default_uber_dispatch_fl_modular_cost():
    model, sites, hoods, w, P = build_uber_dispatch_fl(
        csv_path=UBER_DATA_PATH,
        n_neighborhoods=1000,
        n_sites=1000,          
        seed=7,
        profit_mode="coverage",  
        radius_km=0.8,         
        model_type="usm_mc",
        k=25,
        return_artifacts=True
    )
    return model

def build_default_uber_dispatch_fl_modular_cost_small():
    model, sites, hoods, w, P = build_uber_dispatch_fl(
        csv_path=UBER_DATA_PATH,
        n_neighborhoods=50,
        n_sites=20,          
        seed=7,
        profit_mode="coverage",  
        radius_km=0.8,         
        model_type="usm_mc",
        k=25,
        return_artifacts=True
    )
    return model






if __name__ == "__main__":
    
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
    print("Facilities (sites):", P.shape[0],
          " | Customers (hoods):", P.shape[1])
    print("Objective of first 5 sites:", model.objective([0, 1, 2, 3, 4]))
