"""Approximate per-photoreceptor retinotopic (azimuth, elevation) coordinates,
derived from each neuron's own 3D anatomical position rather than a specialized
hex-coordinate dataset - optic lobe columns are physically arranged retinotopically
by construction, so this is a legitimate proxy, not a hack.
"""
import numpy as np
import pandas as pd

import config


def compute_retinotopic_coords(ann: pd.DataFrame, idx: np.ndarray) -> dict:
    """idx: integer positions into ann (already restricted to one eye's visual neurons).

    Returns dict with:
      coords2d: (len(idx), 2) array in [-1, 1], columns = (azimuth-like, elevation-like)
      bounds: the raw-projection min/max used for normalization (needed to project
              live raycast angles into the same frame later)
      explained_variance_ratio: how much of the 3D spread the top-2 PCA axes capture
              (low value here is the signal to fall back to coarse_lr mode)
    """
    pts = ann.loc[idx, ["pos_x", "pos_y", "pos_z"]].to_numpy(dtype=np.float64)
    centroid = pts.mean(axis=0)
    pts_c = pts - centroid

    # SVD instead of hardcoding which raw axis is azimuth/elevation: the z-axis in
    # this EM reconstruction is far more compressed than x/y, so a naive axis choice
    # would badly distort the field.
    U, S, Vt = np.linalg.svd(pts_c, full_matrices=False)
    basis = Vt[:2]  # top-2 principal directions, shape (2, 3)
    raw2d = pts_c @ basis.T  # shape (len(idx), 2)

    var_total = (S ** 2).sum()
    evr = (S[:2] ** 2).sum() / var_total if var_total > 0 else 0.0

    mins = raw2d.min(axis=0)
    maxs = raw2d.max(axis=0)
    span = np.where(maxs - mins > 1e-9, maxs - mins, 1.0)
    coords2d = 2 * (raw2d - mins) / span - 1

    return {
        "coords2d": coords2d.astype(np.float32),
        "bounds": {"mins": mins.tolist(), "maxs": maxs.tolist(), "basis": basis.tolist(), "centroid": centroid.tolist()},
        "explained_variance_ratio": float(evr),
    }


def plot_sanity_check(ann: pd.DataFrame, idx: np.ndarray, coords2d: np.ndarray, out_path):
    import matplotlib.pyplot as plt

    cell_types = ann.loc[idx, "cell_type"].fillna("unknown")
    fig, ax = plt.subplots(figsize=(6, 6))
    for ct, color in zip(["R1-6", "R7", "R8"], ["tab:blue", "tab:orange", "tab:green"]):
        mask = cell_types.to_numpy() == ct
        ax.scatter(coords2d[mask, 0], coords2d[mask, 1], s=3, alpha=0.5, label=ct, color=color)
    ax.set_xlabel("azimuth-like (normalized)")
    ax.set_ylabel("elevation-like (normalized)")
    ax.legend()
    ax.set_title(f"Retinotopy sanity check ({len(idx)} neurons)")
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
