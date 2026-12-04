"""Builds the signed weighted sparse adjacency matrix and the canonical neuron
index (root_id <-> dense row index, joined with annotation columns).

Run after fetch_data.py and inspect_data.py.
"""
import numpy as np
import pandas as pd
import pyarrow.feather as feather
import scipy.sparse as sp

import config
from neuropil_groups import assign_primary_region


def load_annotations() -> pd.DataFrame:
    path = config.RAW_DIR / config.DATA_FILES["annotations"]["filename"]
    # root_id values exceed 2^53 - force int64 so any stray NaN fails loudly
    # instead of silently upcasting to float64 and corrupting IDs via precision loss.
    return pd.read_csv(path, sep="\t", low_memory=False, dtype={"root_id": "int64"})


def build_neuron_set(ann: pd.DataFrame) -> pd.DataFrame:
    root_ids_path = config.RAW_DIR / config.DATA_FILES["root_ids"]["filename"]
    proofread_ids = set(np.load(root_ids_path).tolist())
    ann_ids = set(ann.root_id.tolist())
    authoritative = ann_ids & proofread_ids
    diff = ann_ids ^ proofread_ids
    if diff:
        print(f"[build_adjacency] WARNING: {len(diff):,} root_ids differ between annotation and proofread list; using intersection ({len(authoritative):,})")

    neurons = ann[ann.root_id.isin(authoritative)].copy()
    neurons = neurons.sort_values("root_id").reset_index(drop=True)
    neurons["row_index"] = np.arange(len(neurons), dtype=np.int64)
    return neurons


def build_adjacency(neurons: pd.DataFrame) -> sp.csr_matrix:
    conn_path = config.RAW_DIR / config.DATA_FILES["connections"]["filename"]
    conn = feather.read_table(conn_path, memory_map=True).to_pandas()

    id_to_idx = pd.Series(neurons.row_index.values, index=neurons.root_id.values)
    id_to_nt = pd.Series(neurons.top_nt.values, index=neurons.root_id.values)

    conn = conn[conn.pre_pt_root_id.isin(id_to_idx.index) & conn.post_pt_root_id.isin(id_to_idx.index)]

    # Confirmed via inspect_data.py: columns are pre_pt_root_id/post_pt_root_id/syn_count
    # (plus per-connection NT-probability averages we don't use - sign comes from the
    # presynaptic neuron's annotation-level top_nt instead, per the plan). Aggregate in
    # case a (pre, post) pair is split across multiple neuropil rows.
    syn_col = "syn_count"
    agg = conn.groupby(["pre_pt_root_id", "post_pt_root_id"], as_index=False)[syn_col].sum()

    rows = id_to_idx.loc[agg.pre_pt_root_id.values].to_numpy()
    cols = id_to_idx.loc[agg.post_pt_root_id.values].to_numpy()
    nt = id_to_nt.loc[agg.pre_pt_root_id.values].fillna("").to_numpy()
    sign = np.array([config.NT_SIGN.get(t, 1.0) for t in nt], dtype=np.float32)
    weight = sign * agg[syn_col].to_numpy(dtype=np.float32)

    n = len(neurons)
    W = sp.coo_matrix((weight, (rows, cols)), shape=(n, n)).tocsr()
    print(f"[build_adjacency] N={n:,}, nnz={W.nnz:,} (before dropping explicit zeros: {len(weight):,} entries)")
    return W


def main():
    config.DERIVED_DIR.mkdir(parents=True, exist_ok=True)
    ann = load_annotations()
    neurons = build_neuron_set(ann)

    print("[build_adjacency] assigning primary brain region per neuron ...")
    neurons["primary_region"] = assign_primary_region(neurons)

    W = build_adjacency(neurons)

    sp.save_npz(config.DERIVED_DIR / "adjacency.npz", W)
    neurons.to_parquet(config.DERIVED_DIR / "neuron_index.parquet")

    # Positions for the (future) 3D point-cloud visualization, in row_index order.
    pos = neurons[["pos_x", "pos_y", "pos_z"]].to_numpy(dtype=np.float32)
    pos.tofile(config.DERIVED_DIR / "neuron_positions.f32")

    print(f"[build_adjacency] done. N={len(neurons):,}, nnz={W.nnz:,}")
    print(neurons.primary_region.value_counts())


if __name__ == "__main__":
    main()
