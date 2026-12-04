"""Empirical schema/vocabulary check of the downloaded data. Run this once after
fetch_data.py and before trusting anything hardcoded elsewhere in this project.

Prints value_counts for the columns the rest of the pipeline depends on, and checks
the two things that could not be verified before the real files existed:
  1. Whether (pre_root_id, post_root_id) pairs repeat across rows in the connections
     table (e.g. split across multiple neuropils) -> would require aggregation.
  2. Whether proofread_root_ids_783.npy and the annotation TSV's root_id set match
     exactly -> if not, the intersection is used everywhere downstream.
"""
import numpy as np
import pandas as pd
import pyarrow.feather as feather

import config


def main():
    ann_path = config.RAW_DIR / config.DATA_FILES["annotations"]["filename"]
    conn_path = config.RAW_DIR / config.DATA_FILES["connections"]["filename"]
    root_ids_path = config.RAW_DIR / config.DATA_FILES["root_ids"]["filename"]
    neuropil_path = config.RAW_DIR / config.DATA_FILES["neuropil_counts_post"]["filename"]

    print("=== annotations ===")
    # root_id values are ~18-19 digit IDs (> 2^53) - if the column had any NaN,
    # pandas would silently upcast to float64 and corrupt these via precision loss.
    # Force int64 so a bad file fails loudly instead of silently.
    ann = pd.read_csv(ann_path, sep="\t", low_memory=False, dtype={"root_id": "int64"})
    print(f"rows: {len(ann):,}, columns: {list(ann.columns)}")

    for col in ["flow", "super_class", "cell_class", "side", "top_nt"]:
        print(f"\n-- {col} value_counts --")
        print(ann[col].value_counts(dropna=False))

    print("\n-- super_class within flow=='afferent' --")
    print(ann.loc[ann.flow == "afferent", "super_class"].value_counts(dropna=False))

    print("\n-- cell_class within afferent & super_class=='sensory' --")
    mask = (ann.flow == "afferent") & (ann.super_class == "sensory")
    print(ann.loc[mask, "cell_class"].value_counts(dropna=False))

    print("\n-- super_class within flow=='efferent' --")
    print(ann.loc[ann.flow == "efferent", "super_class"].value_counts(dropna=False))

    print("\n-- pos_x/y/z null counts --")
    print(ann[["pos_x", "pos_y", "pos_z"]].isna().sum())
    print("\n-- soma_x/y/z null counts --")
    print(ann[["soma_x", "soma_y", "soma_z"]].isna().sum())

    print("\n-- named descending neurons (DNp09, DNp01) --")
    for ct in ["DNp09", "DNp01"]:
        rows = ann[ann.cell_type == ct]
        print(f"{ct}: {len(rows)} rows, root_ids={rows.root_id.tolist()}, sides={rows.side.tolist()}")

    print("\n=== proofread_root_ids_783.npy ===")
    root_ids = np.load(root_ids_path)
    print(f"count: {len(root_ids):,}, dtype: {root_ids.dtype}")

    ann_ids = set(ann.root_id.tolist())
    npy_ids = set(root_ids.tolist())
    sym_diff = ann_ids ^ npy_ids
    intersection = ann_ids & npy_ids
    print(f"annotation root_ids: {len(ann_ids):,}")
    print(f"npy root_ids: {len(npy_ids):,}")
    print(f"symmetric difference: {len(sym_diff):,}")
    print(f"intersection (authoritative neuron set): {len(intersection):,}")

    print("\n=== proofread_connections_783.feather ===")
    table = feather.read_table(conn_path, memory_map=True)
    print(f"num_rows: {table.num_rows:,}")
    print(f"schema:\n{table.schema}")

    conn = table.to_pandas()
    dup_counts = conn.groupby(["pre_pt_root_id", "post_pt_root_id"]).size()
    max_dup = dup_counts.max()
    n_dup_pairs = (dup_counts > 1).sum()
    print(f"\nmax rows per (pre,post) pair: {max_dup}")
    print(f"number of (pre,post) pairs with >1 row: {n_dup_pairs:,} out of {len(dup_counts):,} unique pairs")
    if max_dup > 1:
        print(">>> connections table has repeated pairs -> build_adjacency.py must aggregate (sum synapse_count)")
    else:
        print(">>> connections table has one row per (pre,post) pair -> no aggregation needed")

    likely_syn_cols = [c for c in conn.columns if "count" in c.lower() or "syn" in c.lower() or c == "weight"]
    print(f"\nlikely synapse-count column(s): {likely_syn_cols} (build_adjacency.py's heuristic picks the first match)")

    print("\n=== per_neuron_neuropil_count_post_783.feather ===")
    npt = feather.read_table(neuropil_path, memory_map=True)
    print(f"num_rows: {npt.num_rows:,}")
    print(f"schema:\n{npt.schema}")
    npt_df = npt.to_pandas()
    print(f"columns: {list(npt_df.columns)}")
    print(npt_df.head(5))
    neuropil_col_guess = "neuropil" if "neuropil" in npt_df.columns else npt_df.columns[1]
    print(f"\nunique neuropil codes ({neuropil_col_guess}): {sorted(npt_df[neuropil_col_guess].unique().tolist())}")


if __name__ == "__main__":
    main()
