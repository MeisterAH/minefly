"""Builds sensory (visual) and motor (descending) index sets from neuron_index.parquet,
including the per-eye retinotopic projection and named-descending-neuron lookup.

Run after build_adjacency.py.
"""
import json

import numpy as np
import pandas as pd

import config
from retinotopy import compute_retinotopic_coords, plot_sanity_check


def main():
    neurons = pd.read_parquet(config.DERIVED_DIR / "neuron_index.parquet")

    visual_mask = (neurons.flow == "afferent") & (neurons.cell_class == "visual")
    descending_mask = (neurons.flow == "efferent") & (neurons.super_class == "descending")

    print(f"[build_index_sets] visual afferents: {visual_mask.sum():,}, descending: {descending_mask.sum():,}")

    for side_name, side_val in [("left", "left"), ("right", "right")]:
        idx = neurons.index[visual_mask & (neurons.side == side_val)].to_numpy()
        result = compute_retinotopic_coords(neurons, idx)
        print(f"[build_index_sets] visual_{side_name}: n={len(idx)}, explained_variance_ratio={result['explained_variance_ratio']:.3f}")
        if result["explained_variance_ratio"] < 0.5:
            print(f"[build_index_sets] WARNING: low explained variance for {side_name} eye - consider RETINOTOPY_MODE='coarse_lr'")

        np.savez(
            config.DERIVED_DIR / f"visual_{side_name}.npz",
            row_index=neurons.loc[idx, "row_index"].to_numpy(),
            coords2d=result["coords2d"],
            mins=np.array(result["bounds"]["mins"]),
            maxs=np.array(result["bounds"]["maxs"]),
        )
        plot_sanity_check(neurons, idx, result["coords2d"], config.DERIVED_DIR / f"retinotopy_{side_name}.png")

    for side_name, side_val in [("left", "left"), ("right", "right")]:
        idx = neurons.index[descending_mask & (neurons.side == side_val)].to_numpy()
        row_idx = neurons.loc[idx, "row_index"].to_numpy()
        np.save(config.DERIVED_DIR / f"descending_{side_name}.npy", row_idx)
        print(f"[build_index_sets] descending_{side_name}: n={len(row_idx)}")

    # Secondary sensory classes: saved for a possible v2 extension, unused by default.
    secondary = {}
    for cls in ["mechanosensory", "olfactory", "gustatory", "thermosensory", "hygrosensory"]:
        mask = (neurons.flow == "afferent") & (neurons.cell_class == cls)
        secondary[cls] = neurons.loc[mask, "row_index"].to_numpy().tolist()
    with open(config.DERIVED_DIR / "secondary_sensory.json", "w") as f:
        json.dump(secondary, f)

    dn_named = {}
    for cell_type in ["DNp09", "DNp01"]:
        rows = neurons[neurons.cell_type == cell_type]
        entry = {}
        for _, r in rows.iterrows():
            if r.side in ("left", "right"):
                entry[r.side] = int(r.row_index)
        dn_named[cell_type] = entry
        print(f"[build_index_sets] {cell_type}: {entry}")

    # MDN (moonwalker descending neurons, drive backward walking) - 2 per side in
    # this dataset, unlike DNp09/DNp01 which are singletons, so stored as lists.
    mdn_rows = neurons[neurons.cell_type == "MDN"]
    mdn_entry = {"left": [], "right": []}
    for _, r in mdn_rows.iterrows():
        if r.side in ("left", "right"):
            mdn_entry[r.side].append(int(r.row_index))
    dn_named["MDN"] = mdn_entry
    print(f"[build_index_sets] MDN: {mdn_entry}")

    with open(config.DERIVED_DIR / "dn_named.json", "w") as f:
        json.dump(dn_named, f)

    # Mushroom body learning circuit: Kenyon cells, MBONs, and the two real
    # dopaminergic neuron clusters (PAM = appetitive/reward, PPL1 = aversive/
    # punishment - matches the established fly learning literature exactly).
    kc_idx = neurons.loc[neurons.cell_class == "Kenyon_Cell", "row_index"].to_numpy().tolist()
    mbon_idx = neurons.loc[neurons.cell_class == "MBON", "row_index"].to_numpy().tolist()
    pam_idx = neurons.loc[neurons.cell_type.astype(str).str.startswith("PAM"), "row_index"].to_numpy().tolist()
    ppl1_idx = neurons.loc[neurons.cell_type.astype(str).str.startswith("PPL1"), "row_index"].to_numpy().tolist()
    learning_sets = {"kenyon_cells": kc_idx, "mbon": mbon_idx, "pam_reward": pam_idx, "ppl1_punishment": ppl1_idx}
    print(f"[build_index_sets] learning sets: KC={len(kc_idx)}, MBON={len(mbon_idx)}, PAM={len(pam_idx)}, PPL1={len(ppl1_idx)}")
    with open(config.DERIVED_DIR / "learning_sets.json", "w") as f:
        json.dump(learning_sets, f)

    print("[build_index_sets] done.")


if __name__ == "__main__":
    main()
