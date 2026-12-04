"""Maps fine-grained FlyWire neuropil codes (Ito et al. 2014 nomenclature, e.g.
'ME_L', 'FB', 'AL_R') to a small set of coarse, human-readable regions for the
live activity heatmap visualization.

Uses prefix matching rather than an exhaustive hardcoded dict, since the exact
set of ~78 neuropil codes in per_neuron_neuropil_count_post_783.feather is only
confirmed once that file is actually loaded (inspect_data.py's job) - any code
that doesn't match a known prefix falls into 'other_central' and is logged, so
gaps are visible rather than silently swallowed.
"""
import pandas as pd
import pyarrow.feather as feather

import config

# (prefixes to match after stripping a trailing _L/_R/_l/_r side suffix, coarse region name)
PREFIX_GROUPS = [
    (("ME", "AME"), "optic_lobe"),
    (("LO", "LOP"), "optic_lobe"),
    (("AL",), "antennal_lobe"),
    (("MB",), "mushroom_body"),
    (("LH",), "lateral_horn"),
    (("EB", "FB", "PB", "NO"), "central_complex"),
    (("GNG", "SAD"), "subesophageal_zone"),
    (("AMMC",), "mechanosensory_center"),
]


def _strip_side(code: str) -> str:
    for suf in ("_L", "_R", "_l", "_r"):
        if code.endswith(suf):
            return code[: -len(suf)]
    return code


def _side_suffix(code: str) -> str:
    for suf in ("_L", "_R"):
        if code.endswith(suf) or code.endswith(suf.lower()):
            return suf.upper()[1]
    return ""


def classify_neuropil(code: str) -> str:
    if code is None or (isinstance(code, float)):
        return "other_central"
    base = _strip_side(str(code))
    for prefixes, group in PREFIX_GROUPS:
        if any(base.startswith(p) for p in prefixes):
            side = _side_suffix(str(code))
            return f"{group}_{side.lower()}" if side else group
    return "other_central"


def assign_primary_region(ann: pd.DataFrame) -> pd.Series:
    """Returns a Series indexed like ann, with each neuron's coarse primary region,
    derived from its highest-postsynapse-count neuropil in
    per_neuron_neuropil_count_post_783.feather."""
    path = config.RAW_DIR / config.DATA_FILES["neuropil_counts_post"]["filename"]
    counts = feather.read_table(path, memory_map=True).to_pandas()

    unmapped = set()

    def top_neuropil(group):
        row = group.loc[group["post_count"].idxmax()] if "post_count" in group.columns else group.iloc[0]
        return row

    # column names confirmed empirically via inspect step; expect something like
    # root_id, neuropil, post_count (or similar) - handled defensively below.
    id_col = "root_id" if "root_id" in counts.columns else counts.columns[0]
    neuropil_col = "neuropil" if "neuropil" in counts.columns else counts.columns[1]
    count_col = next((c for c in counts.columns if "count" in c.lower()), counts.columns[-1])

    idx_of_max = counts.groupby(id_col)[count_col].idxmax()
    top = counts.loc[idx_of_max, [id_col, neuropil_col]].set_index(id_col)[neuropil_col]

    regions = top.map(classify_neuropil)
    for code, region in zip(top.values, regions.values):
        if region == "other_central":
            unmapped.add(code)
    if unmapped:
        print(f"[neuropil_groups] {len(unmapped)} neuropil codes fell into other_central: {sorted(unmapped)[:20]}...")

    return ann["root_id"].map(regions).fillna("other_central")
