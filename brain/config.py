from pathlib import Path

BRAIN_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BRAIN_DIR.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
DERIVED_DIR = PROJECT_DIR / "data" / "derived"

ZENODO_RECORD = "10676866"
ZENODO_BASE = f"https://zenodo.org/api/records/{ZENODO_RECORD}/files"

DATA_FILES = {
    "connections": {
        "filename": "proofread_connections_783.feather",
        "url": f"{ZENODO_BASE}/proofread_connections_783.feather/content",
        "size": 852_022_274,
    },
    "root_ids": {
        "filename": "proofread_root_ids_783.npy",
        "url": f"{ZENODO_BASE}/proofread_root_ids_783.npy/content",
        "size": 1_114_168,
    },
    "neuropil_counts_post": {
        "filename": "per_neuron_neuropil_count_post_783.feather",
        "url": f"{ZENODO_BASE}/per_neuron_neuropil_count_post_783.feather/content",
        "size": 233_843_050,
    },
    "annotations": {
        "filename": "Supplemental_file1_neuron_annotations.tsv",
        "url": "https://raw.githubusercontent.com/flyconnectome/flywire_annotations/main/supplemental_files/Supplemental_file1_neuron_annotations.tsv",
        "size": None,  # verified empirically in inspect_data.py instead (GitHub raw doesn't give a stable Content-Length ahead of time)
    },
}

# Neurotransmitter sign convention (standard simplification used in connectome-constrained
# fly models, e.g. Lappalainen et al. 2024, Shiu et al. 2024). Glutamate is context-dependent
# in reality but treated as inhibitory here per that convention.
NT_SIGN = {
    "acetylcholine": 1.0,
    "gaba": -1.0,
    "glutamate": -1.0,
    "dopamine": 1.0,
    "serotonin": 1.0,
    "octopamine": 1.0,
    "": 0.0,
}

# RateModel dynamics defaults (tuned offline in Step 4, re-tuned 2026-09-18)
TAU = 0.05
DT_SUB = 0.01
# Halved from 10: the direction-corrected adjacency matrix's matvec is ~3x slower
# than the (incorrect) original due to cache-locality effects from the transpose,
# so this substep count is a speed/accuracy trade-off to keep control ticks
# reasonably responsive rather than a numerically-motivated choice.
N_SUBSTEPS = 5
# Re-tuned 2026-09-18 after fixing a real signal-direction bug (dynamics.py was
# computing each neuron's input from its own *outgoing* connections instead of its
# incoming ones - see RateModel's docstring). The corrected, true-feedforward
# network has a much more gradual gain-response curve than the earlier (backwards)
# version: swept 1.7-6.0, all stable/no-runaway, saturation climbing smoothly from
# 0.6% to 8%. GAIN=3.4 gives clearly left/right-differentiated descending activity
# (~3.4-3.7) well above FORWARD_THRESH, at modest 5.6% saturation.
GAIN = 3.4
R_MAX = 80.0

# Retinotopy
RETINOTOPY_MODE = "pca"  # "pca" | "coarse_lr"

# WebSocket ports
CONTROL_WS_PORT = 8765
VIZ_WS_PORT = 8766
VIZ_BROADCAST_HZ = 8

# Must match bot/config.js's maxViewDistance - kept as a documented assumption
# since the two processes are different languages and can't literally share a constant.
MAX_VIEW_DISTANCE = 32.0

# Mechanosensory injection (collision / lost-ground-contact "touch" cue) - a real
# sensory modality (2668 neurons) that was indexed but unused in v1; wired in after
# the first live test showed vision alone doesn't react to walking into a wall or
# stepping off a ledge, which a real fly's leg/antennal mechanosensors would.
MECHANOSENSORY_CURRENT = 30.0

# Motor decode thresholds (placeholders, tuned live in Step 7b dry run)
FORWARD_THRESH = 1.0
MAX_YAW_DELTA_PER_TICK_DEG = 25.0
JUMP_THRESH = 40.0
# Calibrated 2026-09-18: measured MDN's actual achievable range under sustained
# maximal mechanosensory drive (baseline ~0.06-0.08, saturates ~0.74-1.11) - this
# specific 4-neuron population just isn't strongly driven by our broad,
# undifferentiated mechanosensory injection (its real inputs are likely more
# specific channels we don't distinguish, e.g. particular leg/antennal
# mechanoreceptor subtypes or visual looming). 0.4 sits with good margin above
# baseline while still reachable under real stimulation - not the 30 originally
# guessed by analogy to the population-wide descending thresholds.
BACKWARD_THRESH = 0.4

# Mushroom body reward/punishment learning (see plasticity.py). Magnitudes are
# untuned placeholders - the first live test is exactly what these need tuning
# against, same as gain/tau were.
PAM_REWARD_CURRENT = 40.0   # fixed pulse into PAM neurons when beef count increases
PPL1_PUNISH_PER_HP = 8.0    # scaled by HP lost into PPL1 neurons when health drops

# Added at the user's request 2026-09-18: reward for landing on genuinely higher
# ground (climbing onto a block - NOT the transient up/down of jumping in place,
# see index.js's settle-detection) and punishment for staying near the same spot
# for too long - not literal fly biology like pain/food, but a pragmatic pair of
# intrinsic signals riding on the same real PAM/PPL1 pathways.
PAM_REWARD_PER_HEIGHT_CHANGE = 20.0  # scaled by net Y gain (blocks) between settled positions
PPL1_PUNISH_STUCK = 15.0             # fixed pulse when displacement stays below threshold for a whole window
