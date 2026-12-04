"""Mushroom body reward/punishment learning - the one place in this project where
synaptic weights actually change, deliberately scoped to mirror the real fly
circuit rather than being a generic learning bolt-on.

Real biology this mirrors (simplified; see caveats below): Kenyon cells (KCs) give
a sparse, high-dimensional code for "what's going on right now". They synapse onto
mushroom body output neurons (MBONs). Dopaminergic neurons - PAM cluster
(appetitive/reward) and PPL1 cluster (aversive/punishment), both real, identified
cell types in this connectome - signal reward/punishment onto those same synapses.
Coincidence of recent KC activity and a dopamine pulse changes the KC->MBON
synapse strength, which is how flies learn "this sensory context predicts
reward/punishment" (e.g. classic odor-shock conditioning experiments).

Caveats, stated plainly rather than hidden:
- Real MB plasticity is compartment-specific (each PAM/PPL1 subtype and MBON
  belongs to one of ~15 anatomical compartments, and DAN action is restricted to
  its own compartment). We don't have a verified anatomical compartment map
  wired up here, so this applies reward/punishment globally across all KC->MBON
  synapses - a real simplification, not the full compartmentalized circuit.
- Real aversive/appetitive DAN action on KC->MBON synapses is a depression-only
  mechanism in most models (dopamine + KC coincidence weakens the synapse,
  regardless of valence; behavior shifts because different MBON compartments
  normally push approach vs. avoidance and depressing one shifts the balance).
  Without compartments to exploit that push-pull, we instead use a simpler
  bidirectional rule - punishment depresses, reward potentiates the same
  synapses - which is a common simplification in the computational literature
  but not a literal readout of the real mechanism.
"""
import numpy as np
import scipy.sparse as sp


class MushroomBodyLearning:
    def __init__(self, W_csr: sp.csr_matrix, kc_idx, mbon_idx, trace_decay=0.9, lr=5e-5, weight_cap_factor=3.0):
        """W_csr: the RateModel's live weight matrix, already in [post, pre]
        orientation (row=post, col=pre) and row-normalized. We mutate its .data
        array in place for the identified KC->MBON synapses only.
        """
        self.trace_decay = trace_decay
        self.lr = lr

        kc_idx = np.asarray(kc_idx, dtype=np.int64)
        mbon_idx = np.asarray(mbon_idx, dtype=np.int64)
        kc_set = set(kc_idx.tolist())
        mbon_set = set(mbon_idx.tolist())

        row_of_nnz = np.repeat(np.arange(W_csr.shape[0]), np.diff(W_csr.indptr))
        col_of_nnz = W_csr.indices

        is_mbon_row = np.isin(row_of_nnz, mbon_idx)
        is_kc_col = np.isin(col_of_nnz, kc_idx)
        plastic_mask = is_mbon_row & is_kc_col
        self.flat_idx = np.where(plastic_mask)[0]
        self.plastic_kc_col = col_of_nnz[self.flat_idx]
        self.original_weight = W_csr.data[self.flat_idx].copy()
        self.weight_cap = np.abs(self.original_weight) * weight_cap_factor

        self.N = W_csr.shape[0]
        self.kc_trace = np.zeros(self.N, dtype=np.float32)

        print(f"[plasticity] {len(self.flat_idx):,} plastic KC->MBON synapses "
              f"({len(kc_set):,} KCs, {len(mbon_set):,} MBONs)")

    def update_trace(self, r: np.ndarray):
        self.kc_trace = self.kc_trace * self.trace_decay + r * (1 - self.trace_decay)

    def apply_dopamine(self, W_csr: sp.csr_matrix, pam_signal: float, ppl1_signal: float):
        """pam_signal/ppl1_signal: scalar pulse magnitudes for this tick (0 if no
        reward/punishment event). Depresses/potentiates the plastic KC->MBON
        synapses in proportion to each KC's recent (trace) activity.

        Multiplicative (proportional) rather than additive, since row-normalized
        weights here are tiny (~1e-3) and vary a lot in scale - an additive delta
        sized for a "typical" weight would either do nothing to small ones or wipe
        out others in a single event. A proportional update scales with whatever
        the synapse's current weight already is, and the per-tick factor is
        clamped so one event can only move a synapse by a bounded fraction.
        """
        if pam_signal == 0.0 and ppl1_signal == 0.0:
            return
        factor = 1.0 + self.lr * (pam_signal - ppl1_signal) * self.kc_trace[self.plastic_kc_col]
        factor = np.clip(factor, 0.5, 2.0)  # bound how much a single event can move a synapse
        w = W_csr.data[self.flat_idx] * factor
        w = np.clip(w, 0.0, self.weight_cap)
        W_csr.data[self.flat_idx] = w

    def diagnostics(self, W_csr: sp.csr_matrix) -> dict:
        current = W_csr.data[self.flat_idx]
        rel_change = (current - self.original_weight) / (np.abs(self.original_weight) + 1e-6)
        return {
            "mean_weight": float(current.mean()),
            "mean_abs_rel_change": float(np.abs(rel_change).mean()),
            "max_abs_rel_change": float(np.abs(rel_change).max()),
        }
