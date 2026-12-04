"""Leaky-rate dynamics over the connectome's signed weighted adjacency matrix.

dr/dt = (-r + f(gain * (W @ r) + I_ext)) / tau

Integrated with explicit Euler substeps. This is the only "decision logic" in the
whole project: what the bot does is whatever this dynamics produces from real
sensory injection through the real connectome, decoded from real descending neurons.
"""
import numpy as np
import scipy.sparse as sp


class RateModel:
    def __init__(self, W_pre_post: sp.csr_matrix, tau=0.05, dt_sub=0.01, gain=1.0, r_max=80.0, nonlinearity="relu",
                 normalize_rows=True):
        """W_pre_post: raw signed synapse-count adjacency as built by
        build_adjacency.py, W_pre_post[pre, post] = weight (row = presynaptic
        neuron, column = postsynaptic) - verified empirically: sensory (visual)
        neurons have much larger row-sums than column-sums (27.7 vs 6.3 mean abs
        weight), consistent with them being almost purely presynaptic within the
        brain. dr/dt needs each neuron's *incoming* drive, i.e. sum over
        presynaptic j of W_pre_post[j, k] * r[j] = (W_pre_post.T @ r)[k] - so we
        transpose once here and do all normalization/matvecs in that orientation.
        (An earlier version skipped this transpose and used W_pre_post directly,
        which silently ran every signal backwards through the connectome - caught
        by inspecting a live visualization, not by any of the offline tests, since
        a linear recurrent system still produces *some* plausible-looking dynamics
        run backwards.)

        Raw synapse counts span ~5 orders of magnitude in total incoming drive per
        neuron (median row abs-sum ~226, max ~99,871 in the FlyWire v783 proofread
        subset) - using them unnormalized makes any single global gain either
        saturate high-in-degree neurons instantly or leave low-in-degree ones dead.
        normalize_rows scales each (now incoming-drive) row by 1/sum(|row|) so a
        neuron's total synaptic drive is comparable regardless of how many
        presynaptic partners/synapses it happens to have; gain then controls
        overall recurrent coupling strength as a single tunable knob. Set False to
        use raw synapse-count weights as-is.
        """
        W = W_pre_post.T.tocsr().astype(np.float32)  # now W[post, pre] - row = incoming
        if normalize_rows:
            row_abs_sum = np.asarray(np.abs(W).sum(axis=1)).flatten()
            row_abs_sum[row_abs_sum == 0] = 1.0
            W = sp.diags(1.0 / row_abs_sum) @ W
        self.W = W.tocsr().astype(np.float32)
        self.N = W.shape[0]
        self.r = np.zeros(self.N, dtype=np.float32)
        self.tau = tau
        self.dt_sub = dt_sub
        self.gain = gain
        self.r_max = r_max
        if nonlinearity == "relu":
            self.f = lambda x: np.maximum(x, 0.0, dtype=np.float32)
        elif nonlinearity == "softplus":
            self.f = lambda x: np.log1p(np.exp(np.clip(x, -30, 30))).astype(np.float32)
        else:
            raise ValueError(f"unknown nonlinearity: {nonlinearity}")

    def reset(self):
        self.r[:] = 0.0

    def step(self, I_ext: np.ndarray, n_substeps: int = 10) -> np.ndarray:
        for _ in range(n_substeps):
            total_input = self.gain * (self.W @ self.r) + I_ext
            drdt = (-self.r + self.f(total_input)) / self.tau
            self.r = self.r + self.dt_sub * drdt
            np.clip(self.r, 0.0, self.r_max, out=self.r)
        return self.r

    def diagnostics(self) -> dict:
        return {
            "mean": float(self.r.mean()),
            "max": float(self.r.max()),
            "frac_saturated": float((self.r > 0.99 * self.r_max).mean()),
            "frac_zero": float((self.r <= 1e-6).mean()),
            "has_nan": bool(np.isnan(self.r).any()),
        }
