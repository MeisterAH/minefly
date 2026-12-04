"""Synthetic-input sanity harness for the RateModel - no Minecraft involved.

Injects a moving Gaussian "bright spot" over each eye's (azimuth, elevation) grid
and checks the network doesn't blow up or stay dead, and that descending activity
responds to the sweep. Also broadcasts to the viz websocket if server-side pieces
are running standalone (see run_offline_with_viz below), so tuning is visual.

Usage: python3 offline_test.py [--gain G] [--tau T] [--ticks N]
"""
import argparse
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

import config
from dynamics import RateModel


def load_artifacts():
    W = sp.load_npz(config.DERIVED_DIR / "adjacency.npz")
    neurons = pd.read_parquet(config.DERIVED_DIR / "neuron_index.parquet")

    visual = {}
    for side in ["left", "right"]:
        z = np.load(config.DERIVED_DIR / f"visual_{side}.npz")
        visual[side] = {"row_index": z["row_index"], "coords2d": z["coords2d"]}

    descending = {side: np.load(config.DERIVED_DIR / f"descending_{side}.npy") for side in ["left", "right"]}

    with open(config.DERIVED_DIR / "dn_named.json") as f:
        dn_named = json.load(f)

    return W, neurons, visual, descending, dn_named


def gaussian_input(coords2d: np.ndarray, center, sigma=0.4, amplitude=20.0) -> np.ndarray:
    d2 = ((coords2d[:, 0] - center[0]) ** 2 + (coords2d[:, 1] - center[1]) ** 2)
    return amplitude * np.exp(-d2 / (2 * sigma ** 2))


def run(gain, tau, dt_sub, n_substeps, ticks):
    W, neurons, visual, descending, dn_named = load_artifacts()
    N = W.shape[0]
    model = RateModel(W, tau=tau, dt_sub=dt_sub, gain=gain, r_max=config.R_MAX)

    left_idx = descending["left"]
    right_idx = descending["right"]

    history = []
    fail = None

    for t in range(ticks):
        # Sweep: first phase left-only pulse, then a left->right sweep.
        phase = t / max(ticks - 1, 1)
        center_x = -1.0 + 2.0 * phase  # sweeps from left (-1) to right (+1)

        I_ext = np.zeros(N, dtype=np.float32)
        for side in ["left", "right"]:
            coords2d = visual[side]["coords2d"]
            row_index = visual[side]["row_index"]
            I_ext[row_index] += gaussian_input(coords2d, center=(center_x, 0.0))

        r = model.step(I_ext, n_substeps=n_substeps)
        diag = model.diagnostics()

        left_mean = float(r[left_idx].mean())
        right_mean = float(r[right_idx].mean())
        history.append({"t": t, "center_x": center_x, "left_dn": left_mean, "right_dn": right_mean, **diag})

        if diag["has_nan"]:
            fail = "NaN encountered"
            break
        if diag["frac_saturated"] > 0.5:
            fail = f"runaway: frac_saturated={diag['frac_saturated']:.2f} at t={t}"
            break

    if fail:
        print(f"[offline_test] FAIL: {fail}")
        return False, history

    pop_means = [h["mean"] for h in history[len(history) // 2:]]
    if all(m <= 1e-6 for m in pop_means):
        print("[offline_test] FAIL: population mean stayed at 0 after warmup (dead network)")
        return False, history

    left_dn = np.array([h["left_dn"] for h in history])
    right_dn = np.array([h["right_dn"] for h in history])
    responded = (left_dn.std() > 1e-3) or (right_dn.std() > 1e-3)
    if not responded:
        print("[offline_test] FAIL: descending neurons did not respond to changing visual input")
        return False, history

    print("[offline_test] PASS")
    print(f"  final diagnostics: {history[-1]}")
    print(f"  left_dn range: [{left_dn.min():.3f}, {left_dn.max():.3f}], right_dn range: [{right_dn.min():.3f}, {right_dn.max():.3f}]")
    return True, history


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gain", type=float, default=config.GAIN)
    ap.add_argument("--tau", type=float, default=config.TAU)
    ap.add_argument("--dt-sub", type=float, default=config.DT_SUB)
    ap.add_argument("--n-substeps", type=int, default=config.N_SUBSTEPS)
    ap.add_argument("--ticks", type=int, default=200)
    args = ap.parse_args()

    ok, _ = run(args.gain, args.tau, args.dt_sub, args.n_substeps, args.ticks)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
