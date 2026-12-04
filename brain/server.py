"""Runs the live brain: loads the connectome artifacts once, then serves two
WebSocket endpoints:
  - port 8765 (control): one bot tick = one recv sensory JSON / send motor JSON
  - port 8766 (viz): broadcasts region-mean activity (and optionally full activity)
    to any connected visualization clients, at config.VIZ_BROADCAST_HZ.

No task logic lives here - only sensory injection, dynamics, and motor decoding.
"""
import asyncio
import json
import struct

import numpy as np
import pandas as pd
import scipy.sparse as sp
import websockets
import websockets.exceptions
from scipy.spatial import cKDTree

import config
from dynamics import RateModel
from plasticity import MushroomBodyLearning

VIZ_MODE_REGIONS = "regions"
VIZ_MODE_FULL = "full"


class Brain:
    def __init__(self):
        print("[server] loading artifacts ...")
        self.W = sp.load_npz(config.DERIVED_DIR / "adjacency.npz")
        self.neurons = pd.read_parquet(config.DERIVED_DIR / "neuron_index.parquet")
        self.model = RateModel(self.W, tau=config.TAU, dt_sub=config.DT_SUB, gain=config.GAIN, r_max=config.R_MAX)

        self.visual = {}
        self.trees = {}
        for side in ["left", "right"]:
            z = np.load(config.DERIVED_DIR / f"visual_{side}.npz")
            self.visual[side] = {"row_index": z["row_index"], "coords2d": z["coords2d"], "mins": z["mins"], "maxs": z["maxs"]}
            self.trees[side] = cKDTree(z["coords2d"])

        self.descending = {side: np.load(config.DERIVED_DIR / f"descending_{side}.npy") for side in ["left", "right"]}

        with open(config.DERIVED_DIR / "dn_named.json") as f:
            self.dn_named = json.load(f)

        with open(config.DERIVED_DIR / "secondary_sensory.json") as f:
            secondary = json.load(f)
        self.mechanosensory_idx = np.array(secondary.get("mechanosensory", []), dtype=np.int64)

        with open(config.DERIVED_DIR / "learning_sets.json") as f:
            learning_sets = json.load(f)
        self.pam_idx = np.array(learning_sets["pam_reward"], dtype=np.int64)
        self.ppl1_idx = np.array(learning_sets["ppl1_punishment"], dtype=np.int64)
        self.learning = MushroomBodyLearning(self.model.W, learning_sets["kenyon_cells"], learning_sets["mbon"])

        # Neuron 3D positions for the point-cloud viz, in row_index order, centered
        # and scaled client-side (units are the EM reconstruction's native scale,
        # not meaningful in isolation - the browser normalizes to its own scene).
        pos_path = config.DERIVED_DIR / "neuron_positions.f32"
        self.positions_f32 = np.fromfile(pos_path, dtype=np.float32)
        assert self.positions_f32.size == self.W.shape[0] * 3, "neuron_positions.f32 size mismatch"

        # Edge list (pre, post) for the "show communication" viz - self.W here is
        # still in the original [pre, post] orientation as built by
        # build_adjacency.py (the transpose for correct dynamics happens only
        # inside RateModel, on its own private copy).
        coo = self.W.tocoo()
        self.edge_pre = coo.row.astype(np.int32)
        self.edge_post = coo.col.astype(np.int32)

        self.regions = sorted(self.neurons.primary_region.unique().tolist())
        self.region_row_indices = {
            region: self.neurons.index[self.neurons.primary_region == region].to_numpy()
            for region in self.regions
        }
        # Per-neuron region id (index into self.regions), row_index order, for the
        # point-cloud viz's "color by region" mode + legend.
        region_to_id = {name: i for i, name in enumerate(self.regions)}
        self.region_ids_i32 = self.neurons.primary_region.map(region_to_id).to_numpy(dtype=np.int32)

        print(f"[server] ready. N={self.W.shape[0]:,}, nnz={self.W.nnz:,}, regions={self.regions}")

    def translate_sensory_to_I_ext(self, msg: dict) -> np.ndarray:
        N = self.W.shape[0]
        I_ext = np.zeros(N, dtype=np.float32)

        visual_samples = msg.get("visual", [])
        max_view_distance = config.MAX_VIEW_DISTANCE

        by_side = {"left": [], "right": []}
        for s in visual_samples:
            yaw_deg = s["yawOffsetDeg"]
            pitch_deg = s["pitchOffsetDeg"]
            side = "left" if yaw_deg < 0 else "right"
            # Normalize raycast angle offsets into the same [-1, 1] frame used for
            # the retinotopic projection bounds (documented simplification - the
            # bot's forward raycast cone stands in for the fly's near-panoramic eye).
            az = np.clip(yaw_deg / 60.0, -1.0, 1.0)
            el = np.clip(pitch_deg / 30.0, -1.0, 1.0)
            distance = s.get("distance", max_view_distance)
            intensity = max(0.0, 1.0 - distance / max_view_distance)
            by_side[side].append((az, el, intensity))

        base_current = 15.0
        for side, samples in by_side.items():
            if not samples:
                continue
            pts = np.array([(a, e) for a, e, _ in samples])
            intensities = np.array([i for _, _, i in samples])
            row_index = self.visual[side]["row_index"]
            _, nn_idx = self.trees[side].query(pts, k=3)
            if nn_idx.ndim == 1:
                nn_idx = nn_idx[:, None]
            for sample_i in range(len(samples)):
                for neighbor in nn_idx[sample_i]:
                    I_ext[row_index[neighbor]] += base_current * intensities[sample_i]

        # Mechanosensory channel: a real sensory modality (leg/antennal touch and
        # proprioception in the actual fly) standing in for two cues vision alone
        # doesn't provide - walking into something solid, and losing ground contact
        # underfoot. Undifferentiated injection into the whole population for now
        # (no verified sub-classification of touch vs. proprioceptive cell types to
        # split them further) - whatever the real downstream wiring does with a
        # strong tactile-like signal is left to the connectome, not hand-decoded here.
        if len(self.mechanosensory_idx) and (msg.get("collided") or msg.get("groundAhead") is False):
            I_ext[self.mechanosensory_idx] += config.MECHANOSENSORY_CURRENT

        # Reward/punishment channels for the mushroom body learning circuit (see
        # plasticity.py). Injected into the real PAM/PPL1 neurons too, not just
        # used for the learning rule, so a reward/punishment tick is visible in
        # the live activity/viz exactly like any other sensory event.
        health_drop = float(msg.get("healthDrop", 0) or 0)
        height_gain = float(msg.get("heightGain", 0) or 0)
        pam_signal = config.PAM_REWARD_CURRENT if msg.get("beefIncreased") else 0.0
        pam_signal += config.PAM_REWARD_PER_HEIGHT_CHANGE * height_gain
        ppl1_signal = config.PPL1_PUNISH_PER_HP * health_drop
        if msg.get("stuck"):
            ppl1_signal += config.PPL1_PUNISH_STUCK
        if pam_signal and len(self.pam_idx):
            I_ext[self.pam_idx] += pam_signal
            print(f"[dopamine] PAM (reward) pulse: {pam_signal:.1f}")
        if ppl1_signal and len(self.ppl1_idx):
            I_ext[self.ppl1_idx] += ppl1_signal
            print(f"[dopamine] PPL1 (punishment) pulse: {ppl1_signal:.1f}")
        self._last_dopamine = (pam_signal, ppl1_signal)

        return I_ext

    def decode_motor(self) -> dict:
        r = self.model.r
        left_idx = self.descending["left"]
        right_idx = self.descending["right"]

        forward_raw = float(np.concatenate([r[left_idx], r[right_idx]]).mean())
        turn_raw = float(r[left_idx].mean() - r[right_idx].mean())

        dnp01 = self.dn_named.get("DNp01", {})
        dnp01_activity = 0.0
        if "left" in dnp01 and "right" in dnp01:
            dnp01_activity = float((r[dnp01["left"]] + r[dnp01["right"]]) / 2)
        dn_pop_max = float(r[np.concatenate([left_idx, right_idx])].max())
        # OR both signals: DNp01 specifically (real giant-fiber escape neuron) or any
        # descending neuron spiking hard - either is a legitimate biological trigger
        # for a jump/escape-type motor response, and DNp01 alone may just not be the
        # neuron this particular mechanosensory population happens to drive strongly.
        jump = bool(dnp01_activity > config.JUMP_THRESH or dn_pop_max > config.JUMP_THRESH)
        self._last_jump_diag = {"dnp01": dnp01_activity, "dn_pop_max": dn_pop_max}

        forward = bool(forward_raw > config.FORWARD_THRESH)
        turn = float(np.clip(turn_raw, -1.0, 1.0)) * config.MAX_YAW_DELTA_PER_TICK_DEG

        # MDN (moonwalker descending neurons, real backward-walking drive in flies)
        # - when active, drives backward walking instead of forward. Added after a
        # live session showed the bot just repeatedly walking into the same fence:
        # turning alone wasn't enough to escape a bounded enclosure, and vanilla
        # Minecraft fences can't be jumped over regardless of jump signal strength.
        mdn = self.dn_named.get("MDN", {"left": [], "right": []})
        mdn_idx = np.array(mdn.get("left", []) + mdn.get("right", []), dtype=np.int64)
        mdn_activity = float(r[mdn_idx].mean()) if len(mdn_idx) else 0.0
        backward = bool(mdn_activity > config.BACKWARD_THRESH)
        if backward:
            forward = False

        return {
            "forward": forward, "turn": turn, "jump": jump, "backward": backward,
            "forward_raw": forward_raw, "turn_raw": turn_raw,
            "dnp01": dnp01_activity, "dn_pop_max": dn_pop_max, "mdn": mdn_activity,
        }

    def region_activity(self) -> dict:
        r = self.model.r
        activity = {region: float(r[idx].mean()) if len(idx) else 0.0 for region, idx in self.region_row_indices.items()}
        # Explicit pseudo-regions for the two populations decode_motor() actually reads,
        # in addition to their anatomical primary_region grouping above - this is the
        # single most meaningful signal to watch live (it's literally the motor output).
        activity["descending_l"] = float(r[self.descending["left"]].mean()) if len(self.descending["left"]) else 0.0
        activity["descending_r"] = float(r[self.descending["right"]].mean()) if len(self.descending["right"]) else 0.0
        return activity

    def active_edges(self, top_k=150) -> np.ndarray:
        """Edges out of the top_k currently most active neurons - a real (if
        necessarily partial, given ~15M total edges) sample of 'who is signaling
        whom' right now, for the point-cloud viz's connection lines. Not a
        traffic/flow simulation - just this tick's most active senders' real
        outgoing wiring."""
        r = self.model.r
        if top_k >= len(r):
            active = np.arange(len(r))
        else:
            active = np.argpartition(r, -top_k)[-top_k:]
        active_mask = np.zeros(len(r), dtype=bool)
        active_mask[active] = True
        edge_mask = active_mask[self.edge_pre]
        return np.stack([self.edge_pre[edge_mask], self.edge_post[edge_mask]], axis=1).astype(np.int32)


brain = Brain()
viz_clients = set()


async def control_handler(ws):
    print("[server] bot connected on control channel")
    try:
        async for raw in ws:
            msg = json.loads(raw)
            I_ext = brain.translate_sensory_to_I_ext(msg)
            # model.step() is a synchronous, CPU-bound sparse matvec loop - run it in a
            # worker thread so it doesn't block the asyncio event loop for its whole
            # duration. Without this, a continuously-connected bot starves every other
            # coroutine (new connections, like the viz client, never get their
            # WebSocket handshake serviced - discovered live when the point-cloud viz
            # couldn't connect at all while the bot was running).
            await asyncio.to_thread(brain.model.step, I_ext, config.N_SUBSTEPS)
            brain.learning.update_trace(brain.model.r)
            pam_signal, ppl1_signal = getattr(brain, "_last_dopamine", (0.0, 0.0))
            if pam_signal or ppl1_signal:
                brain.learning.apply_dopamine(brain.model.W, pam_signal, ppl1_signal)
            motor = brain.decode_motor()
            await ws.send(json.dumps(motor))
    except websockets.exceptions.ConnectionClosed:
        # The bot can drop mid-exchange (network hiccup, keepalive ping timeout
        # if a tick took unusually long) - the reply to whatever tick was in
        # flight is simply lost; the bot's own wsClient reconnects and the next
        # tick picks up cleanly. Not fatal, so log plainly instead of a traceback.
        pass
    print("[server] bot disconnected from control channel")


# Binary viz frame tags (4-byte little-endian uint32 header before the payload)
VIZ_TAG_POSITIONS = 1  # float32[N*3]
VIZ_TAG_ACTIVITY = 2   # float32[N]
VIZ_TAG_EDGES = 3      # int32[E*2] (pre0,post0,pre1,post1,...)
VIZ_TAG_REGION_IDS = 4  # int32[N] - index into the "region_names" JSON message


async def viz_handler(ws):
    print("[server] viz client connected")
    viz_clients.add(ws)
    try:
        # Positions/region assignment never change at runtime - send once per
        # connection rather than every broadcast tick.
        await ws.send(struct.pack("<I", VIZ_TAG_POSITIONS) + brain.positions_f32.tobytes())
        await ws.send(struct.pack("<I", VIZ_TAG_REGION_IDS) + brain.region_ids_i32.tobytes())
        await ws.send(json.dumps({"kind": "region_names", "names": brain.regions}))
        async for _ in ws:
            pass
    finally:
        viz_clients.discard(ws)


async def viz_broadcast_loop():
    interval = 1.0 / config.VIZ_BROADCAST_HZ
    while True:
        await asyncio.sleep(interval)
        if not viz_clients:
            continue
        regions_payload = json.dumps({
            "kind": "regions",
            "regions": brain.region_activity(),
            "learning": brain.learning.diagnostics(brain.model.W),
        })
        activity_payload = struct.pack("<I", VIZ_TAG_ACTIVITY) + brain.model.r.astype(np.float32).tobytes()
        # Same reasoning as control_handler's asyncio.to_thread: boolean-indexing a
        # 15M-edge array 8x/sec is enough synchronous CPU work to notice if it runs
        # straight in the event loop.
        edges = await asyncio.to_thread(brain.active_edges)
        edges_payload = struct.pack("<I", VIZ_TAG_EDGES) + edges.tobytes()
        stale = []
        # Iterate a snapshot, not the live set: a viz client can disconnect (and
        # its handler's `finally: viz_clients.discard(ws)` run) during one of the
        # awaited sends below, mutating viz_clients while this loop is still
        # iterating it - "RuntimeError: Set changed size during iteration",
        # observed live, which crashed the whole server since this coroutine is
        # awaited directly by main().
        for client in list(viz_clients):
            try:
                await client.send(regions_payload)
                await client.send(activity_payload)
                await client.send(edges_payload)
            except websockets.exceptions.ConnectionClosed:
                stale.append(client)
        for s in stale:
            viz_clients.discard(s)


async def main():
    async with websockets.serve(control_handler, "localhost", config.CONTROL_WS_PORT):
        # default max_size (1MB) is too small for the ~1.7MB positions frame and
        # the ~557KB activity frames sent close together on this channel
        async with websockets.serve(viz_handler, "localhost", config.VIZ_WS_PORT, max_size=8 * 1024 * 1024):
            print(f"[server] control ws on :{config.CONTROL_WS_PORT}, viz ws on :{config.VIZ_WS_PORT}")
            await viz_broadcast_loop()


if __name__ == "__main__":
    asyncio.run(main())
