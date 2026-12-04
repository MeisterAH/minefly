# minefly

**A real fruit-fly brain plays Minecraft.** (made with claude)

minefly uses the complete *Drosophila* whole-brain connectome (FlyWire v783, ~139,000 neurons and their real synaptic
connections) as the only decision logic for a Minecraft player. Real sensory neurons go in, real descending (motor)
neurons come out, and the real synaptic weights decide everything in between. There is no pathfinding, no scripted
goal and no hand-written behaviour: whatever the bot does emerges from the wiring of the fly's brain.

<!-- TODO: add a GIF/screenshot of the bot and the live brain visualization here -->

## How it works

```
Minecraft  ──sensors──▶  bot (Node, mineflayer)  ──WebSocket──▶  brain (Python)
   ▲                                                                │
   └──────────────motor commands {forward, turn, jump}◀─────────────┘
```

- **Vision:** a raycast grid in front of the bot is mapped onto the fly's real photoreceptor neurons by their
  retinotopic position, derived from each neuron's own 3D anatomy (PCA), not from a hand-made mapping.
- **Touch:** collisions and "no ground ahead" drive 2,668 real mechanosensory neurons.
- **Brain dynamics:** a leaky rate model (`dr/dt = (-r + relu(gain·W·r + I)) / τ`) runs over the signed, weighted
  139k × 139k sparse connectivity matrix (ACh excitatory, GABA/Glu inhibitory).
- **Motor output:** decoded from real descending neurons: left/right activity difference → turning, mean activity
  → walking forward, the Giant Fiber (DNp01) → jump/escape, the "moonwalker" neurons (MDN) → walking backward.
- **Learning:** the only place weights change is the real fly learning circuit: Kenyon cell → MBON synapses in the
  mushroom body, modulated by the real reward (PAM) and punishment (PPL1) dopamine neurons. Picking up beef is a
  reward; losing health is a punishment.
- **Live visualization:** `viz/index.html` shows brain-region activity in real time.

Details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · known issues and limits: [`docs/RISKS.md`](docs/RISKS.md)

## Tech stack

Python (NumPy, SciPy sparse matrices, pandas, WebSockets) · Node.js ([mineflayer](https://github.com/PrismarineJS/mineflayer)) · plain HTML/JS visualization

## Setup

The connectome data (~1.1 GB download, ~2.4 GB after processing) is not part of this repository; `fetch_data.py`
downloads it from the public FlyWire releases (no login needed).

```bash
# Brain (Python)
cd brain
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 fetch_data.py        # downloads the FlyWire v783 data
python3 inspect_data.py      # verifies the data assumptions (run this first)
python3 build_adjacency.py   # builds adjacency.npz, neuron_index.parquet
python3 build_index_sets.py  # builds visual/descending neuron sets, retinotopy
python3 offline_test.py      # checks the dynamics with synthetic input, no Minecraft needed

# Bot (Node)
cd ../bot
npm install
```

Set your Minecraft server (`host`, `port`, `version`) in `bot/config.js`.

## Running

```bash
./scripts/run_dev.sh
```

Then open `viz/index.html` in a browser to watch the brain activity live.

- `bot/config.js` starts with `dryRun: true`: motor commands are only logged, not applied. Switch to `false` once
  you have watched a dry run.
- Type `stop` + Enter or press Ctrl+C to halt immediately. An automatic emergency stop also triggers on large health
  loss or falls.

## Credits

Connectome data: FlyWire Consortium, *Neuronal wiring diagram of an adult brain* (Dorkenwald et al., Nature 2024)
and *Whole-brain annotation and multi-connectome cell typing* (Schlegel et al., Nature 2024).
