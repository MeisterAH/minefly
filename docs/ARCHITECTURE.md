# Architecture

Two local processes bridged over local WebSockets.

## brain/ (Python)

Loads the FlyWire v783 connectome once at startup:
- `adjacency.npz`: signed, weighted sparse CSR matrix, N x N (N = proofread
  neurons present in both the annotation table and the proofread root-id
  list, ~139k). Weight = synapse_count * sign(presynaptic neuron's top_nt),
  ACh=+1, GABA/Glu=-1 (standard connectome-model convention), other
  transmitters default +1 (configurable in `config.py`).
- `neuron_index.parquet`: dense row_index <-> root_id, joined with annotation
  columns (flow, super_class, cell_class, side, top_nt, primary_region, ...).
- `visual_left.npz` / `visual_right.npz`: for each visual (photoreceptor)
  afferent neuron on that side, its approximate retinotopic (azimuth,
  elevation) coordinate, derived via PCA on the neuron's own 3D anatomical
  position (see `retinotopy.py`) - not a hand-designed mapping.
- `descending_left.npy` / `descending_right.npy`: row indices of descending
  (motor) neurons per side.
- `dn_named.json`: row indices of literature-identified neurons (DNp09 =
  forward-walking drive, DNp01 = Giant Fiber / escape) if present.

`dynamics.py`'s `RateModel` runs a leaky-rate ODE
(`dr/dt = (-r + relu(gain*(W@r) + I_ext)) / tau`) via sparse matvecs, stepped
with a few explicit Euler substeps per control tick.

`server.py` serves:
- port 8765 (control): one WebSocket message round-trip per bot control tick.
  Incoming sensory JSON -> `translate_sensory_to_I_ext` (raycast samples
  nearest-neighbor-matched via a KD-tree to visual neurons in (az,el) space,
  distance-scaled injected current; plus a mechanosensory channel - real
  mechanosensory neurons, 2668 of them - driven by `collided` (bumped into
  something) or `groundAhead=false` (ground about to disappear underfoot),
  added after live testing showed vision alone doesn't react to either) ->
  `model.step()` -> `decode_motor()` (forward = mean descending activity,
  turn = left-minus-right descending mean, jump = DNp01 activity OR any
  descending neuron spiking hard over threshold, backward = MDN - moonwalker
  descending neurons, real backward-walking drive - activity over threshold,
  overriding forward. MDN was added after a live session showed the bot just
  repeatedly walking into the same fence forever: turning alone couldn't
  escape a bounded enclosure, and fences can't be jumped over in vanilla
  Minecraft regardless of jump strength) -> motor JSON reply.
- port 8766 (viz): broadcasts per-region mean activity to any connected
  visualization client, decoupled from the control channel's latency budget.

`plasticity.MushroomBodyLearning` is the one place weights actually change,
scoped to mirror the real fly learning circuit rather than being a generic
add-on: real Kenyon cells (5,177) -> MBON (96) synapses, modulated by two
real dopaminergic clusters - PAM (307 neurons, appetitive/reward) and PPL1
(16 neurons, aversive/punishment), matching the literature exactly. Every
control tick, `translate_sensory_to_I_ext` checks the bot's reported
`beefIncreased` (new raw/cooked beef in inventory - PAM pulse) and
`healthDrop` (HP lost since last tick, scaled - PPL1 pulse), injects those
into the real PAM/PPL1 neurons (visible in the activity broadcast like any
other sensory event), and `apply_dopamine` nudges the plastic synapses
proportionally to each Kenyon cell's recent activity trace. See
`plasticity.py`'s docstring for the real caveats (no anatomical compartment
map, so reward/punishment act globally rather than per-compartment; a
simplified bidirectional rule rather than the literal depression-only
mechanism).

## bot/ (Node, mineflayer)

`index.js` connects to the real server and, once spawned, runs a tick loop
paced by its own request/reply to the brain (not an independent timer, to
avoid clock drift):
1. `sensors.js` samples a raycast grid ("visual field"), nearby entities,
   health/food, a collision heuristic, and `checkGroundAhead` (a short
   downward raycast ahead of the bot's feet - proprioceptive-like "is there
   still ground here" cue vision alone doesn't provide).
2. Sends that as JSON to the brain over `wsClient.js`, awaits the motor reply
   (with a timeout - skips the update rather than blocking on a slow tick).
3. `motors.js` applies `{forward, turn, jump}` via `bot.setControlState` /
   `bot.look`. No pathfinder, no scripted goals - whatever the brain decodes
   is what happens. One body-level actuation constraint on `jump`: the
   brain's signal is a persistent population-level "urge", not a keypress, so
   it's throttled to one discrete hop per ~600ms (a Minecraft jump arc) and
   only pressed when `checkHeadroom` confirms clearance above - otherwise
   holding jump under a low ceiling just produces a stuck jittery bounce.
   This changes *how* a continuous signal becomes a discrete action, not
   *whether* the brain wanted to jump.

`killSwitch.js` is armed from the very first live test: stdin `stop` or
Ctrl+C clears every control state and disconnects immediately.

`index.js` also carries an automatic safety net for live (non-dry-run)
sessions, since nobody is watching a video feed - only these logs: an
emergency stop (clears controls, disconnects) fires if health drops to <=12,
if a single tick loses more than 3 HP, or if the bot falls more than 5
blocks below its spawn Y. Thresholds were tuned live after a real minor fall
tripped the original zero-tolerance version too eagerly (see `docs/RISKS.md`
#9).

## viz/index.html

A plain local HTML file (not a Claude Artifact - needs raw `ws://localhost`
access that an Artifact's sandbox doesn't allow). Opened directly via
`file://` in a browser; connects to the brain's viz port (8766).
v1: per-region activity bars. v2 (planned, Step 8 of the original plan): a
Three.js 3D point cloud of all ~139k neurons at their real anatomical
position, colored by live activity.
