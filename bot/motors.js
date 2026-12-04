const config = require('./config')
const { checkHeadroom } = require('./sensors')

let lastJumpAt = 0
let forwardCommitUntil = 0
let commitYaw = null

let wedgeBackoffUntil = 0
let wedgeKickYaw = null
let wedgeStreak = 0
let lastWedgeAt = 0

// General "am I actually going anywhere" watchdog - runs whenever forward is
// being pushed at all (brain-decided OR jump-commit), not just during a jump.
// Earlier version only checked progress during a committed jump, so walking
// straight into a wall with no jump attempt was never detected as stuck.
let progressTrackPos = null
let progressTrackStart = 0

const JUMP_COOLDOWN_MS = 600 // roughly one Minecraft jump arc; avoids depending on
// bot.entity.onGround, which reads unreliably/flickers false while pressed against
// an obstacle at this polling rate even when not actually airborne
const STUCK_CHECK_MS = 700     // how long to push forward before judging progress
const STUCK_DISTANCE = 0.4     // blocks - below this after STUCK_CHECK_MS means stuck
const WEDGE_BACKOFF_MS = 500
const WEDGE_STREAK_RESET_MS = 5000 // no wedge for this long -> treat next one as fresh

function triggerKlinokinesis(bot, now) {
  // Klinokinesis: a real strategy simple nervous systems use for exactly this
  // situation (stuck against a symmetric-looking obstacle where the brain's own
  // left/right signal is too weak or too consistent to pick a clearly different
  // heading - a straight fence looks the same fifteen degrees either way, so the
  // same tiny turn just walks back into the same spot). Kick to a substantial
  // random heading instead of relying on the brain's own (in this situation,
  // uninformative) turn signal - a body-level reflex, not a "detect fence, walk
  // away" rule wired to any specific block type.
  wedgeStreak = now - lastWedgeAt > WEDGE_STREAK_RESET_MS ? 1 : wedgeStreak + 1
  lastWedgeAt = now
  const kickRange = Math.min(180, 60 + wedgeStreak * 30) // escalate if it keeps failing
  const kickDeg = (Math.random() < 0.5 ? -1 : 1) * (kickRange / 2 + Math.random() * kickRange / 2)
  wedgeKickYaw = bot.entity.yaw + (kickDeg * Math.PI) / 180
  wedgeBackoffUntil = now + WEDGE_BACKOFF_MS

  forwardCommitUntil = 0
  progressTrackPos = null

  bot.setControlState('forward', false)
  bot.setControlState('back', true)
  bot.setControlState('jump', false)
  bot.setControlState('left', false)
  bot.setControlState('right', false)
  bot.look(wedgeKickYaw, bot.entity.pitch, true)
}

// Always explicitly sets every relevant control state each tick (not just changed
// ones) so a stuck-on state can't survive a connection hiccup or dropped message.
async function applyMotorCommand(bot, motor, logger) {
  const { forward, turn, jump, backward } = motor

  if (logger) logger.logMotor(motor, config.dryRun)
  if (config.dryRun) return

  const now = Date.now()

  // Wedge backoff in progress - force backward at the kicked heading and skip
  // everything else until it clears.
  if (now < wedgeBackoffUntil) {
    bot.setControlState('forward', false)
    bot.setControlState('back', true)
    bot.setControlState('jump', false)
    bot.setControlState('left', false)
    bot.setControlState('right', false)
    if (wedgeKickYaw !== null) bot.look(wedgeKickYaw, bot.entity.pitch, true)
    return
  }

  // The brain's "jump" signal is a persistent urge, not a single keypress - only
  // actually act on it as a discrete hop, throttled to roughly one jump arc, and
  // only when there's headroom to gain anything from it. Otherwise holding jump
  // continuously under a low ceiling (e.g. tree leaves) turns into a stuck, jittery
  // bounce in place rather than a clean jump - a body-level constraint on how the
  // signal gets actuated, not the brain's decision being overridden.
  let doJump = false
  if (jump && now - lastJumpAt > JUMP_COOLDOWN_MS) {
    doJump = await checkHeadroom(bot)
    if (doJump) {
      lastJumpAt = now
      // Commit to forward motion (and facing direction) for the jump's duration:
      // climbing a full block needs forward held straight through the whole arc,
      // and the brain re-decides forward/backward/turn every ~150ms from noisy,
      // fast-changing sensory input - without this, a jump gets interrupted or
      // steered mid-arc and the bot ends up wedged against/inside the block
      // instead of landing on top.
      forwardCommitUntil = now + JUMP_COOLDOWN_MS
      commitYaw = bot.entity.yaw
    }
  }

  const committed = now < forwardCommitUntil
  const applyForward = committed || (!!forward && !backward)

  // Progress watchdog: independent of whether a jump is involved. Tracks a
  // rolling window from the moment forward starts being pushed; if we haven't
  // gone anywhere after STUCK_CHECK_MS, back off and reorient instead of
  // continuing to push into the same spot indefinitely.
  if (applyForward) {
    if (!progressTrackPos) {
      progressTrackPos = bot.entity.position.clone()
      progressTrackStart = now
    } else if (now - progressTrackStart > STUCK_CHECK_MS) {
      const progress = bot.entity.position.distanceTo(progressTrackPos)
      if (progress < STUCK_DISTANCE) {
        triggerKlinokinesis(bot, now)
        return
      }
      progressTrackPos = bot.entity.position.clone()
      progressTrackStart = now
    }
  } else {
    progressTrackPos = null
  }

  bot.setControlState('jump', doJump)
  bot.setControlState('forward', applyForward)
  bot.setControlState('back', !committed && !!backward)
  bot.setControlState('left', false)
  bot.setControlState('right', false)

  if (committed) {
    // Frozen heading for the duration of the committed jump - see comment above.
    bot.look(commitYaw, bot.entity.pitch, true)
  } else {
    const clampedTurnDeg = Math.max(-config.maxYawDeltaPerTickDeg || -25, Math.min(config.maxYawDeltaPerTickDeg || 25, turn))
    const newYaw = bot.entity.yaw + (clampedTurnDeg * Math.PI) / 180
    bot.look(newYaw, bot.entity.pitch, true)
  }
}

function clearAllControls(bot) {
  bot.setControlState('forward', false)
  bot.setControlState('back', false)
  bot.setControlState('left', false)
  bot.setControlState('right', false)
  bot.setControlState('jump', false)
  bot.setControlState('sprint', false)
}

module.exports = { applyMotorCommand, clearAllControls }
