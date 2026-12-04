const mineflayer = require('mineflayer')
const config = require('./config')
const { sampleVisualField, scanEntities, collisionHeuristic, healthSnapshot, checkGroundAhead, beefCount } = require('./sensors')
const { applyMotorCommand } = require('./motors')
const BrainClient = require('./wsClient')
const { armKillSwitch } = require('./killSwitch')
const Logger = require('./logger')

console.log(`[index] connecting to ${config.host}:${config.port} as ${config.username} (version=${config.version}, dryRun=${config.dryRun})`)

const bot = mineflayer.createBot({
  host: config.host,
  port: config.port,
  username: config.username,
  auth: config.auth,
  version: config.version
})

const brain = new BrainClient(config.wsUrl)
const logger = new Logger()

let lastPos = null
let ticking = false
let initialY = null
let lastHealth = null
let lastBeefCount = null
let emergencyStopped = false

// "Stuck" punishment window: every STUCK_WINDOW_TICKS ticks, check total
// displacement from the start of the window - if it's below the threshold
// (barely moved at all, e.g. wedged in a corner where turning alone keeps
// re-aiming at more of the same fence), fire one punishment pulse and start a
// fresh window. Not literal fly biology like pain/reward - a pragmatic
// "being unable to move is bad" signal added at the user's request, riding on
// the same real PPL1 pathway as health-loss punishment.
const STUCK_WINDOW_TICKS = Math.round(10000 / config.controlTickMs) // ~10s, per user request 2026-09-19
const STUCK_DISTANCE_THRESHOLD = 1.5 // blocks
let stuckWindowStartPos = null
let stuckWindowTicks = 0

// Height-gain reward: only counts landing on genuinely higher ground (e.g.
// climbing onto a block), not the transient up-then-down of a jump in place.
// bot.entity.onGround reads unreliably at this polling rate (flickers false
// even when stationary on solid ground - same issue worked around for the jump
// cooldown), so "settled" is detected from Y staying put across consecutive
// ticks instead of trusting that flag. Rides on the same real PAM pathway as
// the beef reward.
let lastSettledY = null
let stableYTicks = 0
let lastTickY = null
const SETTLE_TICKS = 2
const SETTLE_EPSILON = 0.05

function emergencyStop(reason) {
  if (emergencyStopped) return
  emergencyStopped = true
  console.error(`\n[SAFETY] emergency stop: ${reason}`)
  try {
    require('./motors').clearAllControls(bot)
    bot.quit()
  } catch (e) {}
  process.exit(1)
}

bot.on('error', (e) => console.error('[bot] error:', e.message))
bot.on('kicked', (reason) => console.error('[bot] kicked:', reason))
bot.on('end', (reason) => console.log('[bot] end:', reason))

bot.on('spawn', () => {
  console.log('[bot] spawned at', bot.entity.position)
  initialY = bot.entity.position.y
  lastHealth = bot.health
  lastBeefCount = beefCount(bot)
  lastSettledY = bot.entity.position.y
  lastTickY = bot.entity.position.y
  stuckWindowStartPos = bot.entity.position.clone()
  const below = bot.blockAt(bot.entity.position.offset(0, -1, 0))
  console.log('[debug] block below feet:', below ? below.name : 'null (no block / unloaded chunk)')
  const feet = bot.blockAt(bot.entity.position)
  console.log('[debug] block at feet:', feet ? feet.name : 'null')
  armKillSwitch(bot)
  lastPos = bot.entity.position.clone()
  setInterval(tick, config.controlTickMs)
})

async function tick() {
  if (ticking || emergencyStopped) return // don't overlap ticks if a reply is slow
  ticking = true
  try {
    const visual = await sampleVisualField(bot)
    const entities = scanEntities(bot)
    const health = healthSnapshot(bot)
    const collided = collisionHeuristic(bot, lastPos, bot.controlState ? bot.controlState.forward : false)
    const groundAhead = await checkGroundAhead(bot)
    lastPos = bot.entity.position.clone()

    // Reward/punishment signals for the mushroom body learning circuit: a health
    // drop (aversive, PPL1) or new beef in inventory (appetitive, PAM). Computed
    // here regardless of dryRun/safety state so the brain always sees them.
    const healthDrop = lastHealth !== null ? Math.max(0, lastHealth - health.health) : 0
    const currentBeef = beefCount(bot)
    const beefIncreased = lastBeefCount !== null && currentBeef > lastBeefCount
    lastBeefCount = currentBeef

    const currentY = bot.entity.position.y
    let heightGain = 0
    if (lastTickY !== null && Math.abs(currentY - lastTickY) < SETTLE_EPSILON) {
      stableYTicks++
    } else {
      stableYTicks = 0
    }
    lastTickY = currentY
    if (stableYTicks === SETTLE_TICKS) {
      // just settled onto something - compare against the last settled height
      heightGain = Math.max(0, currentY - lastSettledY)
      lastSettledY = currentY
    }

    stuckWindowTicks++
    let stuck = false
    if (stuckWindowTicks >= STUCK_WINDOW_TICKS) {
      const displacement = bot.entity.position.distanceTo(stuckWindowStartPos)
      stuck = displacement < STUCK_DISTANCE_THRESHOLD
      stuckWindowStartPos = bot.entity.position.clone()
      stuckWindowTicks = 0
    }

    // Visible, immediate log of every reward/punishment event as it's detected -
    // the actual injected PAM/PPL1 magnitude gets computed server-side, but the
    // trigger itself is worth seeing live without digging through the JSON log.
    if (beefIncreased) console.log(`[dopamine] PAM (reward): new beef, count=${currentBeef}`)
    if (healthDrop > 0) console.log(`[dopamine] PPL1 (punishment): lost ${healthDrop} HP`)
    if (heightGain > 0.05) console.log(`[dopamine] PAM (reward): climbed +${heightGain.toFixed(2)} blocks`)
    if (stuck) console.log('[dopamine] PPL1 (punishment): stuck (barely moved for ~10s)')

    const sensory = {
      visual, entities, health, collided, groundAhead,
      yaw: bot.entity.yaw, pitch: bot.entity.pitch,
      posY: bot.entity.position.y, onGround: bot.entity.onGround,
      healthDrop, beefIncreased, heightGain, stuck
    }
    logger.logSensory(sensory)

    // Safety net: relaxed 2026-09-18 at the user's request to death-prevention
    // only, so longer unattended observation is possible without frequent stops
    // over incidental scrapes. Manual kill switch (stdin 'stop'/Ctrl+C) remains
    // the other backstop.
    if (!config.dryRun) {
      if (health.health <= 2) {
        emergencyStop(`health at or below 2 (${health.health}) - about to die`)
        return
      }
    }
    lastHealth = health.health

    const motor = await brain.step(sensory)
    if (motor) {
      await applyMotorCommand(bot, motor, logger)
    }
  } catch (e) {
    console.error('[tick] error:', e.message)
  } finally {
    ticking = false
  }
}
