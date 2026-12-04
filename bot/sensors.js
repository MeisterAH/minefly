const { Vec3 } = require('vec3')
const config = require('./config')

// Samples a grid of raycasts spanning the configured FOV, centered on the bot's
// current look direction. This stands in for the fly's near-panoramic compound-eye
// field of view - a documented simplification, not hidden.
//
// bot.world.raycast is async and resolves to the hit BLOCK itself (with .intersect
// set to the exact hit point, added by the raycast call) or null - not a
// {position, block} wrapper.
async function sampleVisualField(bot) {
  const { fovYawDeg, fovPitchDeg, raycastGridCols, raycastGridRows, maxViewDistance } = config
  const baseYaw = bot.entity.yaw
  const basePitch = bot.entity.pitch
  const eyePos = bot.entity.position.offset(0, bot.entity.height ? bot.entity.height * 0.85 : 1.6, 0)

  const cells = []
  for (let row = 0; row < raycastGridRows; row++) {
    const pitchOffsetDeg = -fovPitchDeg / 2 + (fovPitchDeg * row) / Math.max(raycastGridRows - 1, 1)
    for (let col = 0; col < raycastGridCols; col++) {
      const yawOffsetDeg = -fovYawDeg / 2 + (fovYawDeg * col) / Math.max(raycastGridCols - 1, 1)
      cells.push({ yawOffsetDeg, pitchOffsetDeg })
    }
  }

  const results = await Promise.all(
    cells.map(async ({ yawOffsetDeg, pitchOffsetDeg }) => {
      const yaw = baseYaw + (yawOffsetDeg * Math.PI) / 180
      const pitch = basePitch + (pitchOffsetDeg * Math.PI) / 180

      const dir = new Vec3(
        -Math.sin(yaw) * Math.cos(pitch),
        -Math.sin(pitch),
        -Math.cos(yaw) * Math.cos(pitch)
      )

      let distance = maxViewDistance
      let blockType = null
      try {
        const hitBlock = await bot.world.raycast(eyePos, dir, maxViewDistance)
        if (hitBlock) {
          const hitPoint = hitBlock.intersect || hitBlock.position
          distance = hitPoint.distanceTo(eyePos)
          blockType = hitBlock.name || null
        }
      } catch (e) {
        if (!global.__raycastErrorLogged) {
          global.__raycastErrorLogged = true
          console.error('[sensors] raycast threw (logged once):', e.message, e.stack)
        }
      }

      return { yawOffsetDeg, pitchOffsetDeg, distance, blockType }
    })
  )

  return results
}

function scanEntities(bot, radius = 16) {
  const out = []
  for (const id in bot.entities) {
    const e = bot.entities[id]
    if (!e || e === bot.entity || !e.position) continue
    const dist = e.position.distanceTo(bot.entity.position)
    if (dist > radius) continue
    const dx = e.position.x - bot.entity.position.x
    const dz = e.position.z - bot.entity.position.z
    const bearingDeg = ((Math.atan2(-dx, -dz) * 180) / Math.PI - (bot.entity.yaw * 180) / Math.PI + 540) % 360 - 180
    out.push({
      type: e.type,
      name: e.name || e.username || null,
      distance: dist,
      bearingDeg,
      hostile: e.kind === 'Hostile mobs'
    })
  }
  return out
}

function collisionHeuristic(bot, lastPos, intendedForward) {
  if (!lastPos) return false
  const moved = bot.entity.position.distanceTo(lastPos)
  return intendedForward && moved < 0.02
}

// Checks whether the ground continues a short distance ahead of the bot's feet,
// in its current facing direction - a proxy for the proprioceptive/mechanosensory
// cue a real fly gets from its legs losing contact with a surface, not something
// derivable from the forward-facing "visual field" raycasts alone.
async function checkGroundAhead(bot, aheadDistance = 1.5, maxDrop = 3) {
  const yaw = bot.entity.yaw
  const forward = new Vec3(-Math.sin(yaw), 0, -Math.cos(yaw))
  const feet = bot.entity.position
  const origin = feet.plus(forward.scaled(aheadDistance)).offset(0, 0.1, 0)
  try {
    const hit = await bot.world.raycast(origin, new Vec3(0, -1, 0), maxDrop)
    return hit !== null // true = ground continues, false = drop-off ahead
  } catch (e) {
    return true // unknown -> don't manufacture a false alarm
  }
}

function healthSnapshot(bot) {
  return { health: bot.health, food: bot.food }
}

// Total raw + cooked beef currently held - the reward signal for the mushroom
// body learning circuit. Counts both since either represents "got meat", however
// it arrived (killing a cow isn't wired up yet, so testing may mean the user just
// gives/drops beef near the bot).
function beefCount(bot) {
  return bot.inventory
    .items()
    .filter((item) => item.name === 'beef' || item.name === 'cooked_beef')
    .reduce((sum, item) => sum + item.count, 0)
}

// Checks whether there's clear headroom above the bot to actually gain height from
// a jump - a physical precondition for a jump to do anything useful, not something
// the brain's descending "jump" signal has any way to know about itself.
async function checkHeadroom(bot, clearance = 1.8) {
  const head = bot.entity.position.offset(0, bot.entity.height || 1.8, 0)
  try {
    const hit = await bot.world.raycast(head, new Vec3(0, 1, 0), clearance)
    return hit === null // true = clear, false = something solid right above
  } catch (e) {
    return true
  }
}

module.exports = { sampleVisualField, scanEntities, collisionHeuristic, healthSnapshot, checkGroundAhead, checkHeadroom, beefCount }
