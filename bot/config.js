module.exports = {
  host: 'tm.g-portal.game',
  port: 28785,
  username: 'AH-minefly-bot',
  auth: 'offline',
  // Confirmed working live 2026-09-17: server pinned to 26.1.2, minecraft-data
  // resolves this to its 26.1 protocol (775). 26.2 is NOT supported as of the
  // versions checked during planning (see docs/RISKS.md).
  version: '26.1.2',

  wsUrl: 'ws://localhost:8765',
  wsReplyTimeoutMs: 400,

  // Control tick pacing: paced by the bot's own request/reply to the brain process,
  // not an independent timer, to avoid clock drift between the two processes.
  controlTickMs: 150,

  // Raycast "visual field" grid in front of the bot.
  fovYawDeg: 120,
  fovPitchDeg: 60,
  raycastGridCols: 9,
  raycastGridRows: 5,
  maxViewDistance: 32,
  maxYawDeltaPerTickDeg: 25,

  // If true, motor commands from the brain are logged but never applied to the bot.
  // Used for Step 7b (dry run) before enabling live control in 7c.
  // LIVE as of 2026-09-18: user confirmed spawn area is safe for a first bounded test.
  dryRun: false
}
