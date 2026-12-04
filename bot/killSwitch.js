const { clearAllControls } = require('./motors')

function armKillSwitch(bot) {
  const stop = (why) => {
    console.log(`\n[killSwitch] stopping (${why})`)
    try {
      clearAllControls(bot)
      bot.quit()
    } catch (e) {
      // ignore, we're shutting down anyway
    }
    process.exit(0)
  }

  process.stdin.setEncoding('utf8')
  process.stdin.on('data', (chunk) => {
    if (chunk.trim().toLowerCase() === 'stop') stop('stdin stop')
  })
  process.on('SIGINT', () => stop('SIGINT'))
  process.on('SIGTERM', () => stop('SIGTERM'))

  console.log("[killSwitch] armed - type 'stop' and press enter, or Ctrl+C, to halt the bot")
}

module.exports = { armKillSwitch }
