const mineflayer = require('mineflayer')

const versionArg = process.argv[2] || '26.2'
const version = versionArg === 'auto' ? false : versionArg

console.log(`Probing tm.g-portal.game:28785 with version=${JSON.stringify(version)} ...`)

const bot = mineflayer.createBot({
  host: 'tm.g-portal.game',
  port: 28785,
  username: 'minefly-probe',
  auth: 'offline',
  version
})

bot.on('error', (e) => {
  console.error('ERROR', e.message)
  process.exit(1)
})

bot.on('kicked', (reason) => {
  console.error('KICKED', reason)
  process.exit(1)
})

bot.on('end', (reason) => {
  console.log('END', reason)
})

bot.on('spawn', () => {
  console.log('SPAWNED OK')
  console.log('version.minecraftVersion:', bot.version)
  console.log('position:', bot.entity.position)
  bot.quit()
  process.exit(0)
})

setTimeout(() => {
  console.error('TIMEOUT after 20s, no spawn')
  process.exit(1)
}, 20000)
