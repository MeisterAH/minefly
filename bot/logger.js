const fs = require('fs')
const path = require('path')

class Logger {
  constructor(filePath = path.join(__dirname, '..', 'data', 'derived', 'bot_session.log')) {
    this.stream = fs.createWriteStream(filePath, { flags: 'a' })
  }

  _write(obj) {
    this.stream.write(JSON.stringify({ t: Date.now(), ...obj }) + '\n')
  }

  logSensory(sensory) {
    this._write({ kind: 'sensory', sensory })
  }

  logMotor(motor, dryRun) {
    this._write({ kind: 'motor', motor, dryRun })
    console.log(
      `[motor]${dryRun ? ' (dry-run)' : ''} forward=${motor.forward} turn=${motor.turn?.toFixed?.(2)} jump=${motor.jump}`
    )
  }

  logEvent(name, data) {
    this._write({ kind: 'event', name, data })
  }
}

module.exports = Logger
