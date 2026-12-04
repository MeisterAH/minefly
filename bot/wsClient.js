const WebSocket = require('ws')
const config = require('./config')

class BrainClient {
  constructor(url = config.wsUrl) {
    this.url = url
    this.ws = null
    this.connected = false
    this._connect()
  }

  _connect() {
    this.ws = new WebSocket(this.url)
    this.ws.on('open', () => {
      this.connected = true
      console.log('[wsClient] connected to brain at', this.url)
    })
    this.ws.on('close', () => {
      this.connected = false
      console.log('[wsClient] disconnected, retrying in 1s')
      setTimeout(() => this._connect(), 1000)
    })
    this.ws.on('error', (e) => {
      console.error('[wsClient] error:', e.message)
    })
  }

  // Sends sensory JSON, resolves with motor JSON reply or null on timeout/disconnect.
  step(sensory, timeoutMs = config.wsReplyTimeoutMs) {
    return new Promise((resolve) => {
      if (!this.connected || this.ws.readyState !== WebSocket.OPEN) {
        resolve(null)
        return
      }
      let done = false
      const onMessage = (data) => {
        if (done) return
        done = true
        clearTimeout(timer)
        this.ws.off('message', onMessage)
        try {
          resolve(JSON.parse(data))
        } catch (e) {
          resolve(null)
        }
      }
      const timer = setTimeout(() => {
        if (done) return
        done = true
        this.ws.off('message', onMessage)
        resolve(null)
      }, timeoutMs)

      this.ws.on('message', onMessage)
      this.ws.send(JSON.stringify(sensory))
    })
  }
}

module.exports = BrainClient
