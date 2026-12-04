"""One-shot smoke test: send a single synthetic sensory JSON to the running
server.py control channel and confirm a well-formed motor JSON comes back."""
import asyncio
import json

import websockets

import config


async def main():
    uri = f"ws://localhost:{config.CONTROL_WS_PORT}"
    sensory = {
        "visual": [
            {"yawOffsetDeg": -30, "pitchOffsetDeg": 0, "distance": 5.0, "blockType": "stone"},
            {"yawOffsetDeg": 0, "pitchOffsetDeg": 0, "distance": 20.0, "blockType": None},
            {"yawOffsetDeg": 30, "pitchOffsetDeg": 0, "distance": 5.0, "blockType": "stone"},
        ],
        "entities": [],
        "health": {"health": 20, "food": 20},
        "collided": False,
        "yaw": 0.0,
        "pitch": 0.0,
    }
    async with websockets.connect(uri) as ws:
        await ws.send(json.dumps(sensory))
        reply = await asyncio.wait_for(ws.recv(), timeout=5)
        motor = json.loads(reply)
        print("Reply:", motor)
        assert "forward" in motor and "turn" in motor and "jump" in motor
        assert isinstance(motor["forward"], bool)
        assert isinstance(motor["turn"], (int, float))
        assert isinstance(motor["jump"], bool)
        print("SMOKE TEST PASS")


if __name__ == "__main__":
    asyncio.run(main())
