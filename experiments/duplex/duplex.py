"""Experimental voice-call client on llama.cpp's realtime infrastructure.

Reimplements the LiquidLilly call loop on top of llama.cpp `/v1/realtime`
with the stock LFM3-Audio-2B checkpoint: speech in, spoken reply out,
turn by turn. This is a migration proof of concept, not a port of the
full LiquidLilly experience - see MIGRATION.md for what maps and what
does not.

Usage:
    python3 duplex.py --server ws://127.0.0.1:8399 --input input16k.pcm \
        --out reply.wav [--rate 16000]

Without audio hardware on the host, feed a PCM16 mono file as the caller.
The reply is written as a WAV for inspection; every intermediate fact is
printed with timings.
"""

import argparse
import asyncio
import base64
import json
import struct
import time
import wave

import websockets

IN_RATE = 16000
OUT_RATE = 24000


def write_wav(path, pcm, rate):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)


async def call(server, pcm, out_path, turn_pause=1.0):
    t0 = time.time()
    audio_out = bytearray()
    first_audio = None
    input_end = None
    text_parts = []
    turn = 0
    stats = []

    async with websockets.connect(server, max_size=16 * 1024 * 1024) as ws:
        created = json.loads(await ws.recv())
        sess = created.get("session", {})
        print(
            "session:",
            sess.get("audio", {}).get("input", {}).get("format"),
            "->",
            sess.get("audio", {}).get("output", {}).get("format"),
        )

        async def receiver():
            nonlocal first_audio
            async for raw in ws:
                msg = json.loads(raw)
                t = msg.get("type", "")
                if t == "response.output_audio.delta":
                    if first_audio is None:
                        first_audio = time.time()
                    audio_out.extend(base64.b64decode(msg["delta"]))
                elif t == "response.output_text.delta":
                    text_parts.append(msg.get("delta", ""))
                elif t == "response.done":
                    return "done"
                elif t == "error":
                    return f"error: {msg.get('error', {})}"

        # one user turn: stream the caller audio in realtime-paced chunks
        async def send_turn():
            nonlocal input_end
            chunk = IN_RATE * 2 // 5  # 200 ms
            for i in range(0, len(pcm), chunk):
                await ws.send(
                    json.dumps(
                        {
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(pcm[i : i + chunk]).decode(),
                        }
                    )
                )
                await asyncio.sleep(0.05)
            await ws.send(json.dumps({"type": "input_audio_buffer.commit"}))
            await ws.send(
                json.dumps(
                    {
                        "type": "response.create",
                        "response": {"output_modalities": ["text", "audio"]},
                    }
                )
            )
            input_end = time.time()

        sender = asyncio.create_task(send_turn())
        result = await asyncio.wait_for(receiver(), timeout=120)
        await sender

    dt = time.time() - t0
    speech_in = len(pcm) / 2 / IN_RATE
    speech_out = len(audio_out) / 2 / OUT_RATE
    print(f"result: {result}")
    print(f"caller speech: {speech_in:.1f}s")
    if first_audio and input_end:
        print(f"latency end-of-input -> first reply audio: {first_audio - input_end:.2f}s")
    print(f"reply audio: {speech_out:.2f}s in {dt:.1f}s session")
    if first_audio:
        gen = dt - (first_audio - t0)
        if gen > 0:
            print(f"generation speed estimate: {speech_out / gen:.2f}x realtime")
    text = "".join(text_parts)
    print(f"reply text: {text[:300]}")
    if audio_out:
        write_wav(out_path, bytes(audio_out), OUT_RATE)
        print(f"reply written to {out_path} ({len(audio_out)} bytes PCM16 {OUT_RATE} Hz)")
    return {"speech_in": speech_in, "speech_out": speech_out, "text": text, "dt": dt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="ws://127.0.0.1:8399/v1/realtime")
    ap.add_argument("--input", default="input16k.pcm")
    ap.add_argument("--out", default="reply.wav")
    args = ap.parse_args()
    pcm = open(args.input, "rb").read()
    asyncio.run(call(args.server, pcm, args.out))


if __name__ == "__main__":
    main()
