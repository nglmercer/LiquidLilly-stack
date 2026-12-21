"""Realtime speech-to-speech benchmark for LFM3-Audio-2B in llama.cpp.

Streams a PCM16 16 kHz mono file to a llama.cpp server `/v1/realtime`
endpoint and measures first-audio latency, generated audio duration and
total session time. Usage:

    python3 rtbench.py [port] [input.pcm]

Prepare input with:  ffmpeg -i in.wav -ar 16000 -ac 1 -f s16le input16k.pcm
Server example:      llama-server -m LFM3-Audio-2B-Q4_K_M.gguf \
        --mmproj mmproj-LFM3-Audio-2B-Q4_K_M.gguf -ngl 99 -fa 1 --port 8399
"""

import asyncio
import base64
import json
import sys
import time

import websockets


async def bench(port=8399, path="input16k.pcm"):
    pcm = open(path, "rb").read()
    rate = 16000
    t0 = time.time()
    input_end = None
    first_audio = None
    audio_out_bytes = 0
    text_out = []
    async with websockets.connect(
        f"ws://127.0.0.1:{port}/v1/realtime", max_size=10 * 1024 * 1024
    ) as ws:
        await ws.recv()  # session.created

        async def sender():
            nonlocal input_end
            chunk = rate * 2 // 2  # 500 ms of PCM16
            for i in range(0, len(pcm), chunk):
                await ws.send(
                    json.dumps(
                        {
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(pcm[i : i + chunk]).decode(),
                        }
                    )
                )
                await asyncio.sleep(0.1)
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

        async def receiver():
            nonlocal first_audio, audio_out_bytes
            async for raw in ws:
                msg = json.loads(raw)
                t = msg.get("type", "")
                if t == "response.output_audio.delta":
                    if first_audio is None:
                        first_audio = time.time()
                    audio_out_bytes += len(base64.b64decode(msg["delta"]))
                elif t == "response.output_text.delta":
                    text_out.append(msg.get("delta", ""))
                elif t == "response.done":
                    return
                elif t == "error":
                    print("ERROR:", msg)
                    return

        send_task = asyncio.create_task(sender())
        try:
            await asyncio.wait_for(receiver(), timeout=90)
        except asyncio.TimeoutError:
            print("TIMEOUT waiting response.done")
        await send_task
    dt = time.time() - t0
    audio_sec = audio_out_bytes / 2 / 24000
    print(f"input speech: {len(pcm) / 2 / 16000:.1f}s")
    if first_audio and input_end:
        print(f"latency end-of-input -> first audio out: {first_audio - input_end:.2f}s")
        print(f"total start -> first audio out: {first_audio - t0:.2f}s")
    else:
        print("NO AUDIO OUT")
    print(f"audio out: {audio_sec:.2f}s in {dt:.1f}s total session")
    if first_audio:
        gen_window = dt - (first_audio - t0)
        if gen_window > 0:
            print(f"generation speed estimate: {audio_sec / gen_window:.2f}x realtime")
    print(f'text out: {"".join(text_out)[:200]}')


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8399
    path = sys.argv[2] if len(sys.argv) > 2 else "input16k.pcm"
    asyncio.run(bench(port, path))
