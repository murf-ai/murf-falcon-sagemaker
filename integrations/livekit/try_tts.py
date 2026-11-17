"""Check FalconTTS against your endpoint without a LiveKit room.

    python try_tts.py <endpoint> [--region us-east-1] [--out falcon_livekit.wav]

Prewarms a stream, plays two replies fed as LLM token pieces, interrupts a
third, then switches to a Hindi voice. Prints time to first audio for each
reply and writes the audio to a WAV file.
"""
import argparse
import asyncio
import time
import wave

from murf_falcon_livekit import FalconTTS

REPLIES = [
    ["Thanks for calling. ", "Your order shipped ", "on Tuesday and arrives ", "on Thursday."],
    ["Is there anything ", "else I can help ", "you with today?"],
]
LONG_REPLY = ["Let me read you our full returns policy. "] + [
    f"Point {i}: items must be unused and returned within thirty days of delivery. " for i in range(1, 9)
]


async def reply(tts: FalconTTS, pcm: bytearray, pieces: list[str], label: str, stop_after: float = 0) -> None:
    t0 = time.perf_counter()
    first = None
    stream = tts.stream()
    for p in pieces:
        stream.push_text(p)
    stream.end_input()
    async for audio in stream:
        first = first or time.perf_counter() - t0
        pcm += audio.frame.data.tobytes()
        if stop_after and time.perf_counter() - t0 > stop_after:
            break  # the user barged in
    await stream.aclose()
    print(f"{label}: first audio {first * 1000:.0f} ms, {'interrupted' if stop_after else 'done'} "
          f"after {time.perf_counter() - t0:.2f} s")


async def main(endpoint: str, region: str | None, out: str) -> None:
    tts = FalconTTS(endpoint_name=endpoint, region=region)
    pcm = bytearray()
    try:
        tts.prewarm()  # AgentSession does this when the agent starts
        await asyncio.sleep(3)
        for i, pieces in enumerate(REPLIES, 1):
            await reply(tts, pcm, pieces, f"reply {i}")
        await reply(tts, pcm, LONG_REPLY, "long reply", stop_after=0.5)
        await reply(tts, pcm, ["Sorry, go ahead."], "reply after interruption")
        tts.update_options(voice_id="en-IN-aarav", locale="hi_IN")
        await reply(tts, pcm, ["आपका रिफंड आज जारी कर दिया गया है।"], "Hindi reply after a voice switch")
    finally:
        await tts.aclose()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(tts.sample_rate)
        w.writeframes(bytes(pcm))
    print(f"{len(pcm) / 2 / tts.sample_rate:.2f} s of audio -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("endpoint")
    ap.add_argument("--region")
    ap.add_argument("--out", default="falcon_livekit.wav")
    a = ap.parse_args()
    asyncio.run(main(a.endpoint, a.region, a.out))
