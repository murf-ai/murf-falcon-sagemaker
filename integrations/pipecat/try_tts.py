"""Check MurfFalconSageMakerTTSService against your endpoint without a transport.

    python try_tts.py <endpoint> --region us-east-1 [--out falcon_pipecat.wav]

Feeds two bot replies as LLM token pieces, then interrupts a third one
mid-reply and checks that audio stops and the next reply still plays.
"""
import argparse
import asyncio
import time
import wave

from pipecat.frames.frames import (
    EndFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
    TTSStoppedFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from murf_falcon_pipecat import MurfFalconSageMakerTTSService

SAMPLE_RATE = 24000
REPLIES = [
    ["Thanks for calling. ", "Your order shipped ", "on Tuesday and arrives ", "on Thursday."],
    ["Is there anything ", "else I can help ", "you with today?"],
]
LONG_REPLY = ["Let me read you our full returns policy. "] + [
    f"Point {i}: items must be unused and returned within thirty days of delivery. " for i in range(1, 9)
]


class Collector(FrameProcessor):
    def __init__(self) -> None:
        super().__init__()
        self.pcm = bytearray()
        self.first_audio: float | None = None
        self.last_audio = 0.0
        self.stopped = asyncio.Event()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSAudioRawFrame):
            now = time.perf_counter()
            self.first_audio = self.first_audio or now
            self.last_audio = now
            self.pcm += frame.audio
        elif isinstance(frame, TTSStoppedFrame):
            self.stopped.set()
        await self.push_frame(frame, direction)


async def reply(worker: PipelineWorker, sink: Collector, pieces: list[str]) -> None:
    sink.first_audio, sink.stopped = None, asyncio.Event()
    t0 = time.perf_counter()
    await worker.queue_frames([LLMFullResponseStartFrame(), *(LLMTextFrame(p) for p in pieces),
                               LLMFullResponseEndFrame()])
    await asyncio.wait_for(sink.stopped.wait(), 30)
    print(f"reply: first audio {(sink.first_audio - t0) * 1000:.0f} ms, done {time.perf_counter() - t0:.2f} s")


async def main(endpoint: str, region: str, out: str) -> None:
    tts = MurfFalconSageMakerTTSService(endpoint_name=endpoint, region=region, sample_rate=SAMPLE_RATE)
    sink = Collector()
    worker = PipelineWorker(Pipeline([tts, sink]), params=PipelineParams(audio_out_sample_rate=SAMPLE_RATE),
                            check_dangling_tasks=False)
    runner = WorkerRunner(handle_sigint=False)
    await runner.add_workers(worker)
    run = asyncio.create_task(runner.run())
    await asyncio.sleep(3)  # let the SageMaker stream open

    for pieces in REPLIES:
        await reply(worker, sink, pieces)

    sink.first_audio = None
    await worker.queue_frames([LLMFullResponseStartFrame(), *(LLMTextFrame(p) for p in LONG_REPLY),
                               LLMFullResponseEndFrame()])
    while sink.first_audio is None:
        await asyncio.sleep(0.01)
    await asyncio.sleep(1.0)
    t_int = time.perf_counter()
    await worker.queue_frames([InterruptionFrame()])
    await asyncio.sleep(3)
    late = sink.last_audio - t_int
    print(f"interrupt: last audio {late * 1000:.0f} ms after the interruption")
    assert late < 0.5, "audio kept playing after the interruption"

    await reply(worker, sink, ["Sorry, go ahead."])
    await worker.queue_frame(EndFrame())
    await run

    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(bytes(sink.pcm))
    print(f"{len(sink.pcm) / 2 / SAMPLE_RATE:.2f} s of audio -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("endpoint")
    ap.add_argument("--region", required=True)
    ap.add_argument("--out", default="falcon_pipecat.wav")
    a = ap.parse_args()
    asyncio.run(main(a.endpoint, a.region, a.out))
