"""A LiveKit voice agent that runs entirely on AWS: Amazon Transcribe for speech
recognition, Amazon Bedrock for the LLM and Murf Falcon 2.1 on SageMaker for speech.

    pip install -r requirements.txt
    export FALCON_ENDPOINT=<your endpoint> AWS_REGION=us-east-1
    export LIVEKIT_URL=... LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=...
    python agent.py dev
"""
import os

from livekit.agents import Agent, AgentSession, JobContext, WorkerOptions, cli
from livekit.plugins import aws, silero

from murf_falcon_livekit import FalconTTS

REGION = os.environ.get("AWS_REGION", "us-east-1")


async def entrypoint(ctx: JobContext) -> None:
    await ctx.connect()
    session = AgentSession(
        vad=silero.VAD.load(),
        stt=aws.STT(region=REGION, language="en-US"),
        llm=aws.LLM(region=REGION),
        tts=FalconTTS(endpoint_name=os.environ["FALCON_ENDPOINT"], region=REGION, voice_id="en-US-natalie"),
    )
    await session.start(
        agent=Agent(instructions="You are a friendly support agent for an online store. Keep replies short."),
        room=ctx.room,
    )
    await session.generate_reply(instructions="Greet the caller and ask how you can help.")


if __name__ == "__main__":
    cli.run_app(WorkerOptions(entrypoint_fnc=entrypoint))
