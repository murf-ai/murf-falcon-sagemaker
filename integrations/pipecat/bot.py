"""A Pipecat voice bot that runs entirely on AWS: Amazon Transcribe for speech
recognition, Amazon Bedrock for the LLM and Murf Falcon 2.1 on SageMaker for speech.

    pip install -r requirements.txt
    export FALCON_ENDPOINT=<your endpoint> AWS_REGION=us-east-1
    python bot.py            # then open http://localhost:7860 and talk
    python bot.py -t twilio  # or a phone number through Twilio
"""
import os

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.aws.llm import AWSBedrockLLMService, AWSBedrockLLMSettings
from pipecat.services.aws.stt import AWSTranscribeSTTService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
from pipecat.workers.runner import WorkerRunner

from murf_falcon_pipecat import MurfFalconSageMakerTTSService

load_dotenv(override=True)

transport_params = {
    "webrtc": lambda: TransportParams(audio_in_enabled=True, audio_out_enabled=True),
    "twilio": lambda: FastAPIWebsocketParams(audio_in_enabled=True, audio_out_enabled=True),
}


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    region = os.environ["AWS_REGION"]
    stt = AWSTranscribeSTTService(region=region)
    llm = AWSBedrockLLMService(
        aws_region=region,
        settings=AWSBedrockLLMSettings(
            model="us.amazon.nova-pro-v1:0",
            system_instruction="You are a friendly support agent for an online store. Your replies are "
                               "spoken aloud, so keep them short and avoid formatting.",
        ),
    )
    tts = MurfFalconSageMakerTTSService(
        endpoint_name=os.environ["FALCON_ENDPOINT"],
        region=region,
        settings=MurfFalconSageMakerTTSService.Settings(voice="en-US-natalie"),
    )

    context = LLMContext()
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context, user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )
    pipeline = Pipeline([
        transport.input(), stt, user_aggregator, llm, tts, transport.output(), assistant_aggregator,
    ])
    worker = PipelineWorker(pipeline, params=PipelineParams(enable_metrics=True),
                            idle_timeout_secs=runner_args.pipeline_idle_timeout_secs)
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        context.add_message({"role": "user", "content": "Greet the caller and ask how you can help."})
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info("Client disconnected")
        await runner.cancel()

    await runner.run()


async def bot(runner_args: RunnerArguments):
    transport = await create_transport(runner_args, transport_params)
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
