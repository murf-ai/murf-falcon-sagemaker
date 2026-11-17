"""Pipecat TTS service for Murf Falcon 2.1 on an Amazon SageMaker endpoint.

    from murf_falcon_pipecat import MurfFalconSageMakerTTSService

    tts = MurfFalconSageMakerTTSService(
        endpoint_name="murf-falcon",
        region="us-east-1",
        settings=MurfFalconSageMakerTTSService.Settings(voice="en-US-natalie"),
    )

One SageMaker bidirectional stream per pipeline: sentences are sent as the
LLM produces them, each bot reply ends with a flush, and an interruption sends
``cancel`` so Falcon drops the rest of the reply. Needs Python 3.12+ and
``pip install "pipecat-ai[sagemaker]"``.
"""
from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncGenerator
from dataclasses import dataclass
from typing import Any

import boto3
from aws_sdk_sagemaker_runtime_http2.client import SageMakerRuntimeHTTP2Client
from aws_sdk_sagemaker_runtime_http2.config import Config
from aws_sdk_sagemaker_runtime_http2.models import ResponseStreamEventPayloadPart
from loguru import logger
from smithy_aws_core.identity import AWSCredentialsIdentity
from smithy_core.aio.interfaces.identity import IdentityResolver

from pipecat.frames.frames import CancelFrame, EndFrame, ErrorFrame, Frame, TTSAudioRawFrame, TTSStoppedFrame
from pipecat.processors.frame_processor import FrameProcessorSetup
from pipecat.services.aws.sagemaker.bidi_client import (
    SageMakerBidiClient,
    SageMakerBidiSessionError,
    classify_sagemaker_bidi_error,
)
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.errors import ErrorCategory
from pipecat.utils.tracing.service_decorators import traced_tts


class _Boto3Credentials(IdentityResolver):
    """Signs with boto3's credential chain (env, profile, SSO, instance or task role)."""

    def __init__(self, session: boto3.Session) -> None:
        self._session = session

    async def get_identity(self, *, properties) -> AWSCredentialsIdentity:
        creds = self._session.get_credentials()
        if creds is None:
            raise RuntimeError("no AWS credentials found")
        # Refreshing SSO or role credentials is a blocking HTTP call.
        frozen = await asyncio.to_thread(creds.get_frozen_credentials)
        return AWSCredentialsIdentity(
            access_key_id=frozen.access_key, secret_access_key=frozen.secret_key, session_token=frozen.token,
        )


class _BidiClient(SageMakerBidiClient):
    # Pipecat's client reads credentials from environment variables only.
    def _initialize_client(self) -> SageMakerRuntimeHTTP2Client:
        self._client = SageMakerRuntimeHTTP2Client(config=Config(
            endpoint_uri=self.bidi_endpoint,
            region=self.region,
            aws_credentials_identity_resolver=_Boto3Credentials(boto3.Session(region_name=self.region)),
        ))
        return self._client


@dataclass
class MurfFalconSageMakerTTSSettings(TTSSettings):
    """``voice`` is a Falcon voice ID such as ``en-US-natalie``; ``language`` is
    optional, and when it is left out Falcon detects the language of each sentence."""


class MurfFalconSageMakerTTSService(TTSService):
    """Murf Falcon 2.1 text-to-speech on a SageMaker endpoint."""

    Settings = MurfFalconSageMakerTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        endpoint_name: str,
        region: str,
        style: str | None = None,
        speed: float | None = None,
        sample_rate: int | None = None,
        settings: Settings | None = None,
        **kwargs,
    ):
        """
        Args:
            endpoint_name: SageMaker endpoint running the Murf Falcon model package.
            region: AWS Region of the endpoint.
            style: One of the voice's styles, e.g. ``Conversational``.
            speed: Speaking rate, 0.5 to 2.0.
            sample_rate: Output rate; defaults to the pipeline's.
            settings: Voice and language; updatable while the pipeline runs.
        """
        default_settings = self.Settings(model="falcon-2.1", voice="en-US-natalie", language=None)
        if settings is not None:
            default_settings.apply_update(settings)
        if isinstance(default_settings.language, Language):
            default_settings.language = self.language_to_service_language(default_settings.language)
        super().__init__(
            sample_rate=sample_rate,
            push_start_frame=True,
            push_stop_frames=False,
            pause_frame_processing=True,
            append_trailing_space=True,
            settings=default_settings,
            **kwargs,
        )
        self._endpoint_name = endpoint_name
        self._region = region
        self._style = style
        self._speed = speed
        self._client: SageMakerBidiClient | None = None
        self._response_task: asyncio.Task | None = None

    def can_generate_metrics(self) -> bool:
        return True

    @property
    def supports_processing_metrics(self) -> bool:
        # run_tts only sends text; audio arrives on the response task.
        return False

    def language_to_service_language(self, language: Language) -> str | None:
        """``Language.HI_IN`` -> ``hi_IN``. A bare language returns None: Falcon then detects it."""
        value = str(language.value if isinstance(language, Language) else language)
        lang, _, region = value.replace("_", "-").partition("-")
        return f"{lang.lower()}_{region.upper()}" if region else None

    def _config(self) -> dict:
        data = {
            "voice_id": self._settings.voice,
            "locale": self._settings.language,
            "style": self._style,
            "speed": self._speed,
            "format": "pcm_s16le",
            "sample_rate": self.sample_rate,
        }
        return {"type": "config", "data": {k: v for k, v in data.items() if v is not None}}

    async def setup(self, setup: FrameProcessorSetup):
        await super().setup(setup)
        await self._connect()

    async def cleanup(self):
        await super().cleanup()
        await self._disconnect()

    async def stop(self, frame: EndFrame):
        await super().stop(frame)
        await self._disconnect()

    async def cancel(self, frame: CancelFrame):
        await super().cancel(frame)
        await self._disconnect()

    def _classify_error(self, exception: Exception) -> ErrorCategory | None:
        return classify_sagemaker_bidi_error(exception)

    async def _connect(self):
        # Falcon serves the default bidirectional path; SageMaker rejects an empty one.
        self._client = _BidiClient(endpoint_name=self._endpoint_name, region=self._region,
                                   model_invocation_path=None, model_query_string=None)
        try:
            await self._client.start_session()
            await self._client.send_json(self._config())
            self._response_task = self.create_task(self._process_responses())
            await self._call_event_handler("on_connected")
        except Exception as e:
            await self.push_error(
                error_msg=f"Could not start Falcon on {self._endpoint_name}: {e}",
                exception=e,
                force_treat_as_permanent=isinstance(e, SageMakerBidiSessionError),
            )
            await self._call_event_handler("on_connection_error", str(e))

    async def _disconnect(self):
        if self._client and self._client.is_active:
            try:
                await self._client.send_json({"type": "close"})
            except Exception as e:
                logger.warning(f"{self}: could not send close: {e}")
            if self._response_task and not self._response_task.done():
                await self.cancel_task(self._response_task)
            await self._client.close_session()
            await self._call_event_handler("on_disconnected")

    async def _update_settings(self, delta: TTSSettings) -> dict[str, Any]:
        changed = await super()._update_settings(delta)
        if changed and self._client and self._client.is_active:
            # Falcon merges a new config into the session; it applies from the next sentence.
            await self._client.send_json(self._config())
        return changed

    async def _process_responses(self):
        try:
            while self._client and self._client.is_active:
                result = await self._client.receive_response()
                if result is None:
                    break
                if not isinstance(result, ResponseStreamEventPayloadPart) or not result.value.bytes_:
                    continue
                msg = json.loads(result.value.bytes_)
                kind, data = msg.get("type"), msg.get("data") or {}
                if kind == "audio":
                    await self.stop_ttfb_metrics()
                    ctx_id = self.get_active_audio_context_id()
                    await self.append_to_audio_context(
                        ctx_id, TTSAudioRawFrame(base64.b64decode(data["audio"]), self.sample_rate, 1, context_id=ctx_id)
                    )
                elif kind == "event" and data.get("event_type") == "final":
                    ctx_id = self.get_active_audio_context_id()
                    if ctx_id:
                        await self.append_to_audio_context(ctx_id, TTSStoppedFrame(context_id=ctx_id))
                        await self.remove_audio_context(ctx_id)
                elif kind == "error":
                    await self.push_error(error_msg=f"Falcon: {data.get('message')} ({data.get('code')})")
        except asyncio.CancelledError:
            pass
        except Exception as e:
            await self.push_error(error_msg=f"Falcon stream failed: {e}", exception=e)

    async def on_audio_context_interrupted(self, context_id: str):
        if self._client and self._client.is_active:
            try:
                await self._client.send_json({"type": "cancel"})
            except Exception as e:
                logger.error(f"{self}: could not send cancel: {e}")
        await super().on_audio_context_interrupted(context_id)

    async def flush_audio(self, context_id: str | None = None):
        if self._client and self._client.is_active:
            await self._client.send_json({"type": "flush"})

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        if self._client is None or not self._client.is_active:
            yield ErrorFrame(error="Falcon stream is not connected")
            return
        try:
            await self._client.send_json({"type": "text", "data": {"text": text}})
            yield None
        except Exception as e:
            yield ErrorFrame(error=f"Falcon send failed: {e}")
