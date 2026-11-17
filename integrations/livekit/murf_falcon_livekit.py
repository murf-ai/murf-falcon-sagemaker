"""LiveKit Agents TTS for Murf Falcon 2.1 on an Amazon SageMaker endpoint.

    from murf_falcon_livekit import FalconTTS

    session = AgentSession(stt=..., llm=..., tts=FalconTTS(endpoint_name="murf-falcon", voice_id="en-US-natalie"))

Each agent reply is one turn on a SageMaker bidirectional stream: LLM tokens
are sent as they arrive and audio comes back as soon as the first sentence is
complete. Streams are pooled, so a reply does not pay for a new connection.
Needs Python 3.12+ and ``pip install livekit-agents "aws-sdk-sagemaker-runtime-http2>=0.10" boto3``.
"""
from __future__ import annotations

import asyncio
import base64
import json
from datetime import timezone

import boto3
from aws_sdk_sagemaker_runtime_http2.aio.client import AsyncSageMakerRuntimeHTTP2Client
from aws_sdk_sagemaker_runtime_http2.aio.config import AsyncSageMakerRuntimeHTTP2Config
from aws_sdk_sagemaker_runtime_http2.models import (
    InvokeEndpointWithBidirectionalStreamInput,
    RequestPayloadPart,
    RequestStreamEventPayloadPart,
)
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    tts,
    utils,
)
from smithy_aws_core.identity import AWSCredentialsIdentity
from smithy_core.aio.interfaces.identity import AsyncIdentityResolver
from smithy_http.aio.crt import AWSCRTHTTPClient

SAMPLE_RATE = 24000
# Recycle pooled streams well before SageMaker's limits on stream lifetime.
MAX_SESSION_S = 300.0
CANCEL_TIMEOUT_S = 2.0
_STOP = object()


class _Boto3Credentials(AsyncIdentityResolver):
    """Signs with boto3's credential chain (env, profile, SSO, instance or task role)."""

    def __init__(self, session: boto3.Session) -> None:
        self._session = session

    async def get_identity(self, *, properties) -> AWSCredentialsIdentity:
        creds = self._session.get_credentials()
        if creds is None:
            raise APIConnectionError("no AWS credentials found", retryable=False)
        # Refreshing SSO or role credentials is a blocking HTTP call.
        frozen = await asyncio.to_thread(creds.get_frozen_credentials)
        expiry = getattr(creds, "_expiry_time", None)
        return AWSCredentialsIdentity(
            access_key_id=frozen.access_key,
            secret_access_key=frozen.secret_key,
            session_token=frozen.token,
            expiration=expiry.astimezone(timezone.utc) if expiry else None,
        )


class _Session:
    """One bidirectional stream; a reader task queues the server's JSON frames."""

    def __init__(self, stream, output) -> None:
        self._stream = stream
        self._output = output
        self.frames: asyncio.Queue = asyncio.Queue()
        self.config_version = -1
        self._reader = asyncio.create_task(self._read())

    async def _read(self) -> None:
        try:
            while True:
                event = await self._output.receive()
                if event is None:
                    break
                raw = getattr(getattr(event, "value", None), "bytes_", None)
                if raw:
                    self.frames.put_nowait(json.loads(raw))
            self.frames.put_nowait(APIConnectionError("SageMaker closed the stream"))
        except Exception as e:  # noqa: BLE001
            self.frames.put_nowait(APIConnectionError(f"SageMaker stream failed: {e}"))

    async def send(self, frame: dict) -> None:
        part = RequestPayloadPart(bytes_=json.dumps(frame).encode(), data_type="UTF8")
        await self._stream.input_stream.send(RequestStreamEventPayloadPart(value=part))

    async def close(self) -> None:
        try:
            await self._stream.input_stream.close()
        except Exception:  # noqa: BLE001
            pass
        await utils.aio.cancel_and_wait(self._reader)


class FalconTTS(tts.TTS):
    def __init__(
        self,
        *,
        endpoint_name: str,
        voice_id: str = "en-US-natalie",
        locale: str | None = None,
        style: str | None = None,
        speed: float | None = None,
        sample_rate: int = SAMPLE_RATE,
        region: str | None = None,
        boto3_session: boto3.Session | None = None,
    ) -> None:
        """
        Args:
            endpoint_name: SageMaker endpoint running the Murf Falcon model package.
            voice_id: A voice from ``{"action": "list_voices"}``, e.g. ``en-US-natalie``.
            locale: e.g. ``hi_IN``. Leave out to detect the language of each sentence.
            style: One of the voice's styles for that locale, e.g. ``Conversational``.
            speed: Speaking rate, 0.5 to 2.0.
            sample_rate: 8000, 16000, 22050, 24000, 44100 or 48000.
            region: Region of the endpoint; defaults to the boto3 session's.
        """
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=True),
            sample_rate=sample_rate,
            num_channels=1,
        )
        session = boto3_session or boto3.Session(region_name=region)
        self._region = region or session.region_name
        if not self._region:
            raise ValueError("pass region= or configure a default AWS Region")
        self._endpoint_name = endpoint_name
        self._credentials = _Boto3Credentials(session)
        self._client: AsyncSageMakerRuntimeHTTP2Client | None = None
        self._config = {k: v for k, v in {
            "voice_id": voice_id, "locale": locale, "style": style, "speed": speed,
            "format": "pcm_s16le", "sample_rate": sample_rate,
        }.items() if v is not None}
        self._config_version = 0
        self._pool = utils.ConnectionPool[_Session](
            connect_cb=self._connect, close_cb=self._close, max_session_duration=MAX_SESSION_S,
        )

    @property
    def model(self) -> str:
        return "falcon-2.1"

    @property
    def provider(self) -> str:
        return "Murf on Amazon SageMaker"

    def update_options(self, **options) -> None:
        """Change voice_id, locale, style or speed from the next reply on."""
        self._config.update({k: v for k, v in options.items() if v is not None})
        self._config_version += 1

    async def _configure(self, session: _Session, timeout: float) -> None:
        version = self._config_version
        await session.send({"type": "config", "data": self._config})
        frame = await asyncio.wait_for(session.frames.get(), timeout)
        if isinstance(frame, Exception) or frame.get("type") == "error":
            detail = frame if isinstance(frame, Exception) else frame["data"]
            raise APIStatusError(f"Falcon rejected the config: {detail}", status_code=400, retryable=False)
        session.config_version = version

    async def _get_client(self) -> AsyncSageMakerRuntimeHTTP2Client:
        if self._client is None:
            self._client = AsyncSageMakerRuntimeHTTP2Client(config=await AsyncSageMakerRuntimeHTTP2Config.resolve(
                endpoint_uri=f"https://runtime.sagemaker.{self._region}.amazonaws.com:8443",
                region=self._region,
                aws_credentials_identity_resolver=self._credentials,
                # Bidirectional streams need HTTP/2; the default aiohttp transport can't do it.
                transport=AWSCRTHTTPClient(),
            ))
        return self._client

    async def _connect(self, timeout: float) -> _Session:
        try:
            client = await self._get_client()
            stream = await asyncio.wait_for(client.invoke_endpoint_with_bidirectional_stream(
                InvokeEndpointWithBidirectionalStreamInput(endpoint_name=self._endpoint_name)), timeout)
            _, output = await asyncio.wait_for(stream.await_output(), timeout)
        except Exception as e:  # noqa: BLE001
            raise APIConnectionError(f"could not open a stream to {self._endpoint_name}: {e}") from e
        session = _Session(stream, output)
        try:
            await self._configure(session, timeout)
        except BaseException:
            await session.close()
            raise
        return session

    async def _close(self, session: _Session) -> None:
        await session.close()

    async def _recycle(self, session: _Session) -> None:
        """After an interruption: cancel the rest of the reply, drop its audio, reuse the stream."""
        try:
            await session.send({"type": "cancel"})
            async with asyncio.timeout(CANCEL_TIMEOUT_S):
                while True:
                    frame = await session.frames.get()
                    if isinstance(frame, Exception):
                        raise frame
                    if frame is not _STOP and frame.get("type") == "event" \
                            and (frame.get("data") or {}).get("event_type") == "cancelled":
                        break
        except Exception:  # noqa: BLE001
            self._pool.remove(session)
        else:
            self._pool.put(session)

    def prewarm(self) -> None:
        self._pool.prewarm()

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> tts.ChunkedStream:
        return self._synthesize_with_stream(text, conn_options=conn_options)

    def stream(
        self, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> FalconSynthesizeStream:
        return FalconSynthesizeStream(tts=self, conn_options=conn_options)

    async def aclose(self) -> None:
        await self._pool.aclose()


class FalconSynthesizeStream(tts.SynthesizeStream):
    def __init__(self, *, tts: FalconTTS, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, conn_options=conn_options)
        self._tts: FalconTTS = tts

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        request_id = utils.shortuuid()
        output_emitter.initialize(
            request_id=request_id,
            sample_rate=self._tts.sample_rate,
            num_channels=1,
            mime_type="audio/pcm",
            stream=True,
        )
        output_emitter.start_segment(segment_id=request_id)
        pool = self._tts._pool
        session = await pool.get(timeout=self._conn_options.timeout)
        try:
            if session.config_version != self._tts._config_version:
                await self._tts._configure(session, self._conn_options.timeout)
            await self._speak(session, output_emitter, request_id)
        except asyncio.CancelledError:
            # Interrupted: recycle in the background so the next reply can start now.
            asyncio.create_task(self._tts._recycle(session))
            raise
        except BaseException:
            pool.remove(session)
            raise
        pool.put(session)
        output_emitter.end_segment()

    async def _speak(self, session: _Session, output_emitter: tts.AudioEmitter, request_id: str) -> None:
        turns = {"sent": 0, "done": 0, "input_ended": False}

        async def send() -> None:
            pending = False
            async for item in self._input_ch:
                if isinstance(item, self._FlushSentinel):
                    if pending:
                        await session.send({"type": "flush"})
                        turns["sent"] += 1
                        pending = False
                    continue
                if item:
                    self._mark_started()
                    await session.send({"type": "text", "data": {"text": item}})
                    pending = True
            if pending:
                await session.send({"type": "flush"})
                turns["sent"] += 1
            turns["input_ended"] = True
            if turns["done"] >= turns["sent"]:
                session.frames.put_nowait(_STOP)

        async def recv() -> None:
            while True:
                frame = await session.frames.get()
                if frame is _STOP:
                    return
                if isinstance(frame, Exception):
                    raise frame
                kind, data = frame.get("type"), frame.get("data") or {}
                if kind == "audio":
                    output_emitter.push(base64.b64decode(data["audio"]))
                elif kind == "event" and data.get("event_type") == "final":
                    turns["done"] += 1
                    if turns["input_ended"] and turns["done"] >= turns["sent"]:
                        return
                elif kind == "error":
                    raise APIStatusError(data.get("message", "synthesis failed"),
                                         status_code=data.get("code", -1), request_id=request_id, body=data)

        tasks = [asyncio.create_task(send()), asyncio.create_task(recv())]
        try:
            await asyncio.gather(*tasks)
        finally:
            await utils.aio.gracefully_cancel(*tasks)
