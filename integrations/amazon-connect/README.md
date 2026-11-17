# Murf Falcon 2.1 with Amazon Connect

Three ways to give an Amazon Connect contact center Falcon voices, from the
simplest to the most capable. All of them keep text and audio in your AWS
account: Falcon runs on your SageMaker endpoint.

| Pattern | What callers hear | Effort | Status |
|---|---|---|---|
| [1. Falcon IVR prompts](#1-falcon-ivr-prompts) | Fixed prompts (menus, greetings, hold messages) in any Falcon voice and language | Low: no code in the call path | Works today |
| [2. Real-time voice agent on SIP](#2-real-time-voice-agent-on-sip) | A conversational AI agent speaking with Falcon | Medium: a voice-agent service with a SIP trunk | Falcon side ready in the [Pipecat](../pipecat) and [LiveKit](../livekit) samples; SIP setup follows the framework's telephony guide |
| [3. External AI agent with audio streaming](#3-external-ai-agent-with-audio-streaming) | A conversational AI agent speaking with Falcon, inside a Connect AI agent flow | Higher: an adapter for Connect's agent protocol | Reference design; adapter not provided |

## 1. Falcon IVR prompts

Generate prompts once and play them from contact flows.

```mermaid
flowchart LR
    A[Prompt scripts<br/>S3 JSON files] --> B[SageMaker batch transform<br/>Murf Falcon 2.1]
    B --> C[S3: 8 kHz WAV prompts]
    C --> D[Amazon Connect<br/>Play prompt block]
    D --> E((Caller))
```

1. Write one request per prompt, asking for telephony audio:

   ```json
   {"text": "Thank you for calling. For orders, press 1.", "voice_id": "en-US-natalie",
    "format": "wav", "sample_rate": 8000, "response_format": "binary"}
   ```

   For Hindi or another Indian language, set `voice_id` and `locale` (for example
   `"locale": "hi_IN"`) and write the text in its own script.
2. Run a batch transform over the folder (see the [notebook](../../Murf-Falcon-TTS-on-SageMaker.ipynb)),
   or call the real-time endpoint for a handful of prompts.
3. Use the WAV files as Connect prompts: upload them in the Connect admin
   website, or play them straight from S3 with the **Play prompt** block.

Batch transform is billed per instance-hour, so generate prompts in one job.

## 2. Real-time voice agent on SIP

Connect transfers the call over SIP to a voice-agent service that you run on
AWS (ECS, EKS or EC2). The service listens with Amazon Transcribe, thinks with
Amazon Bedrock and speaks with Falcon.

```mermaid
flowchart LR
    Caller((Caller)) --> Connect[Amazon Connect<br/>contact flow]
    Connect -- SIP transfer --> Agent[Voice-agent service<br/>Pipecat or LiveKit]
    Agent -- caller audio --> STT[Amazon Transcribe]
    STT -- text --> LLM[Amazon Bedrock]
    LLM -- tokens --> TTS[Murf Falcon 2.1<br/>SageMaker bidirectional stream]
    TTS -- audio --> Agent
    Agent -- escalate --> Connect
```

- Use [`../pipecat`](../pipecat) or [`../livekit`](../livekit) for the agent.
  Both stream LLM tokens to Falcon as they arrive and stop speech when the caller
  interrupts. For the SIP leg, use Connect's external voice transfer to your
  SIP provider and the framework's telephony guide
  ([LiveKit SIP](https://docs.livekit.io/sip/), [Pipecat telephony](https://docs.pipecat.ai/guides/telephony/overview)).
- Ask Falcon for `sample_rate` 8000 to match the phone line and skip resampling.
- Send the call back to a Connect queue for a human handoff.

## 3. External AI agent with audio streaming

Amazon Connect AI agents can hand a voice contact to an external agent with
audio streaming on (`audioStreamingEnabled`). Connect streams the caller's
audio to your agent over a secure WebSocket and plays the audio you return:
16-bit mono PCM at 8, 16 or 24 kHz. See
[Configure voice for collaborating AI agents](https://docs.aws.amazon.com/connect/latest/adminguide/a2a-voice.html).

```mermaid
flowchart LR
    Caller((Caller)) --> Connect[Amazon Connect AI agent]
    Connect -- "A2A over wss://, PCM audio" --> Ext[Your external agent server]
    Ext --> STT[Amazon Transcribe]
    Ext --> LLM[Amazon Bedrock]
    Ext -- text --> TTS[Murf Falcon 2.1<br/>SageMaker]
    TTS -- "pcm_s16le, 8/16/24 kHz" --> Ext
```

Falcon already returns the PCM Connect needs (`"format": "pcm_s16le"` with
`sample_rate` 8000, 16000 or 24000). The part to build is the server side of
Connect's agent protocol: turn handling, one audio artifact per response, and an
`INTERRUPTION` event when the caller barges in. Use the Falcon calls from
[`../pipecat/murf_falcon_pipecat.py`](../pipecat/murf_falcon_pipecat.py) inside it.

## Not supported: the Set voice block

Connect's **Set voice** block can call a few third-party TTS providers directly,
but Murf Falcon is not one of them. Use one of the patterns above.
