# Murf Falcon 2.1 for LiveKit Agents

`FalconTTS` is a [LiveKit Agents](https://github.com/livekit/agents) TTS for a
Murf Falcon 2.1 endpoint on Amazon SageMaker. Each agent reply is streamed over
a SageMaker bidirectional stream: LLM tokens go in as they arrive and audio
comes back from the first complete sentence. Streams are pooled and reused,
including after an interruption.

| File | What it is |
|---|---|
| [`murf_falcon_livekit.py`](murf_falcon_livekit.py) | The TTS plugin; copy it into your project |
| [`agent.py`](agent.py) | A voice agent on AWS only: Amazon Transcribe, Amazon Bedrock and Falcon |
| [`try_tts.py`](try_tts.py) | Checks the plugin against your endpoint without a LiveKit room |

## Use it

Needs Python 3.12+, LiveKit Agents 1.8+ and a deployed Falcon endpoint (see the
[getting started guide](../../README.md#getting-started)).

```bash
pip install -r requirements.txt
python try_tts.py <endpoint> --region us-east-1
```

```python
from murf_falcon_livekit import FalconTTS

tts = FalconTTS(endpoint_name="<endpoint>", region="us-east-1", voice_id="en-US-natalie")
tts.update_options(voice_id="en-IN-aarav", locale="hi_IN")  # applies from the next reply
```

- `voice_id`: any ID from `{"action": "list_voices"}`. Leave `locale` out and
  Falcon detects the language of each sentence. `style`, `speed` and
  `sample_rate` (8000 for phone lines) are also available.
- AWS credentials come from boto3's usual chain: environment, profile, SSO, or
  the instance or task role. The caller needs `sagemaker:InvokeEndpointWithBidirectionalStream`
  on the endpoint.
- `AgentSession` prewarms the TTS, so the first reply doesn't wait for a new stream.

## Run the example agent

```bash
export FALCON_ENDPOINT=<endpoint> AWS_REGION=us-east-1
export LIVEKIT_URL=... LIVEKIT_API_KEY=... LIVEKIT_API_SECRET=...
python agent.py dev
```

The agent also needs access to Amazon Transcribe streaming and Amazon Bedrock.

## Measured

`try_tts.py` against `ml.g6.xlarge` (NVIDIA L4), from an EC2 instance in the
same Region: first audio of a reply 50–100 ms on a prewarmed stream, about
115 ms for the reply after an interruption, and about 110 ms after switching
voice and language.
