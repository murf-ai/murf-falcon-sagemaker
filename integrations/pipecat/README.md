# Murf Falcon 2.1 for Pipecat

`MurfFalconSageMakerTTSService` is a [Pipecat](https://github.com/pipecat-ai/pipecat)
TTS service for a Murf Falcon 2.1 endpoint on Amazon SageMaker. It keeps one
SageMaker bidirectional stream open per pipeline, sends sentences as the LLM
writes them and stops the reply when the user interrupts.

| File | What it is |
|---|---|
| [`murf_falcon_pipecat.py`](murf_falcon_pipecat.py) | The TTS service; copy it into your project |
| [`bot.py`](bot.py) | A voice bot on AWS only: Amazon Transcribe, Amazon Bedrock and Falcon |
| [`try_tts.py`](try_tts.py) | Checks the service against your endpoint without a transport |

## Use it

Needs Python 3.12+, Pipecat 1.16+ and a deployed Falcon endpoint (see the
[getting started guide](../../README.md#getting-started)).

```bash
pip install -r requirements.txt
python try_tts.py <endpoint> --region us-east-1
```

```python
from murf_falcon_pipecat import MurfFalconSageMakerTTSService
from pipecat.transcriptions.language import Language

tts = MurfFalconSageMakerTTSService(
    endpoint_name="<endpoint>",
    region="us-east-1",
    sample_rate=8000,  # match a phone line; leave out to use the pipeline's rate
    settings=MurfFalconSageMakerTTSService.Settings(voice="en-IN-aarav", language=Language.HI_IN),
)
```

- `voice`: any ID from `{"action": "list_voices"}`. Leave `language` out and
  Falcon detects the language of each sentence.
- `style` and `speed` are constructor arguments. Voice and language can change
  while the pipeline runs (`TTSUpdateSettingsFrame`); the change applies from the
  next sentence.
- AWS credentials come from boto3's usual chain: environment, profile, SSO, or
  the instance or task role. The caller needs `sagemaker:InvokeEndpointWithBidirectionalStream`
  on the endpoint.

## Run the example bot

```bash
export FALCON_ENDPOINT=<endpoint> AWS_REGION=us-east-1
python bot.py   # open http://localhost:7860 and talk
```

The bot also needs access to Amazon Transcribe streaming and the Bedrock model
in `bot.py`.

## Measured

`try_tts.py` against `ml.g6.xlarge` (NVIDIA L4), from an EC2 instance in the
same Region: first audio of a reply 54–105 ms; after an interruption no further
audio arrives and the next reply starts in about 95 ms.
