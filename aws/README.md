# Transcribing the corpus on a rented GPU

Applies the Gemini-tuned Whisper (28.4% words differing from Gemini, against 37.4% for the current
transcripts) to every OTR recording. Roughly 300 hours of audio, 8,118 calls.

## What to launch

| | |
|---|---|
| instance | **g5.xlarge** (1x A10G 24 GB, 4 vCPU, 16 GB RAM) — there is no `g5.large` |
| AMI | Deep Learning OSS Nvidia Driver AMI (Ubuntu 22.04) — CUDA and PyTorch already installed |
| storage | 150 GB gp3 |
| region | `ap-south-1` (Mumbai) — the job pulls the audio from the portal, so be near it |
| pricing | **spot**, ~$0.35/hr, against $1.006 on demand |

Spot is right for this job: every call is written as it finishes and the script resumes from the
output file, so a reclaim costs one round at most.

**Before you launch:** set a billing alarm, and stop the instance the moment the job ends. The risk
here is not the $4 for the run, it is a g5 left running for a week at $170.

## Getting the files there

Two uploads. The bundle is small; the model is 1.6 GB and is the slow one.

```bash
scp -i <key.pem> aws/callai_asr_bundle.tar.gz ubuntu@<ip>:~/
scp -i <key.pem> -r models/whisper_otr_ft ubuntu@<ip>:~/
```

Do not copy your Kaggle token to the instance. A credential on a machine you do not own is a
credential you have to rotate afterwards.

## Running it

```bash
ssh -i <key.pem> ubuntu@<ip>
tar -xzf callai_asr_bundle.tar.gz
bash setup.sh

# time 50 calls first, so you know the real rate before committing to the whole corpus
python3 run_asr.py --model ./whisper_otr_ft --recordings ./otr_recordings.csv --src . --limit 50

# then the rest, under tmux so an ssh drop does not kill it
tmux new -s asr
python3 run_asr.py --model ./whisper_otr_ft --recordings ./otr_recordings.csv --src . \
    --out ft_transcripts.jsonl --max-hours 14
```

The 50-call run prints a calls/minute rate. Multiply out before letting it loose: under about
6 calls/min the full corpus will not fit in a sensible budget and it is worth checking why.

Held-out test calls are transcribed first, so their quality can be scored while the rest runs.

## Getting the results back

```bash
scp -i <key.pem> ubuntu@<ip>:~/ft_transcripts.jsonl data/otr/
```

Then **terminate the instance**, and delete the volume if it was not set to delete on termination.

## Then, locally

```bash
python scripts/score_whisper_ft.py            # words differing from Gemini, held-out calls
```

## A note on the data

The recordings carry candidates' names and phone numbers. They go to a machine you rent but do not
own. AWS is a reasonable custodian; a peer-to-peer GPU marketplace would not be, because the host
often has physical access to the box. Terminate and delete the volume when you are done.
