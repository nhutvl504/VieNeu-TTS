# Emotion tokens by LoRA on a Mac (self-distillation)

Teaches VieNeu-TTS v3 Turbo extra emotion tokens that were still untrained placeholders, using
data the model makes itself, and trains on Apple Silicon (MPS). Run 3 is the one described here.

| Token | Emotion | Mean pitch gain on held-out sentences |
|---|---|---|
| `<\|emotion_5\|>` | shouting | +6.8 semitones (training data: +8.2) |
| `<\|emotion_6\|>` | happy | +2.0 (data: +2.6) |
| `<\|emotion_7\|>` | gasp | +2.4 (data: +4.4) |
| `<\|emotion_0\|>` | laughing while speaking | +3.8 (data: +4.6) |

Known limits: loudness does not change (the data was loudness-normalised), switching emotion in the
middle of a paragraph works for 2 of 3 test paragraphs only (36 concatenated clips, 5% of the data),
and the merged model runs through PyTorch only (no ONNX export). Measured on 6 sentences, one run each.

**How to use the tokens (Vietnamese): [USAGE.md](USAGE.md)** — token table, code example, per-voice results,
limits and the mapping from ElevenLabs-style tags.

## What is here

| File | Purpose |
|---|---|
| `build_distill_v3.py` | Builds the parallel dataset: every sentence read neutral and in each emotion with the same speaker embedding, weak samples filtered by a pitch threshold, plus concatenated clips with a token in the middle |
| `eval_v3.py` | Held-out evaluation: pitch, loudness and timbre similarity per token, and a mid-paragraph switch test |
| `diag_token.py` | Teacher-forced loss with the right token, no token and a wrong token (does the model use the token at all?) |
| `midswitch.py` | Mid-paragraph emotion switch test |

The scripts read local reference clips and a local voices file, so the absolute paths at the top of each
script must be changed. Not in the repository: reference audio, generated training data, voices
cloned from any recording, and trained weights.

## Training (Mac, MPS)

`finetune/train_lora.py` now picks the device itself (`--device auto`: CUDA, then MPS, then CPU; bf16 is
off outside CUDA) and can train only chosen rows of the text embedding table:

```bash
python finetune/train_lora.py --data data/train.parquet --run emo_v3 --epochs 9 --lr 3e-4 --target all \
  --unfreeze text_embeddings --train-token-rows 8,13,14,15 --row-lr 1e-2 --num-workers 0 --merge
```

405 steps took about 32 minutes on an M4. `--train-token-rows` masks the gradient so every other row stays
byte-identical; the embedding rows do not get weight decay.

## Using the tokens

Put the token at the start of the sentence: `<|emotion_5|> Đứng lại ngay!`. One call per sentence is the
reliable way; a token in the middle of a paragraph is only partly honoured.

## Data source rules

Training audio must come from recordings you have the right to use for training. Output of commercial TTS
services is often barred from model training or voice cloning by their terms (check yours before reusing
any reference clip taken from such a service).
