# NCM Training Data — Quick Guide

## Purpose

These two datasets are intended to bootstrap a local, Wispr Flow-inspired dictation system using Stanford's Next-Concept Modeling (NCM), with limited GPU resources (RX 580 and a weaker secondary GPU). Start by training the NCM transcript editor; use the audio dataset to test the experimental native speech-to-concept pipeline.

## Included datasets

| Archive | Contents | Purpose |
|---|---|---|
| `NCM_110k_Text_Training_Data.zip` | 110,000 paired English text examples | Train and evaluate intelligent transcript editing |
| `NCM_256_Synthetic_Audio_Smoke_Test.zip` | 256 mono 16 kHz FLAC clips, approximately 24 minutes | Test acoustic encoding, caching and audio-conditioned NCM training |

The text archive contains 100,000 training, 5,000 validation and 5,000 test records. It covers 12 categories, including filler removal, repeated words, spoken corrections, punctuation, lists, messages, personal dictionaries, literal text, numerical accuracy and technical vocabulary. There are 18,332 unchanged examples to discourage unnecessary editing.

## Extract and inspect

```bash
unzip NCM_110k_Text_Training_Data.zip -d datasets/text
unzip NCM_256_Synthetic_Audio_Smoke_Test.zip -d datasets/speech
(cd datasets/text && python validate.py data)
```

The text files are `data/train.jsonl`, `data/dev.jsonl`, and `data/test.jsonl` inside `datasets/text/`. The speech manifest is `datasets/speech/train_audio.jsonl`; its audio paths are relative to that directory. The text archive also contains a README, generator, validation script, audio-generation script and checksum manifest.

## Record structure

Each JSONL line is a JSON object. Key fields:

- `raw_text`: unedited dictation input.
- `target_text`: expected cleaned output.
- `mode`: `clean`, `commands` or `verbatim`; pass this to the model.
- `context`: optional application and dictionary information; pass relevant context to the model.
- `category`, `split`, `id`, `group`: metadata for sampling, evaluation and provenance.
- `critical_spans`: sparse annotations for important content that should be retained.
- `audio_path`, `duration_ms`: audio information, populated in the speech archive.

Illustrative pair:

```json
{"mode":"clean","raw_text":"Um, send it on Monday, actually Tuesday.","target_text":"Send it on Tuesday.","context":{}}
```

## Recommended training workflow

1. Establish a local speech recognition baseline using a pretrained model such as Whisper. Use its raw transcription as the eventual editor input.
2. Load the text training split and encode the target text with Stanford's multiscale NCM tokenizer. First verify that decoding the concept codes reconstructs important names, numbers and punctuation accurately.
3. Cache target concept codes and any frozen encoder outputs to disk. Train a compact conditional NCM generator on the raw text, editing mode and context, predicting the target concept codes at each scale. This requires a conditional adaptation of the original NCM implementation, not merely feeding JSONL into the unmodified generator.
4. Start with 1,000 training examples, then scale to 5,000, 20,000 and finally 100,000 only if validation improves. Benchmark memory and training throughput before long runs. Freeze pretrained components when practical.
5. Use the 5,000 validation records for checkpoint selection and the separate 5,000 test records for final evaluation. Check factual preservation, negation, numerical accuracy, unnecessary edits and exact reconstruction.
6. Use the 256 audio clips to test loading, frozen acoustic feature extraction, caching, batching and audio-conditioned concept prediction. They are training-only examples derived from the text training split. Do not use them as independent test data. `raw_text` is the text supplied to TTS; `target_text` is the desired edited output, not a verbatim acoustic transcript.
7. Integrate the trained editor into the local dictation application. Retain the conventional ASR fallback until native NCM recognition passes independent real-speech accuracy and latency tests.

## Expand the text dataset

From inside `datasets/text/`:

```bash
python generate.py --output expanded_data --train 100000 --dev 5000 --test 5000 --seed 580
```

Changing the seed or counts can produce more examples, but does not guarantee new linguistic patterns or disjoint data. Revalidate any merged corpus and preserve the original held-out evaluation data. Add diverse human-reviewed examples and actual ASR errors rather than relying only on larger template counts.

## Limitations

- These are synthetic, template-generated labels, not genuine teacher-model distillation outputs. Use them for supervised bootstrapping; add offline teacher predictions or compatible teacher distributions for actual distillation.
- The audio is robotic eSpeak TTS, not real human speech. It is suitable for smoke tests, not production speech accuracy claims.
- Exact normalized inputs and targets were checked for duplicates/overlap as described in the included validation report; shared template patterns can still inflate evaluation scores.
- Real speech, varied accents, background noise, natural disfluencies and independently reviewed evaluation examples are needed for production quality.
- The datasets are not official Stanford or Wispr Flow releases. No model has been trained or benchmarked on the RX 580 using these files yet.

Main research reference: https://scalingintelligence.stanford.edu/pubs/ncm/
