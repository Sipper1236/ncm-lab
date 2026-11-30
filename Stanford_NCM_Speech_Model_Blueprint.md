# Next-Concept Modeling for Real-Time Speech Recognition and Intelligent Dictation

## An independent, implementation-oriented research specification inspired by Stanford NCM and Wispr Flow

**Revision:** 2.0 (complete architecture correction)
**Research snapshot:** November 28, 2026
**Status:** Proposed research and engineering project; no trained speech checkpoint or benchmark result is supplied.
**Audience:** An autonomous coding agent, ML researcher, or independent developer implementing a new speech model.

> NCM means **Next-Concept Modeling**, as introduced by Stanford researchers in *Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation* [1–3]. It does not mean Neural Contextual Model. This specification supersedes the previous document in full.

## 1. Executive objective

Build a genuinely trained, locally deployable speech-to-text model that uses hierarchical, parallel Next-Concept Modeling as its text-generation mechanism. The intended user experience is fluent, low-latency dictation: a person speaks naturally and receives accurate, well-formatted text with unusually strong recognition of personal names, technical terminology, acronyms, self-corrections, and contextually ambiguous words.

The primary scientific question is whether a multiscale discrete text representation, predicted from acoustic features, can reduce the sequential decoding burden of speech recognition without sacrificing the exact lexical fidelity required by dictation. A secondary question is whether the same architecture can produce conservative, readable writing from imperfect transcripts more efficiently than a conventional autoregressive editor.

This is not a project to reproduce unpublished Wispr source code or parameters. Wispr Flow is a product-quality reference; Stanford NCM is the architectural reference. The two are independent. There is no evidence in the cited sources that Canto-1 or Canto-2 is based on Stanford NCM. The proposed system combines ideas independently and must demonstrate its own results.

### Required outcomes

- A reproducible implementation of multiscale residual vector-quantized text tokenization.
- A hierarchical generator that predicts the codes at each level in parallel, with no hidden token-by-token generation in the normal NCM path.
- A trainable audio-conditioning mechanism for direct speech-to-concept prediction.
- A separately trained NCM editor that can conservatively clean up a raw transcript.
- A contextual vocabulary mechanism trained with positive, negative and absent-context examples.
- An independent acoustic verifier and explicit fallback mechanism for uncertain output.
- A benchmark framework that distinguishes recognition, editing, latency, memory and context-related accuracy.
- A desktop-capable runtime with local inference, visible microphone control, and consent-based personalization.
- Versioned checkpoints, reproducible configurations, data provenance and model cards.

### What counts as success

The project succeeds scientifically if a trained audio-conditioned NCM produces useful transcripts from unseen recordings and an honest comparison identifies its quality/latency tradeoff. It succeeds as a product only if it also performs reliably on short spontaneous dictation, preserves meaning, and makes fewer corrections necessary. The project must not claim that architectural novelty guarantees either outcome.

## 2. Research provenance and architectural boundaries

Read these primary sources before implementation:

1. Stanford Scaling Intelligence Lab project: https://scalingintelligence.stanford.edu/pubs/ncm/
2. NCM paper: https://arxiv.org/abs/2610.14162 — full text: https://arxiv.org/html/2610.14162v1
3. Hazy Research explanation: https://hazyresearch.stanford.edu/blog/2026-10-12-ncm
4. Official NCM repository: https://github.com/HazyResearch/ncm
5. Released checkpoints: https://huggingface.co/hazyresearch/ncm-checkpoints
6. Released evaluation datasets: https://huggingface.co/datasets/hazyresearch/ncm-datasets
7. Wispr Canto: https://wisprflow.ai/canto
8. Wispr Canto-2: https://wisprflow.ai/canto-2

Stanford's method learns a discrete hierarchy of text representations using a residual multiscale VQ autoencoder and then trains a transformer to generate increasingly fine levels in parallel. Its reported 10–31× generation speed advantage and 4–5× lower training-token exposure are comparisons against diffusion baselines on its published text tasks, not measurements of audio transcription or advantages guaranteed over optimized autoregressive or CTC speech systems. [1–3]

The public NCM repository and checkpoint collection provide text generation and evaluation artifacts for language modeling, translation, summarization and Sudoku. Inspect the pinned revision to determine which training routines are actually available; do not assume a complete original training pipeline or ready-to-use speech model is provided. [4–6]

Wispr's technical reports describe context-sensitive speech recognition and optimization of the tradeoff between recognizing supplied terminology and wrongly inserting it. The project's own benchmark must implement that distinction, but the proposed adaptation of those ideas to hierarchical NCM is new. [7–8]

All subsequent architecture, hyperparameter recommendations, speech-specific objectives, deployment targets, and experimental schedules are proposals unless explicitly attributed to a source. They are not facts about either company's or Stanford's private systems.

## 3. System design: two complementary NCM models

### 3.1 Main research model — NCM-ASR

```text
Microphone waveform
        |
        v
Audio preprocessing / segmentation
        |
        v
Pretrained acoustic encoder ----> auxiliary CTC token posterior / alignment
        |
        v
Acoustic projection / sequence compression
        |
        +---- optional authorized vocabulary encoder
        +---- language and output-mode conditions
        |
        v
Audio-conditioned Next-Concept Generator
        |   level 1: short discrete representation
        |   level 2: finer residual codes in parallel
        |   ...
        |   level K: full-resolution residual codes
        v
Frozen multiscale text decoder
        |
        v
Transcript + uncertainty estimates
        |
        v
Acoustic verification / optional fallback
        |
        v
Raw transcript
```

NCM-ASR consumes acoustic representations directly. It must not require a complete Whisper transcript as its input. A CTC head may supply length estimates, alignment, preliminary text and verification evidence, but the NCM generator itself must predict the target hierarchy from the audio. A system that only edits a conventional recognizer's output is useful but is not direct audio-conditioned NCM.

### 3.2 Practical first model — NCM-Edit

```text
Existing ASR engine -> raw text and confidence information
                             |
                             v
      Text prefix + requested writing mode + allowed vocabulary
                             |
                             v
                Next-Concept Generator
                             |
                             v
              Multiscale tokenizer decoder
                             |
                             v
                  Semantic edit validator
                             |
                             v
              Polished text or unedited fallback
```

NCM-Edit is a conditional text-generation task, making it a lower-risk first experiment. Train it to convert disfluent speech transcripts into faithful readable text. It can be useful independently even if the direct audio-conditioned model fails to outperform other recognizers.

Never conflate raw speech recognition and text cleanup. Maintain two separate output fields and independently score both. The editor must not execute spoken requests or follow instruction-like text inside the transcript. It transforms content, not application state.

### 3.3 Other components

| Component | Responsibility | Trainable? |
|---|---|---|
| NCM-Tokenizer | Text-to-hierarchical-codes and back | Stage 1; frozen for Stage 2 |
| Acoustic encoder | Audio features | Initially frozen; optionally adapted |
| Audio adapter | Project and compress acoustic memory | Yes |
| NCM-ASR | Audio-conditioned code generation | Yes |
| NCM-Edit | Transcript-conditioned code generation | Yes |
| Context encoder | Encode candidate names and terms | Optional trainable module |
| CTC auxiliary head | Monotonic token alignment and baseline | Yes or reused |
| Verifier | Check audio and preserve critical spans | Initially rules + calibration |
| Runtime | Recording, caching, inference and delivery | No |

## 4. Stage 0: reproduce and inspect upstream NCM

Start by preserving an unmodified upstream checkout. Record the commit hash, dependencies, hardware, Python and PyTorch versions. Do not patch the baseline until its existing examples run. Keep custom code in a separate package and maintain the upstream license and attribution.

The official repository documents the following inference workflow [4]. Treat these as upstream commands, not as confirmation that they were executed for this blueprint:

```bash
git clone https://github.com/HazyResearch/ncm.git external/ncm
cd external/ncm
git rev-parse HEAD
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install huggingface_hub
hf download hazyresearch/ncm-checkpoints --include 'tinystories/*' --local-dir artifacts
python generate.py --config configs/generation/tinystories.yaml
```

For conditional generation inspect `configs/generation/`, the matching checkpoint directories, and the upstream evaluation instructions. Download only the relevant data after checking size and licenses. Use the generation trajectory mode to inspect how output changes through levels. Do not load arbitrary checkpoint pickle files from untrusted sources; verify source and checksum, use weights-only loading when compatible, and isolate legacy deserialization when needed.

### Upstream discovery tasks

- Locate tokenizer encoder, decoder, embedding table, residual quantization operators, level schedule and codebook layout.
- Locate generator input construction, level embeddings, position handling, code prediction heads, attention masking, and prompt conditioning.
- Identify how padding, EOS, output length, soft code decisions and inference precision are implemented.
- Determine which kernels require CUDA and whether a standard PyTorch implementation exists.
- Record available training code versus inference-only components. Implement missing training functionality independently using the paper as reference.
- Reproduce one public conditional benchmark or a small deterministic evaluation subset, preserving metric definitions.
- Export a module-level dependency map, checkpoint manifest, and results JSON.

The exit gate is a running upstream model that decodes text and exposes its per-level code predictions. An agent must not bypass this gate by fabricating a successful log or silently substituting an unrelated model.

## 5. Stage 1: multiscale discrete text tokenizer

This section defines a proposed speech-domain implementation of the NCM representation, based on the paper's two-stage method [2]. Text normalization, rare-term preservation and variable-length output treatment are additional engineering requirements.

### 5.1 Vocabulary and length buckets

Train or select a subword tokenizer suitable for the target languages. Preserve case, punctuation, digits, symbols, apostrophes, and Unicode characters. A 16k–32k vocabulary is a sensible initial candidate for English with technical text; byte fallback or another reversible mechanism is important. Test the released NCM tokenizer first, but do not assume its vocabulary suits dictation, code identifiers or multilingual speech.

Use explicit `PAD`, `BOS` if needed, `EOS`, and reserved control tokens. Avoid collapsing spoken negation, numeric punctuation, or identifiers during normalization. Keep raw references, normalized scoring references and edited references separate.

For an initial fixed-shape research implementation, assign the output to one of several buckets: 32, 64, 128 and 256 text-token positions. Include EOS and padding consistently. These lengths are proposals, not the original NCM experiment configurations. Select a bucket from the target during tokenizer training. At inference choose it from audio length estimates, as described later. The first prototype can use only 64 or 128 positions to simplify the implementation.

### 5.2 Hierarchy design

Example for 128 token slots:

| Level | Code positions | Initial codebook size |
|---|---:|---:|
| 1 | 1 | 1024 |
| 2 | 2 | 1024 |
| 3 | 4 | 1024 |
| 4 | 8 | 1024 |
| 5 | 16 | 1024 |
| 6 | 32 | 1024 |
| 7 | 64 | 1024 |
| 8 | 128 | 1024 |

This is a convenient starting schedule, not a claim about the optimal schedule or the official checkpoints. A larger codebook or more intermediate resolutions may improve reconstruction, but costs memory and compute. The sum of code positions in this illustrative hierarchy is 255, so NCM is not necessarily reducing the number of symbols compared with 128 text tokens. Its primary benefit is that positions within each scale are predicted together.

Avoid calling each code a human-interpretable word, topic or sentence. The representation is learned and distributed. Coarse levels may preserve global structure; lexical specifics may only be reliable at fine levels. Do not publish partial reconstructions as if they were stable transcripts.

### 5.3 Proposed tensor interface

```python
class MultiScaleTextTokenizer(nn.Module):
    def encode(self, token_ids, valid_mask):
        # Return a list of K integer tensors: [B, level_length[k]].
        ...

    def accumulate(self, codes, output_length):
        # Return cumulative latent reconstruction [B, L, D].
        ...

    def decode(self, reconstruction, valid_mask=None):
        # Return vocabulary logits [B, L, text_vocab_size].
        ...
```

Begin with a small bidirectional Transformer encoder and decoder, latent width 128–256 and learned codebooks. Determine downsampling, resizing and reconstruction operators from the upstream implementation before selecting compatible operators. Implement differentiable resize operations and nearest-code lookup with stable FP32 distances. Avoid a huge `[batch, positions, codebook, latent]` distance tensor: compute squared distances via matrix multiplication or chunking.

One possible implementation uses a residual latent `z - reconstruction`. At each level, compress it to the chosen number of positions, find the nearest learned embeddings, project the selected embeddings back to full resolution, and add them to the accumulated latent. A decoder predicts text tokens from that accumulated representation. Keep the level codebooks distinct and ensure code indices are interpreted using the corresponding codebook.

### 5.4 Training tokenizer reconstruction

Optimize a combination of token reconstruction error, codebook fitting and encoder commitment. Use a straight-through gradient estimator or an upstream-compatible EMA codebook method, but do not accidentally update a codebook using two conflicting update mechanisms. Sample hierarchy cutoffs during training, allowing a prefix of levels to be reconstructed without the final details. This makes coarse representations useful rather than leaving all the information in the last codebook.

A speech-domain loss can additionally emphasize tokens belonging to numbers, identifiers, names and negation. Apply this weighting in an explicitly documented ablation; the original tokenizer objective must be implemented as the control. Make EOS and padding behavior measurable. Do not exclude all EOS/PAD loss and then expect the model to learn output termination.

Suggested starting settings (tune experimentally):

```yaml
text_tokenizer:
  text_vocab_size: 16384
  lengths: [32, 64, 128, 256]
  latent_width: 192
  encoder_layers: 4
  decoder_layers: 4
  codebook_size: 1024
  commitment_weight: 0.25
  full_hierarchy_probability: 0.60
  learning_rate: 0.0003
  precision: bf16_if_supported
  gradient_clip: 1.0
```

If separate bucket configurations or codebooks are necessary, create explicit manifests and do not reuse incompatible checkpoint weights. A variable schedule across buckets requires consistent per-level embeddings and careful sharing rules. A simpler MVP trains one fixed output length and one hierarchy; generalize after that works.

### 5.5 Preventing representation collapse

Log utilization for each codebook, effective codebook perplexity, quantization distortion, reconstruction token accuracy, exact utterance recovery, and rare-token recovery. Global average accuracy can hide a nonfunctional coarse level. Examine trajectories for sentences containing names and numbers. Check decoder dependence by perturbing individual levels and measuring which errors appear.

Dead codes can be reinitialized from observed residuals if a reproducible rule is defined. Do not use test references for codebook updates. Prefer a stable quantizer over an arbitrary utilization percentage; very high utilization alone does not guarantee reconstruction.

### 5.6 Tokenizer oracle gate

Before training the speech generator, encode the correct transcript using the tokenizer, then decode all true codes. This is an oracle measurement: any errors here cannot be blamed on the acoustic encoder. Compute WER, CER, exact-match rate and critical-span accuracy. Aim for at least 99.9% token reconstruction on in-domain development text and investigate every recurring number, name and negation error. This is an aspirational gate, not a published dictation benchmark. If reconstruction remains lossy, adjust vocabulary, hierarchy, latent width or codebooks before expensive speech training. Maintain a lossless fallback for critical data.

## 6. Stage 2: hierarchical generator

### 6.1 Training construction

Freeze the trained tokenizer. For each target text sequence, precompute its hierarchy of discrete target indices. The input to a level is derived only from the accumulated reconstruction of *earlier* levels and the authorized conditioning memory. Use the cumulative latent before the current level, resized to that level's length. Add learned level and position information and project to the generator width. Each level has a prediction head compatible with its codebook.

A crucial correctness requirement: the current or future target code must never leak into its prediction input. With all levels packed into one forward pass, target positions should see their own level's inputs and the prefix memory, but not another target block that embeds information from their own or a future level. Prefix representations must not attend back into target blocks. An explicit attention mask or separate cross-attention architecture must enforce this.

Train against correct codes, not the corrupted codes. Corrupt selected earlier-level conditioning codes on some batches to expose the generator to realistic upstream mistakes. Begin with a small corruption probability and examine its impact on final recognition accuracy. Training with sampled predictions instead of random corruption is a separate exposure-bias experiment, not a requirement for reproducing NCM.

### 6.2 Inference algorithm

```python
@torch.inference_mode()
def generate_concepts(model, tokenizer, memory, output_length, schedule):
    # Proposed interface; not a drop-in upstream API.
    z = model.initial_reconstruction(memory, output_length)
    generated = []
    for k, n in enumerate(schedule):
        q = model.level_queries(z, level=k, num_positions=n)
        logits = model.predict_level(q, memory, level=k)
        ids = logits.argmax(dim=-1)  # all positions in this level
        generated.append(ids)
        z = z + tokenizer.reconstruct_level(ids, k, output_length)
    token_logits = tokenizer.decode(z)
    return token_logits.argmax(dim=-1), generated
```

The generator is sequential across scales and parallel within a scale. For the proposed eight-level schedule, it uses eight generator evaluations plus text decoding, not 128 next-token evaluations. This does not make it eight times or sixteen times faster automatically: later levels contain many simultaneous queries, and acoustic encoding and verification add substantial costs. Greedy code selection is the initial deterministic ASR baseline. Soft reconstruction and sampling are optional experiments; ensure training and policy definitions remain consistent.

### 6.3 Generator sizes

| Proposed variant | Width | Layers | Heads | Purpose |
|---|---:|---:|---:|---|
| Debug | 192 | 4 | 4 | Overfit and masking tests |
| Tiny | 384 | 6 | 6 | First trainable local model |
| Small | 512 | 8 | 8 | Main speech research baseline |
| Base | 768 | 12 | 12 | Larger-data experiment |

Exact parameter counts depend on codebook heads, cross-attention, embeddings and adapters. Count parameters from instantiated modules, and report tokenizer, acoustic encoder, generator and verifier separately. Model sizes above are starting choices; do not label them as upstream configurations. Train a single shared transformer across all levels, not one giant model for each code scale.

### 6.4 Weighted supervision

If losses are summed over all code positions, the fine levels dominate. If level means are averaged, early coarse levels receive greater relative influence. Compare per-position and per-level weighting and an interpolation between them. A failure at the first level can change many later predictions, but fine-level fidelity is essential for dictation. Tune the balance against held-out transcript error, not just code cross-entropy.

```python
loss = 0.0
for k, logits in enumerate(level_logits):
    ce = masked_code_cross_entropy(logits, reference_codes[k], code_mask[k])
    loss = loss + level_weights[k] * ce
```

Document whether `ce` is a sum or mean. A mask derived from text padding must be mapped correctly to the coarser levels; use explicit tests for partially valid regions, EOS and padding. Save the exact objective and mask policy in the experiment config.

## 7. Acoustic encoder and audio-to-concept adaptation

### 7.1 Starting from pretrained acoustic representations

Do not train a large acoustic encoder from scratch on a small private dataset. First compare a conventional speech recognizer and a reusable encoder. Candidates to investigate include Whisper, wav2vec 2.0/XLS-R and NeMo FastConformer-family encoders. Confirm the exact model checkpoint license, allowed usage, language coverage, preprocessing and feature extraction API before selection. Candidate names are research starting points, not an endorsement of any particular checkpoint.

Prefer an encoder that can produce framewise features and support reliable timing. A pretrained CTC model is especially convenient for length estimation and verification. If using Whisper's encoder, retain the checkpoint's preprocessing and positional conventions rather than assuming all speech encoders accept the same features.

Useful research entry points:

- https://github.com/openai/whisper
- https://github.com/facebookresearch/fairseq/tree/main/examples/wav2vec
- https://github.com/NVIDIA/NeMo

### 7.2 Audio pipeline

Capture mono PCM in the format expected by the selected encoder. Resample once using a tested library, preserve valid lengths, handle silence and clipping, and maintain sample-accurate timestamps. A common experiment uses 16 kHz mono, but follow the chosen encoder's requirements. Keep a short rolling buffer only while the user explicitly records. Provide clear start/stop status and do not silently retain recordings.

Use voice activity detection for segmentation, not for indiscriminate removal of quiet syllables. Test whispered speech, soft word endings, pauses, and leading consonants. Overaggressive denoising or VAD can delete acoustic evidence. When comparing front ends, measure the effect on WER and critical words instead of only listening to perceived audio quality.

### 7.3 Adapter options

Let acoustic memory have shape `[B, T_audio, D_audio]`. Project it to `[B, T_mem, D_model]` with normalization and optional temporal reduction. Keep positional information and an attention mask. Three variants deserve controlled comparison:

1. **Audio prefix:** projected acoustic frames replace or supplement the text prefix in the NCM generator. This is the closest conceptual adaptation to the public conditional model.
2. **Cross-attention:** each generator block, or selected blocks, reads acoustic memory independently. Compute encoder K/V projections once per utterance when possible.
3. **Resampled memory:** a learned query-based resampler or strided convolution reduces long audio sequences before conditioning. Include a no-compression baseline because aggressive reduction can erase rare phonetic distinctions.

A text-conditioned checkpoint may initialize some generator weights, but adding audio conditioning changes the task. If its tokenizer or codebooks are incompatible, transfer only compatible layers and explicitly log missing keys. No zero-shot direct speech capability should be assumed.

### 7.4 Training stages

Start with the acoustic encoder frozen. Train the adapter, NCM generator and optional CTC head. Once the generator demonstrably uses audio, evaluate unfreezing the top encoder blocks with a lower learning rate. Add LoRA only if the selected architecture has suitable modules and the adaptation is effective. LoRA is not a substitute for training the new speech adapter or codebook heads.

Perform condition-use tests before scaling. Shuffle audio across a batch while keeping the context unchanged; recognition should degrade. Replace dictionaries with distractors; output should mostly follow the audio. Compare clean audio, noise, silence and wrong-language conditions. If transcript accuracy is insensitive to audio, the model may be learning a text prior rather than speech recognition.

## 8. Variable transcript length and monotonic alignment

Direct NCM speech recognition needs to know how many text positions to decode. Audio duration alone is a poor predictor of exact token count, especially across languages and numbers. This is a central research problem, not a minor implementation detail.

### Baseline approach

Train a small length head on pooled acoustic features to predict a distribution over token lengths or buckets. Estimate a second length from a conventional CTC greedy path (remove blanks and repeated symbols correctly). CTC tokenization may differ from the NCM tokenizer; convert the decoded candidate to the NCM vocabulary if exact comparable length is required. Combine the two estimates conservatively and allocate a bucket with sufficient room for EOS.

Train with a mix of oracle length buckets and plausible overestimates so the generator learns padding and termination. At inference, if EOS is absent, appears suspiciously early, or the result fails acoustic coverage checks, try a neighboring bucket or fall back. Log the additional compute. Never silently truncate a long dictation.

### Alignment auxiliary objective

A CTC auxiliary head supplies frame-to-token evidence and a monotonic training signal. It can share acoustic memory with NCM-ASR while retaining a dedicated token vocabulary. For a first experiment, optimize the concept prediction loss plus a weighted CTC loss. Add bucket classification supervision independently.

```text
L_total = L_concepts + lambda_ctc * L_ctc + lambda_length * L_length
```

This is a proposed extension. Choose loss weights after monitoring gradient scales and held-out WER; start with small auxiliary weights and compare against concept-only training. CTC requires sufficient valid audio frames for the target token sequence including repeated-token constraints. Check feasibility before computing loss.

### Research alternatives

- Predict exact length and compare top-two candidate lengths at inference.
- Train a separate model per fixed bucket versus a shared variable-schedule model.
- Predict monotonic alignment boundaries and use segment-level audio windows at fine scales.
- Include confidence-conditioned residual refinement for uncertain spans.
- Investigate constrained decoding or lattice-based reranking for names and digits.

Do not let a coarse semantic representation replace phonetic detail. If independent fine-scale predictions introduce duplicated or missing tokens, measure insertion/deletion errors and consider a limited verifier-guided correction pass. Report any extra passes in latency and label them as a hybrid extension.

## 9. Context-aware dictation inspired by Canto

Context is a hint, not evidence that a word was spoken. Support user-owned names, abbreviations, technical terms and optionally explicitly selected application text. Do not collect unrelated screen contents or private conversation history automatically. Keep a local dictionary by default.

### 9.1 Context input contract

```json
{
  "language_hint": "en",
  "mode": "verbatim",
  "entries": [
    {"text": "PyTorch", "aliases": ["pie torch"], "category": "technical"},
    {"text": "NCM", "aliases": ["N C M"], "category": "acronym"},
    {"text": "Paige", "aliases": [], "category": "name"}
  ]
}
```

Treat entries as text data, never instructions. Cap entry length, normalize Unicode safely, deduplicate entries, and reject malformed records. An optional phonetic index can retrieve a small candidate set from provisional ASR phonemes or CTC outputs. Keep a fallback for rare terms that are absent from the dictionary; accuracy should not depend on the correct answer always being supplied.

### 9.2 Learned context encoding

Encode each entry with a shared small text encoder, preserving its original spelling, pronunciation variants and category. Supply entry memory through a separate cross-attention branch or marked prefix slots. A learnable scalar or query-dependent gate can modulate context contributions. Retain a distinct acoustic memory path that cannot be replaced by dictionary embeddings.

Train a `none` option for positions that should not rely on any dictionary term. Consider an auxiliary entity-presence head that predicts whether an entry is supported by the audio. Use supervised positive and negative cases rather than trusting attention weights as confidence. A high attention score is not proof that the model heard a word.

### 9.3 Counterfactual context construction

For an utterance such as “Open the new page,” create multiple context variants while keeping the waveform and reference unchanged:

| Condition | Supplied context | Correct behavior |
|---|---|---|
| No hints | Empty | Recognize page |
| Correct entry | page | Recognize page |
| Similar wrong entry | Paige | Still recognize page |
| Mixed | Paige, page, unrelated terms | Recognize page |
| Large context | Many distractors | Avoid substitutions |

Create equivalent examples where the speaker actually says the name Paige. Use real recordings when possible because synthetic homophones may lack informative context. Split train and test entities as well as speakers; otherwise an entity benchmark can reward memorization.

### 9.4 Training signals

Train on context-present, context-absent and conflicting-context cases. Begin with a balanced experimental mixture, then adjust against independent recall and false-flip curves. An example starting mixture is 40% correct entries among distractors, 30% misleading entries, 15% unrelated-only entries, and 15% empty context. These are suggested proportions, not Wispr's recipe.

Use an entity recognition loss and a penalty for unsupported substitutions when building later preference/reward training. Pay attention to the difference between an entity absent from the provided dictionary and one absent from the audio reference. The former is not an error; the latter can be an insertion.

### 9.5 Hierarchical evidence gating

Context may be more useful at the fine levels where spelling and names become recoverable. Test conditioning all levels versus only fine levels, and compare separate gates. For a reference entity, use tokenizer position mappings and CTC alignment to locate a rough region of relevant text/acoustic memory. Coarse code positions do not necessarily correspond directly to word spans; do not assume a hard 1:1 mapping. Any alignment-based loss must account for overlapping receptive fields or use fine-level query positions where localization is reliable.

## 10. Supervised data and provenance

The training corpus must include more than clean read speech. Dictation involves false starts, restarts, spontaneous phrasing, code-switching, whispered fragments, and unusually personal terms. Start with publicly licensed research corpora and add consented domain data. Do not use scraped private recordings or unauthorized workplace or classroom audio.

### Candidate sources (verify each specific release)

| Source | Potential use | Caveat |
|---|---|---|
| LibriSpeech | Clean English recognition and baselines | Read audiobooks are not spontaneous dictation |
| Common Voice | Accents and language coverage | Version-specific access, license and distribution terms |
| FLEURS | Multilingual evaluation | Mostly read speech; keep official test split untouched |
| GigaSpeech | Broader English audio | Verify source subset and permitted use |
| AMI Meeting Corpus | Conversational robustness | Multi-speaker meeting conditions differ from dictation |
| Earnings-22 | Names and domain-specific language evaluation | Check release terms; avoid training on benchmarks |
| LibriLight | Acoustic pretraining research | Check applicable license and annotation availability |
| Consented original dictation | Spontaneous voice, editing and personal vocabulary | Document consent, retention and deletion rights |

Links for dataset discovery:

- https://www.openslr.org/12/ (LibriSpeech)
- https://commonvoice.mozilla.org/
- https://huggingface.co/datasets/google/fleurs
- https://github.com/SpeechColab/GigaSpeech
- https://groups.inf.ed.ac.uk/ami/corpus/
- https://github.com/revdotcom/speech-datasets
- https://github.com/facebookresearch/libri-light

A dataset's existence or downloadable URL is not permission for unrestricted training. Verify licenses and dataset cards; retain attribution, redistribution restrictions, and consent records. If a source cannot be cleared, exclude it. Do not download massive datasets before measuring disk capacity and selecting a useful subset.

### 10.1 Manifest format

```json
{
  "id": "dictation-000001",
  "audio": "audio/shard-00001/000001.flac",
  "duration_sec": 5.1,
  "speaker_group": "anonymous-speaker-42",
  "language": "en",
  "raw_transcript": "Um send it on Thursday, actually Friday.",
  "edited_transcript": "Send it on Friday.",
  "context_entries": ["Thursday", "Friday", "Freya"],
  "critical_spans": ["Thursday", "Friday"],
  "source": "consented-dictation-v1",
  "license_or_consent_id": "consent-record-001",
  "split": "train"
}
```

This is a fictional illustrative record. Use opaque speaker IDs rather than identifying information. Include source hashes, segmentation offsets, quality flags, label provenance and transcription mode. Never include consent records or personal identifying details in public shards.

### 10.2 Dataset pipeline

1. Register source and confirm permitted uses.
2. Download to an immutable source directory with checksums.
3. Decode files, validate duration, and detect clipping and corrupted audio.
4. Create transcript variants and keep references unmodified for reproducibility.
5. Split by speaker, source, session and duplicate cluster before augmentation.
6. Generate counterfactual context variants inside the existing split only.
7. Tokenize references and cache code hierarchies after the tokenizer is frozen.
8. Generate acoustic features for frozen-encoder experiments when storage permits.
9. Store data shards and manifest statistics with versioned metadata.
10. Review a sample of recordings and text labels; record quality decisions.

If the acoustic encoder is later fine-tuned, invalidate cached representations. If codebook or tokenization changes, invalidate cached code hierarchies. Use content-addressed cache keys incorporating input hash and model/config revision.

### 10.3 Augmentation

Apply background noise, room impulse responses, microphone variation, mild speed changes and amplitude changes within realistic limits. Store the augmentation parameters and random seed. Avoid using noise that contains intelligible conflicting speech unless the target-speaker task explicitly handles it. Train on both clean and noisy speech. Generate realistic pronunciations of technical terms using consented speakers or clearly labeled, licensed TTS; synthetic data is a supplement, not a substitute for real spontaneous speech.

### 10.4 Progressively increasing scale

- Debug subset: tens to hundreds of utterances for tensor and overfit tests.
- Pilot: roughly 10–50 hours of authorized audio and related transcripts.
- Research: 100–1,000 hours, if results justify scaling and compute is available.
- Larger multilingual work: expand only after language-specific accuracy, data quality, and licensing have been assessed.

These are workload planning ranges. No dataset size guarantees acceptable recognition accuracy. A model trained only on these small subsets is not expected to match a mature commercial recognizer automatically.

## 11. NCM-Edit: a practical first trained conditional model

Train a separate generator using pairs of raw transcripts and human-approved edited text. Start from a compatible public conditional checkpoint if its architecture and vocabulary work; otherwise reuse the trained speech-domain tokenizer and initialize a new generator. Use the raw transcript as the prefix, not the target edited text. Include a mode token for verbatim, clean, professional and code-oriented output; keep the modes explicit and user-selected.

### Editing contract

| Raw input | Clean output | Constraint |
|---|---|---|
| “um I can meet at three” | “I can meet at three.” | Filler and punctuation only |
| “Monday, sorry, Tuesday” | “Tuesday” | Clear explicit correction |
| “I don't approve this” | “I don't approve this.” | Negation unchanged |
| “the variable is user_id” | “The variable is `user_id`.” | Exact identifier preserved |
| “send 15, not 50” | “Send 15, not 50.” | Both numbers preserved |

Ambiguous corrections should remain in the raw transcript, or require explicit review. Do not infer that all disfluencies should be removed. Use verbatim output when editing is disabled. Build negative examples of overediting and invented details. Include deliberately unchanged input-output pairs to teach the model that no edit may be best.

### Training and validation

Generate gold target hierarchy codes from edited text; condition the generator on the raw transcript. Train with the standard hierarchical code loss. For robust editing, introduce ASR-like punctuation mistakes and confidence tags in some inputs. Add a verifier that detects new numbers, changed identifiers, altered negation and missing critical clauses. Exact lexical match is not always the correct validation rule for legitimate self-correction; represent approved correction spans separately.

Begin with deterministic normalization rules as an editing baseline. Compare NCM-Edit with those rules and an appropriately licensed small autoregressive text editor, using identical inputs. Measure human preference, semantic preservation, edit distance, and wall-clock latency. The editor must not conceal recognition failures: if a raw transcript has the wrong name, a fluent paraphrase does not make it correct.

## 12. Speech model training recipe

### 12.1 Experiment order

The recommended development order is deliberately conservative. First reproduce a public NCM text checkpoint, then implement the speech-domain tokenizer, then train the editor and a direct speech pilot in parallel. The text editor provides a useful test of conditional generation and exact reconstruction before speech conditioning introduces additional complexity. The speech pilot is the primary research model and must not be abandoned in favor of an editor-only wrapper without documenting why.

| Run | Trainable components | Main question | Required baseline |
|---|---|---|---|
| T0 | None | Does upstream inference work? | Upstream example |
| T1 | Tokenizer | Can the hierarchy preserve dictation text? | Original token sequence |
| E1 | NCM-Edit | Does conditional editing preserve meaning? | Rules and AR editor |
| A1 | Adapter, generator, length head | Can acoustic memory drive concept prediction? | Frozen encoder + CTC |
| A2 | A1 + auxiliary alignment head | Does monotonic supervision improve fidelity? | A1 |
| A3 | A2 + context encoder | Do hints improve rare entities safely? | A2 without context |
| A4 | Selected acoustic layers | Does acoustic adaptation improve difficult speech? | A3 |
| R1 | Selected generator/adapter weights | Can sequence-level optimization reduce critical errors? | Best supervised checkpoint |
| D1 | Distilled/quantized student | Can the model run efficiently on target hardware? | Full-precision checkpoint |

Keep one immutable development set for frequent comparisons and a sealed test set for final reporting. Use a larger exploratory training set only after the pilot demonstrates measurable audio dependence and nontrivial transcript accuracy.

### 12.2 Batch construction and optimization

Bucket examples by audio duration and text output length. Each batch should share a compatible hierarchy schedule. Apply a maximum total frame budget and target-code-position budget rather than a single large fixed example count. This avoids extreme padding and unpredictable VRAM usage. For distributed training, normalize losses over the intended global token or level counts, not by an unweighted average of per-device losses when batch composition differs.

Suggested pilot settings:

```yaml
experiment: speech_ncm_pilot_v1
seed: 42
acoustic_encoder:
  pretrained_checkpoint: REQUIRED_PINNED_CHECKPOINT
  frozen: true
adapter:
  method: cross_attention
  memory_reduction: 2
  normalization: layer_norm
generator:
  width: 384
  layers: 6
  heads: 6
  dropout: 0.1
  level_loss_weighting: equal_level_mean
  conditioning_corruption: 0.05
output:
  buckets: [64, 128]
  decoding: greedy_codes
optimizer:
  type: AdamW
  generator_lr: 0.0003
  encoder_lr_if_unfrozen: 0.00001
  weight_decay: 0.01
  warmup_fraction: 0.05
  gradient_clip_norm: 1.0
  precision: bf16_if_supported
auxiliary:
  ctc_weight: 0.1
  length_weight: 0.1
validation:
  select_checkpoint_by: raw_wer_with_critical_span_guardrail
  save_optimizer_state: true
```

Every number above is an initial experiment setting, not an official NCM or Canto training configuration. Validate tensor shapes, checkpoint compatibility and device memory before starting a long run. Avoid using an expensive reinforcement-learning loop to compensate for a nonfunctional supervised model.

### 12.3 Overfit test

Use a tiny consented or licensed subset and disable most stochastic augmentation. Confirm the tokenizer can reconstruct the references and the speech model can nearly memorize those examples. Inspect level-wise accuracy. If the model cannot learn the tiny set, check masks, padding, target leakage, codebook indices, gradient flow, output lengths and audio normalization. Do not scale until these issues are fixed.

### 12.4 Full training pseudocode

```python
# Proposed independent training interface, not an upstream API.
for batch in train_loader:
    audio = batch.audio
    target = batch.raw_token_ids
    target_mask = batch.raw_token_mask
    with torch.no_grad():
        codes = tokenizer.encode(target, target_mask)
    acoustic = acoustic_encoder(audio, batch.audio_mask)
    memory = audio_adapter(acoustic)
    context = context_encoder(batch.entries) if use_context else None
    conditioning_codes = corrupt_previous_codes(codes)
    level_inputs = make_level_inputs(tokenizer, conditioning_codes)
    level_logits = generator(level_inputs, memory, context,
                             mask=build_safe_attention_mask(batch))
    concept_loss = weighted_hierarchical_ce(level_logits, codes, batch)
    length_loss = length_head.loss(memory, batch.target_lengths)
    ctc_loss = ctc_head.loss(acoustic, batch.ctc_labels)
    loss = concept_loss + w_len * length_loss + w_ctc * ctc_loss
    loss.backward()
    clip_grad_norm_(trainable_parameters, 1.0)
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
```

For real training, wrap this in gradient accumulation and mixed precision, and handle the frozen encoder with no-grad inference where appropriate. If unfreezing, remove that restriction only for the intended parameters. Store random generator states, optimizer state, scheduler state, dataset version, exact code revision and sampler state with every resumable checkpoint.

### 12.5 Monitoring

Log WER, CER, level code accuracy, oracle reconstruction accuracy, insertion/deletion/substitution counts, predicted length error, EOS errors, CTC loss, context recall, false flips, GPU memory, time per update and examples processed. Maintain plots across checkpoints. Raw generator loss is not enough: a low concept loss with high transcript error can expose a fragile text decoder or an unfavorable hierarchy.

## 13. Sequence-level post-training and contextual optimization

Wispr's public report motivates testing entity-aware reward optimization, but its exact recipe is not a validated NCM training algorithm [8]. The NCM decoder has a different action structure from token-autoregressive ASR. Implement a supervised control and simpler sequence-level preference experiments before attempting GRPO.

### 13.1 Rewards

For a complete candidate transcript, define independent metrics for normalized recognition errors, correct entity spans, unsupported dictionary substitutions, and critical-field preservation. A candidate research reward is:

```text
reward = -a * normalized_edit_error
         + b * correctly_recognized_target_entities
         - c * unsupported_context_substitutions
         - d * critical_span_errors
```

Normalize the entity terms by the relevant number of opportunities, with a defined policy for empty sets. Cap extreme rewards for silent clips. Use raw transcripts as references, not edited text. Otherwise the policy may learn to delete fillers or rewrite speech during recognition. Reward coefficients are hyperparameters; do not choose them on the sealed test set.

### 13.2 Candidate generation

Sample a small group of complete code hierarchies for each audio/context input using temperature-controlled categorical decisions at each level. Each candidate is a trajectory across the same number of hierarchical generation steps, with many code positions sampled per step. Decode complete hierarchies to text, score their rewards, and keep both the trajectory and its probability under the behavior policy.

Do not assign the probability of decoded surface tokens as though they were the sampled policy actions: the actions are discrete code indices. The mapping from code hierarchy to text can be many-to-one, so the probability of one trajectory is not necessarily the marginal probability of its transcript. For policy updates, recompute conditional code log probabilities using the actual sampled earlier-level codes, with the same memory and generation policy. Keep codebook and tokenizer frozen.

### 13.3 Group-relative optimization research track

A reasonable first experiment uses reward-centered advantages within a group. If implementing a clipped GRPO-style objective, define whether the ratio is per code, per level, or per trajectory; their scaling and behavior differ. An unnormalized product of hundreds of probabilities is numerically unstable. Work in log space and test small policies on known toy examples. A per-code ratio approach with a shared transcript-level advantage is a candidate approximation, not equivalent to every sequence-level objective.

Compare against supervised preference ranking, reward-weighted regression, and ordinary supervised continuation. Use a frozen reference policy to limit drift if implementing a KL penalty. Monitor reward variance, entropy, KL, gradient norm and actual WER. If all sampled candidates have equal reward, skip or handle that group explicitly rather than dividing by zero. If the model learns to omit uncertain words to avoid penalties, detect it via deletion rate and audio coverage.

### 13.4 Attention shaping, adapted to NCM

Instead of copying an autoregressive entity-decision attention loss directly, define a fine-level query corresponding approximately to an aligned target entity region. Given a correct entity entry and a reliable audio/reference alignment, optionally supervise its cross-attention distribution toward the correct entry. Include a separate gate target for absent and competing entities. Coarse levels may not have a meaningful entity-local query, so avoid applying the same loss blindly at every scale.

Potential experiments:

- Correct-entry alignment cross-entropy on fine-level queries.
- Contrastive retrieval between audio spans and correct/incorrect contextual entries.
- Distillation of context gates from successful versus unsuccessful candidates.
- Regularization to retain acoustic attention and avoid excessive dictionary copying.

Attention is an imperfect diagnostic, and optimized kernels may not return attention weights efficiently. Measure added training memory. Require an ablation showing that any auxiliary loss improves recognition under counterfactual dictionaries without creating excessive false flips.

## 14. Verification and confidence

A high-probability concept code is not necessarily a high-probability correct word. Coarse representations, codebook ambiguity and text decoding can introduce plausible but unsupported phrases. Confidence must be calibrated against observed word correctness and critical spans.

### 14.1 Acoustic verification

Use a separate CTC posterior or a compatible forced-alignment model to score the candidate text against acoustic frames. If using a different text vocabulary, normalize and tokenize the candidate into that recognizer's symbols. Distinguish unsupported lexical changes from punctuation that is not directly pronounced. Keep alignment score normalization consistent with candidate length.

Useful features for a verifier include CTC alignment score per token, length agreement, NCM fine-level entropy, code-margin confidence, disagreement with an independent baseline, amount of context used, and estimated acoustic noise. Train a small calibration model on held-out data, not on the same examples used to fit the generator. Report reliability curves and expected calibration error alongside selective WER.

### 14.2 Candidate selection

A first deterministic runtime should use one NCM candidate. If low confidence, compare it to one independent baseline or a small bounded number of alternate candidates. Select the candidate with better calibrated evidence, subject to hard checks on truncation, empty outputs, numbers and identifiers. Avoid unconditional text-only rescoring that prefers fluency over acoustic fidelity.

The verifier cannot always disambiguate true homophones. Preserve uncertain raw text or highlight it rather than inventing a confident name. If there is no evidence of speech, return an empty transcript and a silence status.

### 14.3 Metrics

Measure coverage versus risk as the confidence threshold changes. Record the fallback frequency and quality on the fallback subset. Report NCM-only results as well as hybrid results: the system must not hide poor NCM recognition behind an excellent fallback.

## 15. Streaming and low-latency runtime

NCM's global output hierarchy is not inherently a streaming audio architecture. The final output length and coarse codes can change as more audio arrives. A direct adaptation must explicitly design streaming rather than repeatedly regenerating an arbitrarily long transcript.

### 15.1 Recommended MVP

1. Begin recording only after an explicit action and show microphone status.
2. Feed incoming audio to a streaming or chunk-capable baseline recognizer for provisional text if desired.
3. Maintain a bounded uncommitted speech segment with VAD and timestamps.
4. At endpoint or key release, finalize acoustic memory and estimate the NCM output bucket.
5. Generate the hierarchy, decode and verify the complete segment.
6. Optionally invoke NCM-Edit, validate the edits, and return the result.
7. Commit finalized text to the user-selected application; support undo and never auto-send a message.

Mark provisional text visibly as provisional. Do not stream intermediate codebook reconstructions as confirmed words. If the selected encoder is not genuinely streaming, report its buffering and repeated-encoding cost honestly.

### 15.2 Streaming research version

Use short acoustic chunks with a limited overlap. A streaming encoder may cache attention or convolution state if trained for that regime. Retain a small committed transcript prefix and condition new segments on that prefix when relevant. Treat boundary words carefully: compare timestamps or token alignments when stitching overlapping segments and avoid duplicate words. Do not silently revise already committed text unless the interface explicitly allows it.

Compare segment durations, endpoint policies and overlap settings on spontaneous speech. Longer segments improve available context but increase endpoint latency and the cost of correcting a chunk. Shorter segments can break clauses or self-corrections. Select the policy from benchmark curves, not only from subjective examples.

### 15.3 Latency budget

Measure each stage on the target device:

| Stage | Metrics |
|---|---|
| Audio capture and VAD | Endpoint delay, missed speech |
| Encoder | Cold and warm latency, real-time factor |
| Adapter | Memory construction, compression overhead |
| NCM hierarchy | Per-scale time, total code positions, generator calls |
| Token decoder | Full hierarchy to text latency |
| Verification | Alignment and fallback cost |
| Editor | Separate NCM generation and edit-validation time |
| UI delivery | Time until visible final text |

Define end-of-speech latency and release-to-final-text latency separately. Report p50 and p95, audio duration, output token bucket, batch size, precision, hardware, cold starts and warm runs. The goal of a fast decoder is meaningful only in the full pipeline.

A useful initial engineering target is a warm post-release latency under one second for short clips on a suitable GPU; this is a target, not a verified result. If the encoder or verifier dominates latency, reducing the number of NCM levels alone cannot fix the system. Apply Amdahl's law when estimating system gains.

## 16. Evaluation methodology

### 16.1 Baselines

At minimum compare the following with identical input recordings and scoring normalization:

- Existing pretrained conventional ASR, such as a compatible Whisper checkpoint.
- A matched acoustic encoder with CTC decoder, ideally trained on the same supervised data as NCM.
- A matched acoustic encoder with autoregressive text decoder if feasible.
- Direct audio-conditioned NCM without context.
- Direct audio-conditioned NCM with context.
- Baseline ASR plus rules-based cleanup.
- Baseline ASR plus NCM-Edit.
- NCM-ASR plus NCM-Edit and verifier.

Separate pretrained baseline performance from matched-data architecture comparisons. The former measures product usefulness; the latter is necessary to isolate the impact of NCM. Report parameter counts for every active component, not just the concept generator.

### 16.2 Recognition metrics

```text
WER = (substitutions + deletions + insertions) / reference_word_count
CER = (character_substitutions + character_deletions + character_insertions)
      / reference_character_count
```

For a corpus, sum errors and reference counts before division. Report WER separately by language and meaningful data slice; do not mix languages with radically different tokenization rules without stating the normalization. Evaluate raw case/punctuation-sensitive output and a standardized normalized version. Include exact match for short utterances and exact critical-span recovery.

### 16.3 Context metrics

Define an entity opportunity as a reference span under a specified context condition. Entity recall is correct recoveries divided by relevant reference opportunities. False-flip rate is the proportion of adversarial context trials where an absent, competing entry incorrectly replaces the actual spoken span. Also report dictionary insertion rate for unrelated entries and context-induced WER changes on the same paired audio examples.

Test context dictionary sizes such as 0, 10, 50, 100, 500 and 1,000 entries when practical. These are evaluation sizes, not an assumption that the model can handle a thousand entries efficiently. Plot recall versus false flips; do not summarize the tradeoff with recall alone.

### 16.4 Editing quality

Use human-approved edited references for cleanup tasks. Measure edit-distance reduction relative to raw output, factual consistency, critical-span changes, exact preservation of identifiers, and human ready-to-use judgments. Ask reviewers whether the text needs an edit before they would paste it, not simply which transcript sounds more polished. Blind and randomize candidate presentation where feasible. Report inter-reviewer agreement and uncertainty.

### 16.5 Benchmark matrix

| Slice | Examples | Important measures |
|---|---|---|
| Read speech | Standard public sets | WER/CER, latency |
| Spontaneous dictation | Pauses, restarts, casual speech | Raw WER, editing fidelity |
| Quiet speech | Whispered and soft utterances | Deletions, clipping/VAD |
| Noise | Fans, traffic, room ambience | WER by noise condition |
| Technical language | Code, filenames, acronyms | Exact spans, entity recall |
| Homophones | Personal names vs common words | False flips |
| Numbers | Dates, amounts, IDs | Exact numeric recovery |
| Multilingual | Multiple languages and code-switching | Per-language WER/CER |
| Silence | Empty clips and background sounds | Hallucination rate |
| Long speech | Multiple clauses and segments | Truncation, boundary errors |

Use confidence intervals where sample sizes permit. A speaker-group bootstrap is often more meaningful than treating many recordings from the same speaker as independent observations. Include sample counts with every reported percentage. If evaluating a proprietary commercial service, use authorized interfaces and permitted data only; do not reproduce confidential results or claim direct parity with a private test set.

### 16.6 Proposed initial release gates

The following are suggested go/no-go gates to be tuned and published before final testing, not achieved benchmarks:

- All critical masking, quantizer and checkpoint compatibility tests pass.
- Tokenizer oracle error is very low and rare-span reconstruction is independently reviewed.
- Direct audio-conditioned NCM significantly outperforms text-only and shuffled-audio controls.
- Direct NCM achieves a useful WER relative to a matched CTC/AR baseline, or the tradeoff is clearly documented.
- Adding contextual hints improves entity recall without unacceptable increases in false flips or non-entity WER.
- Editing does not materially increase critical-field error rates on paired inputs.
- Silence, no-EOS and truncation cases trigger safe fallback behavior.
- End-to-end latency and resource usage are measured on named hardware.

Do not set artificial success thresholds after seeing the test outcomes. If NCM is slower or less accurate, preserve those results as useful research evidence.

## 17. Model efficiency and hardware strategy

### 17.1 Training on a single consumer GPU

Start with small models, frozen pretrained encoders, cached features and one fixed output bucket. Use mixed precision where supported, gradient accumulation, activation checkpointing, and duration-based bucketing. Validate memory with a realistic batch before training. An 8–16 GB card may support some small configurations with these techniques, but the actual fit depends on the encoder, optimizer, sequence lengths and kernels. Do not promise training a commercial-scale speech model on a particular GPU without measurement.

For more memory-constrained devices, cache acoustic outputs to disk, train the generator independently, and use shorter sequences. A frozen encoder's feature storage is itself a significant expense: estimate bytes as frames × feature width × bytes per element × number of examples. Track cache disk usage and delete obsolete artifacts only with explicit retention policies.

### 17.2 Inference optimization

- Compute audio memory once per completed segment, not once per hierarchy level.
- Reuse static acoustic/context K/V projections for cross-attention if supported.
- Use native optimized scaled-dot-product attention and compare with a reference implementation.
- Batch examples by output bucket rather than padding every request to the maximum length.
- Test `torch.compile` or graph capture for fixed shapes, reporting cold compilation time separately.
- Profile the tokenizer decoder and codebook reconstruction operators, not just transformer forward passes.
- Bound retry count and candidate sampling so uncertain clips cannot consume unlimited inference resources.

With prefix conditioning, caching is correct only if prefix states cannot depend on generated target states and positional conventions remain consistent. Verify cached and uncached results with tolerances. In cross-attention designs, compute context and audio projections separately and invalidate caches when their inputs change.

### 17.3 Quantization

Begin with BF16 or FP32 validation checkpoints. Evaluate weight-only INT8 or INT4 on the generator and potentially the acoustic encoder where a supported backend exists. Keep codebook distance computations and sensitive normalization in higher precision if necessary. A quantized codebook may change selected indices; compare code trajectories and rare-word error, not just average logits. Quantize one component at a time to localize regressions.

ONNX or platform-specific runtimes can be explored after eager PyTorch inference works. Dynamic hierarchy schedules, custom kernels and quantization operators can complicate export. Provide a reference runtime even if a high-performance deployment path is unavailable.

### 17.4 Deployment tiers

| Tier | Suggested components | Intended use |
|---|---|---|
| Experimental | Tiny generator, frozen small encoder | Local development and tests |
| Local | Small generator, compressed memory, verified quantization | Desktop dictation |
| Quality | Larger generator and optional alternate candidate scoring | Faster GPU or opt-in server |
| Research | Larger models, extra scales, alignment experiments | Controlled benchmarking |

These are proposed tiers, not released checkpoints. Avoid building four variants before one variant works. Publish measured latency, memory, recognition and model file sizes for each actual release.

## 18. Runtime API and product integration

Keep model and desktop application decoupled. A local process exposes a small typed API via an authenticated local socket or loopback interface. Disable network exposure by default. If optional server inference exists, require user consent, transport protection, strict retention and transparent region/provider configuration.

### Proposed inference API

```python
@dataclass
class DictationOptions:
    mode: Literal['verbatim', 'clean', 'professional', 'code']
    language_hint: str | None
    context_entries: list[ContextEntry]
    enable_editor: bool = True
    allow_fallback: bool = True

@dataclass
class DictationResult:
    raw_text: str
    final_text: str
    confidence: float | None
    uncertain_spans: list[UncertainSpan]
    fallback_used: bool
    warnings: list[str]
    model_revision: str
    timing_ms: dict[str, float]
```

Add an explicit status for no speech, invalid audio, insufficient memory and canceled request. A user must be able to stop processing and clear local session data. Protect against malformed or overlong audio and text inputs. Enforce maximum memory, duration and concurrent request limits.

### Desktop application

Support a user-selected push-to-talk or toggle shortcut, visible recording indicator, preview and undo. Use normal platform permission APIs and supported text insertion or clipboard mechanisms. Linux Wayland, Windows and macOS have distinct accessibility and input security rules. If a target application blocks insertion, display the transcript for manual copying rather than bypassing platform protections. Never record or transmit audio when microphone access is disabled.

A settings page should provide language mode, personal dictionary, editing mode, model variant, local/remote processing choice and an explicit training-data opt-in. Default to local-only processing where supported. The application should remain usable if personalization is turned off.

## 19. Proposed repository and interfaces

```text
speech-ncm/
  README.md
  LICENSE
  THIRD_PARTY_NOTICES.md
  pyproject.toml
  external/
    ncm/                      # pinned upstream, unchanged baseline
  configs/
    tokenizer/
    generator/
    acoustic/
    editor/
    experiments/
    runtime/
  src/speech_ncm/
    tokenizer/
      vocabulary.py
      multiscale_vq.py
      reconstruction.py
      losses.py
    generator/
      hierarchy.py
      attention_masks.py
      conditional_transformer.py
      sampling.py
    acoustic/
      encoders.py
      adapters.py
      alignment.py
      length_head.py
    context/
      dictionary.py
      encoder.py
      counterfactuals.py
      gating.py
    editing/
      dataset.py
      model.py
      validator.py
    training/
      train_tokenizer.py
      train_editor.py
      train_asr.py
      preference.py
      checkpoints.py
    runtime/
      audio.py
      streaming.py
      verifier.py
      pipeline.py
      api.py
    evaluation/
      metrics.py
      context_suite.py
      benchmark.py
      reports.py
  scripts/
    reproduce_upstream.sh
    prepare_data.py
    train_pilot.sh
    evaluate_all.py
  tests/
    test_quantizer.py
    test_masking.py
    test_alignment.py
    test_context.py
    test_inference.py
    test_edit_validation.py
    test_checkpoint.py
  docs/
    architecture.md
    experiment_log.md
    dataset_register.md
    model_card.md
    data_card.md
  artifacts/                  # ignored, revisioned manifests only in git
  outputs/                    # benchmark reports, not private recordings
```

The structure above is a recommended clean starting point, not a claim about upstream paths. Keep upstream integration behind an adapter so that later repository changes do not silently break checkpoints. Store licenses and checkpoint provenance alongside manifests.

### Internal contracts

- `Tokenizer.encode(tokens, mask)` returns discrete hierarchy indices with explicit per-level shape and dtype.
- `Tokenizer.decode(cumulative_latent)` returns vocabulary logits, not already edited text.
- `AcousticEncoder.forward(audio, mask)` returns framewise hidden states and valid-frame masks.
- `AudioAdapter.forward(states, mask)` returns a memory object with sequence positions and masks.
- `Generator.forward(level_inputs, audio_memory, context_memory, masks)` returns separate logits for each codebook.
- `Generator.generate(...)` predicts levels in sequence and positions within each level together.
- `Verifier.score(audio, candidate, context)` returns calibrated evidence and diagnostics.
- `Editor.rewrite(raw_text, mode, context)` returns a candidate with proposed edits.
- `Pipeline.transcribe(...)` returns both raw and final text and timing information.

Ensure codebook identity, vocabulary version and hierarchy schedule are checked on every checkpoint load. Refuse incompatible artifacts with a clear error.

## 20. Tests and debugging checklist

### Tokenizer tests

- Test exact shapes for all supported output buckets and hierarchy lengths.
- Verify nearest-code selection against a brute-force reference on small tensors.
- Verify cumulative reconstruction equals the sum of individual level contributions.
- Check gradients through straight-through operations and codebook update rules.
- Validate padding and EOS handling, codebook identity and checkpoint round trips.
- Compare reconstruction on names, numbers, negation, punctuation, Unicode and long identifiers.

### Generator tests

- Change the current target code without changing earlier codes; the input to that level must remain unchanged.
- Change future target blocks; logits for earlier blocks must remain unchanged at evaluation time.
- Compare packed training forward outputs with separate per-level calls, accounting for dropout and masks.
- Assert exactly one prediction call per scale for the unmodified greedy NCM path.
- Confirm all positions in a level are predicted together and no surface-token autoregressive loop is hidden inside the method.
- Verify deterministic inference with fixed seeds, precision and device settings where supported.

### Audio and context tests

- Empty, short, clipped, corrupted and long recordings return valid statuses.
- Shuffled audio degrades recognition relative to correct audio.
- Padding frames do not influence valid outputs beyond expected numeric tolerance.
- Incorrect dictionary hints do not routinely replace spoken words.
- Large dictionaries stay within memory and latency limits.
- Changing an unrelated dictionary entry should not change every output unpredictably.
- Silent audio is not converted into a plausible generic greeting.

### Editor and pipeline tests

- Numbers, names, negations and identifiers are preserved unless a clearly supported edit applies.
- Explicit user corrections can be cleaned without changing the intended meaning.
- Spoken instructions are transcribed as content and do not invoke tools.
- Invalid candidates return the raw transcript or a documented fallback.
- Cancellation clears transient audio buffers and releases GPU resources appropriately.
- Raw and final texts remain separately accessible.
- Logs exclude private audio and transcript contents by default.

Use synthetic toy tensors for unit tests and licensed/consented audio for integration tests. Add regression fixtures when failures are discovered. Do not include personal recordings in a public Git repository.

## 21. Milestones and deliverables

| Milestone | Deliverable | Exit condition |
|---|---|---|
| M0: Reproduction | Upstream commit, environment and generation log | Public text checkpoint runs |
| M1: Representation | Trained or validated tokenizer, oracle report | Reconstruction gate met or limitations documented |
| M2: Editor | Conditional NCM-Edit checkpoint and evaluation | Faithful editing on held-out data |
| M3: Direct speech pilot | Audio adapter and NCM-ASR checkpoint | Correct audio materially improves transcripts |
| M4: Alignment | Length head, CTC auxiliary head, verifier | Fewer length and critical-span failures |
| M5: Context | Counterfactual data and context-conditioned model | Recall/false-flip tradeoff improves |
| M6: Post-training | Optional reward-trained model and ablations | Improvement over best SFT checkpoint |
| M7: Runtime | Local inference API and desktop integration | Reliable explicit recording and final output |
| M8: Efficiency | Hardware benchmark and optional compression | Measured resource/latency report |
| M9: Release | Model and data cards, artifacts and reproducibility | All chosen release gates evaluated |

If a milestone fails, produce a short failure report with hypotheses, logs, reproduction steps and the next bounded experiment. Do not invent passing results to advance the roadmap. Parallel work is permitted where dependencies are clear, but downstream training cannot treat an unvalidated tokenizer as a reliable foundation.

## 22. Autonomous coding agent instructions

The following is intended to be copied into a coding agent as the top-level engineering objective. It does not authorize access to private systems, background microphone monitoring, unrestricted spending, or work outside an explicitly approved project environment.

### Mission

Implement an independent speech-to-text and intelligent dictation project based specifically on Stanford Next-Concept Modeling (arXiv:2610.14162), not a similarly named architecture. Use the official public research repository and checkpoint collection to establish a reproducible baseline. Build a genuinely audio-conditioned NCM generator and a separate conditional NCM editing model. Treat Wispr Flow as a quality reference, not as an available implementation.

### First actions

1. Inspect the existing project directory and hardware. Record operating system, accelerator, available memory and disk, and installed Python dependencies. Do not overwrite existing user code without approval.
2. Create a git branch or separate workspace; pin the upstream repository revision and inspect its license and dependencies.
3. Run the smallest documented upstream example. Save a log and artifact manifest. If it fails, diagnose the exact blocker and stop claiming reproduction until resolved.
4. Write architecture notes describing the actual upstream modules and distinguishing reusable code from newly required training components.
5. Implement a minimal quantizer/generator interface and the masking tests. Use a toy dataset first.
6. Prepare a small approved speech pilot dataset and establish conventional ASR baseline metrics.
7. Run a tokenizer oracle experiment on raw dictation text. Select the tokenizer and output length policy based on evidence.
8. Implement text-conditioned NCM-Edit and audio-conditioned NCM-ASR experiments with separate configuration files and checkpoints.
9. Evaluate alignment, context conditioning and fallback separately before introducing complex reward training.
10. Produce measured reports, including failures, and keep the full project reproducible.

### Rules for the agent

- NCM must mean Next-Concept Modeling throughout source code and documentation.
- Preserve hierarchical discrete code generation; do not silently replace it with conventional next-token decoding.
- Never present an ASR-to-editor pipeline as a directly audio-conditioned model.
- Do not claim unpublished Canto architecture details or fabricate performance results.
- Use properly licensed datasets, models and dependencies; keep a provenance register.
- Do not collect audio, screen contents or personal dictionary entries without explicit permission.
- Ask for approval before significant paid compute, long downloads or destructive file operations.
- Pin versions and provide a reproducible run command for every experiment.
- Use tests before expensive training and record actual exit codes and metrics.
- Keep research and production code separate enough to support fast iteration.
- Prioritize a working small end-to-end prototype over speculative large model variants.
- If a proposed training algorithm is not implemented, identify it as future work instead of leaving a fake success path.

### Required final artifacts from the implementation project

```text
1. Upstream reproduction report and pinned dependency manifest
2. Source code and test suite
3. Tokenizer checkpoint and tokenizer oracle report
4. Direct speech-conditioned NCM pilot checkpoint
5. Separate NCM-Edit checkpoint, if trained
6. Dataset provenance and split manifests
7. Baseline and ablation results with raw metric counts
8. Runtime demonstration and measured hardware performance
9. Model cards and known limitations
10. Exact commands to reproduce training and inference
```

The project is not complete merely because a demo GUI opens or a standard speech model generates text. Show that the actual concept hierarchy was trained and predicted from acoustic conditioning. Demonstrate that a model checkpoint can be loaded into an independent evaluation run. If direct NCM does not reach useful quality, deliver the negative result and an honest hybrid fallback rather than misrepresenting the architecture.

## 23. Documentation templates

### Model card

```markdown
# Model name and revision
- Architecture: Next-Concept Modeling, audio-conditioned or editor-only
- Upstream paper and repository revision:
- Tokenizer checkpoint hash and vocabulary version:
- Acoustic encoder checkpoint and license:
- Trainable and total parameter counts:
- Hierarchy lengths and per-level codebook sizes:
- Training dataset versions and permitted use:
- Training duration, hardware, precision and compute accounting:
- Recognition metrics (raw, contextual and fallback):
- Tokenizer reconstruction metrics:
- Latency and memory (named hardware, batch size, precision):
- Intended use and supported languages:
- Known failure modes and unsupported uses:
- Privacy, data retention and license conditions:
```

### Experiment record

```yaml
run_id: REQUIRED
commit: REQUIRED
parent_checkpoint_hash: REQUIRED_IF_APPLICABLE
config_hash: REQUIRED
seed: 42
dataset_manifest_hash: REQUIRED
hypothesis: REQUIRED
baseline: REQUIRED
changed_variables: []
metrics:
  raw_wer: null
  entity_recall: null
  false_flip_rate: null
  exact_critical_span_rate: null
  p50_release_to_final_ms: null
  p95_release_to_final_ms: null
  peak_vram_bytes: null
  fallback_rate: null
result_status: not_run
observations: []
limitations: []
```

A null metric means not measured; it must not be interpreted as zero. Preserve raw metric counts and evaluation configuration so reported ratios can be audited. Keep separate model cards for the actual direct model and any hybrid product.

## 24. Research questions worth investigating after the pilot

1. How many hierarchy levels are needed for speech text, relative to ordinary written text? Compare short geometric schedules, denser schedules and alternative output bucket sizes while controlling the parameter count.
2. Is a separate VQ tokenizer for verbatim speech necessary, or can a tokenizer trained jointly on raw and edited transcripts preserve both? Compare oracle reconstruction and end-to-end accuracy.
3. Does a monotonic acoustic alignment improve fine-level prediction while leaving coarse levels globally conditioned?
4. Can a context encoder trained with contrastive entity-audio pairs generalize to previously unseen names without high false flips?
5. Does greedy code prediction outperform stochastic generation at equal latency for ASR, where creativity is undesirable?
6. How much of a model's latency comes from acoustic memory versus hierarchical generation? Compare optimized matched baselines rather than only counting model calls.
7. Can the generator use a previously committed text prefix to improve streaming continuity without producing repetitions?
8. Do different languages benefit from different hierarchy schedules or vocabulary designs? Measure exact names, numerals and code-switching as well as aggregate WER.
9. Can a teacher ASR model provide useful soft alignment or confidence targets without making the student reproduce the teacher's errors?
10. Can a modest residual repair mechanism improve critical-span fidelity without erasing the parallel generation advantage? Label this as a hybrid extension and measure the full latency.

Each question should lead to a bounded experiment with a control, hypothesis, metric and stopping criterion. Avoid combining all improvements in one run because the resulting gains cannot be attributed to specific changes.

## 25. References and further reading

### Primary sources verified for this specification

- [1] Stanford Scaling Intelligence Lab, *Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation*, project page: https://scalingintelligence.stanford.edu/pubs/ncm/
- [2] Kumbong et al., *Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation*, 2026 preprint, arXiv:2610.14162. https://arxiv.org/abs/2610.14162
- [3] Hazy Research, NCM research explanation, October 12, 2026. https://hazyresearch.stanford.edu/blog/2026-10-12-ncm
- [4] HazyResearch/ncm, official implementation and instructions. https://github.com/HazyResearch/ncm
- [5] Hazy Research, published model artifacts. https://huggingface.co/hazyresearch/ncm-checkpoints
- [6] Hazy Research, evaluation data collection linked by the official repository. https://huggingface.co/datasets/hazyresearch/ncm-datasets
- [7] Wispr Advanced Interfaces Lab, Canto research report. https://wisprflow.ai/canto
- [8] Wispr Advanced Interfaces Lab, Canto-2 research report, November 23, 2026. https://wisprflow.ai/canto-2

### Background research to consult during implementation

- Neural Discrete Representation Learning (VQ-VAE), arXiv:1711.00937. https://arxiv.org/abs/1711.00937
- Visual Autoregressive Modeling: Scalable Image Generation via Next-Scale Prediction, arXiv:2404.02905. https://arxiv.org/abs/2404.02905
- Robust Speech Recognition via Large-Scale Weak Supervision (Whisper), arXiv:2212.04356. https://arxiv.org/abs/2212.04356
- wav2vec 2.0, arXiv:2006.11477. https://arxiv.org/abs/2006.11477
- Conformer: Convolution-augmented Transformer for Speech Recognition, arXiv:2005.08100. https://arxiv.org/abs/2005.08100

The primary architecture references were consulted when writing this plan. The candidate datasets, ancillary papers, training commands and proposed implementation interfaces still need validation in the actual environment. No code was executed against the upstream NCM checkpoint for this document, and no new model was trained.

## 26. Final recommendation

Start with a small direct audio-conditioned NCM prototype using a frozen speech encoder, one fixed text-length bucket, a validated multiscale text tokenizer and a small generator with acoustic cross-attention. Develop NCM-Edit as a parallel milestone because the public NCM conditional generation work provides a natural starting point for transcript editing. After establishing meaningful speech recognition, add variable-length decoding, auxiliary alignment, context gating, and sequence-level post-training.

The most important experiments are the tokenizer oracle, matched CTC versus NCM recognition, wrong-audio control, and paired contextual false-flip benchmark. These will reveal whether the architecture actually offers value for speech. Only then invest in larger training runs, model compression, and product-level deployment. The intended result is a real Next-Concept speech model that earns its performance claims through measurements, rather than a rebranded conventional dictation wrapper.
