# Practical NCM Dictation Plan for the Current Hardware

**Revision:** 1.0
**Snapshot:** 2026-11-28
**Status:** Execution plan only. No speech model has been trained, and no dictation runtime has been built.
**Research reference:** [Stanford_NCM_Speech_Model_Blueprint.md](Stanford_NCM_Speech_Model_Blueprint.md)

This file turns the research blueprint into a staged plan for the machine available now. The research blueprint remains the source for detailed NCM architecture and later experiments. This plan controls implementation order, hardware assumptions, and stopping gates.

## 1. Target

Build a private, offline English dictation tool and evaluate a genuinely trained Next-Concept Model (NCM) for speech.

Keep three results distinct:

1. **Local dictation baseline:** A conventional local speech recognizer, visible recording controls, raw transcript, conservative cleanup, and a user-controlled copy/insert action. This gives a useful fallback before custom training.
2. **NCM-Edit:** A trained, transcript-conditioned NCM that makes conservative formatting edits. This is the first custom model because it avoids acoustic-model training.
3. **NCM-ASR:** A research model conditioned directly on acoustic features that predicts a multiscale text-code hierarchy. It must not use a completed ASR transcript as its input. Build it only after tokenizer, data, and backend gates pass.

NCM means Next-Concept Modeling: a validated multiscale discrete text representation followed by a generator that predicts each level in parallel, from coarse to fine. A normal autoregressive editor, a speech-recognizer-plus-editor pipeline, or the existing coding-agent model does not count as direct audio-conditioned NCM-ASR.

## 2. Hardware and software confirmed on 2026-11-28

| Resource | Observed state | Planning consequence |
|---|---|---|
| OS and kernel | Arch Linux, x86_64, kernel 7.3.6-arch1-1 | Keep the working desktop and graphics stack intact; use a separate project environment. |
| CPU | Intel Core i7-4770, 4 cores / 8 threads | CPU is the reliable development and correctness path; measure its training rate before estimating run times. |
| System memory | 16 GiB physical; about 8.1 GiB available at inspection; 15 GiB swap, about 3.7 GiB in use | Avoid keeping large teacher, encoder, and student models in memory together. Stream or memory-map data. |
| Disk | 475 GiB filesystem, about 144 GiB free | Enough for a bounded pilot; check model and cache sizes before each download. |
| Main discrete GPU | AMD Radeon RX 580 2048SP / Polaris 20, 8 GiB VRAM; about 1.37 GiB in use at inspection | Main candidate for acceleration, subject to a real workload test. Reserve desktop memory. |
| Integrated GPU | Intel HD Graphics 4600; Vulkan reports incomplete support | Do not plan model training on it. |
| Vulkan | Mesa RADV 26.3.1 enumerates the RX 580; Vulkan API 1.4.363 was reported | The current ncm-lab micro tokenizer and generator training paths both completed strict Vulkan smoke runs. Larger and speech-specific runs still need measurement. |
| PyTorch environment | Python 3.12.16, PyTorch 2.15.0+cpu; no HIP/CUDA device reported; torchvulkan installed | The project uses torchvulkan for RX 580 training; this is separate from PyTorch HIP/CUDA support. |
| Other software | torchvulkan package, ffmpeg, and cmake are present; rocminfo, rocm-smi, whisper-cli, and sounddevice are absent | torchvulkan and Vulkan are candidates to probe. CPU ASR must be built or installed in an isolated project environment. |
| Project assets | Current data and checkpoints are for coding tasks; no speech corpus, speech checkpoint, or audio evaluation set was found in this repo | Do not train a speech model on the existing coding-agent JSONL or promote its checkpoints as speech models. |

The Vulkan device check needed a headless invocation with implicit layers disabled because the default loader encountered desktop-layer and display errors. The successful listing identified the RX 580 and Intel iGPU. The project trainer subsequently completed strict Vulkan training and checkpoint reload smoke runs on the RX 580. No PyTorch HIP runtime was found.

### RX 580 training smoke, 2026-11-28

The existing ncm-lab trainer completed two tokenizer optimizer steps and two NCM generator optimizer steps with `TORCHVULKAN_STRICT=1` and `--device vulkan`. The trainer reported `AMD Radeon RX 580 2048SP (RADV POLARIS10)` for both stages and did not fall back to CPU.

- Dataset: `data/agent_pairs.jsonl` (coding-agent text pairs), 13,456 training rows and 1,520 validation rows.
- Tokenizer: batch 1, sequence length 32, levels `[1, 2, 4, 8, 16, 32]`, latent width 16, codebook size 16; training loss moved from 6.2805 to 5.9322.
- Generator: batch 1, width 32, one layer, four heads; training loss moved from 3.2059 to 3.1701.
- Both checkpoints saved under `artifacts/gpu-training-smoke-20261128-1/` and reloaded through the project checkpoint/model code on CPU.

This proves that the current project can execute tiny NCM tokenizer and generator training updates on the RX 580 through torchvulkan. It does not establish speech-model compatibility, useful model quality, long-run stability, throughput, or whether a larger configuration fits. Keep the speech-specific smoke and benchmark gates below.

At the inspection snapshot the RX 580 had roughly 6.6 GiB free. Use a measured free-memory reading for each experiment; initially cap a training job around 70–75% of free VRAM and reduce batch or output length if desktop use changes. This is a starting guardrail, not a fit guarantee.

### Future 4 GiB GPU

The additional GPU is not visible in the current device inventory. Its vendor, model, architecture, driver, and runtime support are unknown. Treat “4 GiB” as the only known fact until access is provided and the device is identified.

When it becomes available:

- Repeat the hardware inventory and record its PCI ID, exact name, total/free VRAM, driver, and supported compute runtime.
- Test it as a separate worker first: audio inference, feature extraction, or a small training smoke test, depending on the supported backend.
- Keep the RX 580 and 4 GiB card as separate devices. Do not add their VRAM together or plan distributed training across them.
- Do not run both GPUs concurrently until memory pressure, thermals, and throughput are measured. The host has 16 GiB RAM and active swap.
- Consider it for NCM training only if a complete forward, backward, optimizer, checkpoint-save, and reload smoke succeeds without errors and leaves memory headroom. Otherwise use CPU or a verified RX 580 path.

## 3. Project boundary

The current ncm-lab repository is a coding-agent prototype with its own byte-oriented NCM experiments. Its uncommitted worktree is substantial. The speech plan should not reuse its datasets or checkpoints as speech data and should not mix speech changes into that working tree by default.

When implementation begins, use a separate sibling project or an isolated branch/worktree. Keep speech audio, transcripts, caches, checkpoints, and reports separate. Reuse code only after inspecting the actual tokenizer, generator, license, and interfaces; shape compatibility alone is not proof of NCM compatibility.

The Stanford blueprint is the architecture reference. This plan is the practical execution order. Its stages below are gates: a later, more expensive stage starts only when its prerequisites have evidence.

## 4. Stage plan

### Stage 0 — Establish a reproducible environment

**Actions**

- Create a hardware report from the read-only commands below and keep the observed snapshot above.
- Create a separate Python environment for the speech project. Do not replace the current ncm-lab environment or graphics drivers.
- Pin the selected Stanford NCM revision, PyTorch build, ASR source revision, and model artifacts. Record licenses and hashes.
- Test CPU PyTorch first. The tiny RX 580 torchvulkan training smoke is recorded above; measure throughput and memory on the intended speech configuration before a longer run. Check the official AMD compatibility information for the exact stack before considering any ROCm install.

**Exit gate**

- The project imports and runs a tiny deterministic CPU tensor update.
- Any Vulkan or HIP training claim is backed by a small end-to-end optimizer update, checkpoint save/reload, finite loss, finite gradients, and repeatable output.
- If a GPU path fails, keep it out of the training plan and continue with CPU measurements. Do not spend time changing the host driver stack before the CPU baseline exists.

Suggested inventory commands, to run when producing a saved report:

~~~sh
{
  date -Is
  uname -srmo
  lscpu
  free -h
  df -h .
  lspci -nnk | grep -A3 -Ei 'VGA|3D controller|Display controller'
  for d in /sys/class/drm/card*/device; do
    echo "$d"
    for f in vendor device mem_info_vram_total mem_info_vram_used; do
      test -r "$d/$f" && { printf '%s=' "$f"; cat "$d/$f"; }
    done
  done
  env -u DISPLAY -u WAYLAND_DISPLAY VK_LOADER_LAYERS_DISABLE='~implicit~' vulkaninfo --summary
  .venv/bin/python -c 'import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())'
} 2>&1 | tee reports/hardware.txt
~~~

Use the speech project's Python path in the final command after that environment exists; the current repo's .venv is shown only as the snapshot reference.

### Stage 1 — Build the conventional local ASR baseline

**Actions**

- Pin and build whisper.cpp in a separate vendor/build directory with CPU support first. Keep the source revision and build options in a report.
- Use a small English checkpoint first. Review its exact size and license before downloading.
- Evaluate the same 20 licensed or consented audio clips on CPU. Include different durations, punctuation, numbers, names, negation, and silence/noise cases.
- Record raw transcripts, WER and CER, critical-span accuracy, real-time factor, warm p50/p95 latency, peak RAM, and failure count.
- Build the Vulkan variant only after CPU output is reproducible. Compare outputs and speed on the same clips. Keep CPU fallback if Vulkan is unavailable or slower.
- Start with audio-file input. Add explicit microphone recording only after file transcription is reliable.

Example CPU build after reviewing the upstream revision and its license:

~~~sh
git clone https://github.com/ggml-org/whisper.cpp.git vendor/whisper.cpp
cd vendor/whisper.cpp
git rev-parse HEAD  # record this exact revision before building
cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=OFF
cmake --build build-cpu --parallel 2
./build-cpu/bin/whisper-cli --help
~~~

Use the pinned commit for later rebuilds. Download the selected model only after recording its license and size; check the built CLI's help because options can change by revision.

**Exit gate**

- Offline CPU transcription works from a documented command.
- A 100-utterance held-out baseline manifest and raw metric counts are saved before evaluating an NCM candidate.
- Vulkan is marked available only after the chosen binary selects the RX 580 and completes the same comparison without corruption or crashes.

### Stage 2 — Deliver the useful V1 dictation path

**Actions**

- Implement a local CLI that accepts an audio file, runs the CPU ASR baseline, prints the raw transcript, and offers conservative cleanup as a separate output.
- Keep verbatim and clean modes. Do not globally delete words such as “like,” “right,” or “actually.”
- Keep the raw transcript as fallback. Let the user inspect and copy the result; do not submit text to another app automatically.
- For microphone use, require a visible, explicit start/stop action, support cancel, discard temporary audio by default, and never capture in the background.
- Add clipboard or desktop insertion only after the CLI path is stable and the target desktop API is confirmed.

**Exit gate**

- Works offline after its required model files are installed.
- Handles missing device/model errors and cancellation without losing the visible raw transcript.
- Completes 100 repeated requests without a memory leak or unexpected audio retention.

### Stage 3 — Audit and validate the NCM text representation

**Actions**

- Inspect the pinned Stanford implementation and checkpoint configuration. Record the actual license, tokenizer vocabulary, hierarchy levels, codebook sizes, special IDs, supported output lengths, decoder, generator, and available training path.
- Run a public text-generation or tokenizer example on CPU before adapting it. Do not assume a released text checkpoint is an audio recognizer.
- Build a tokenizer oracle set of 200–500 held-out strings: ordinary dictation, names, acronyms, dates, amounts, punctuation, negation, self-corrections, Unicode, and technical terms.
- Measure exact reconstruction, WER/CER, and exact preservation of critical spans. Keep the example manifest and outputs.

**Exit gate**

- The compatible tokenizer, decoder, and hierarchy are understood and load reproducibly.
- Require at least 99% exact string reconstruction on the oracle set and zero unexplained errors on annotated names, numbers, negations, and identifiers. If this gate fails, choose or repair the representation before training a generator.
- The chosen checkpoint supports the lengths and vocabulary used by the training examples. Do not silently truncate.

### Stage 4 — Train the first custom model: NCM-Edit

**Purpose**

NCM-Edit receives raw ASR text and produces a conservative cleaned version. It is useful as a custom learned model but is not direct speech recognition.

**Actions**

- Start with 128–256 reviewed training pairs to validate data format, target-code caching, and a micro-model overfit smoke.
- If the smoke is sound, create a 2,000–5,000 pair pilot using licensed text/audio transcripts, synthetic perturbations with known targets, and manual review. Label each source and transformation.
- Group splits by speaker/session/document before augmentation. Keep all variants of one source in the same split. Reserve an untouched test set.
- Include no-op pairs, correct capitalization, punctuation, filler handling, clear self-correction, names, numbers, and hard cases where the correct target is unchanged.
- Cache frozen tokenizer targets once. Train only the small generator/editor layers first. Do not load an unnecessary speech teacher during student updates.
- Begin with a single supported text-length bucket, FP32, microbatch 1, gradient accumulation, and a small generator (starting candidate: width 128, 2–4 blocks, 4 heads). Count actual parameters and measure peak memory before increasing width, depth, or length.
- Train and evaluate on CPU first for correctness. Attempt RX 580 acceleration only after Stage 0's GPU gate.

**Exit gate**

- The model can overfit a tiny set and generate through the same free-running path used at inference.
- On at least 200 held-out examples, compare NCM-Edit with raw ASR and deterministic cleanup. Report exact unchanged rate, edit precision/recall where annotated, critical-span changes, WER/CER, latency, and fallback rate.
- Enable the editor only if it improves the predeclared editing measure without unexplained changes to protected spans. Keep it optional and preserve raw output.

### Stage 5 — Run a direct audio-conditioned NCM-ASR pilot

Start only after Stages 0–4 pass. This is the research goal.

**Actions**

- Select a small, licensed speech corpus and inspect its exact release terms. Begin with 1–5 hours of clean read speech; document that read speech does not represent spontaneous dictation.
- Split by speaker/session before augmentations. Retain untouched speakers for final evaluation.
- Use a frozen pretrained acoustic encoder. First prove feature extraction, masks, sample rates, valid lengths, and cache/reload. Cache features so the encoder and student are not both resident during generator training.
- Train a small acoustic adapter plus NCM generator to predict the validated transcript-code hierarchy. The generator's input must be acoustic features, not Whisper's completed transcript.
- Establish a matched CTC or conventional ASR baseline on the same audio, split, and normalization. Include an oracle-length experiment only as a labeled diagnostic; report predicted-length results for the actual model.
- Smoke on 16–64 clips, then run a 1–5 hour pilot only after measured updates fit the memory and time budget.
- Add a shuffled-audio control: correct audio should outperform mismatched audio. Also test silence, clipped audio, long clips, and critical spans.
- Keep feature dtype, encoder revision, tokenizer hash, dataset manifest, split hash, run configuration, seed, checkpoint hash, and metrics with each run.

**Exit gate**

- Predictions change appropriately with the audio condition; shuffled audio degrades performance.
- Report corpus WER/CER, exact critical-span accuracy, length failure rate, latency, peak VRAM/RAM, and examples of errors on held-out speakers.
- Keep native NCM experimental unless it matches or improves on the conventional baseline at an acceptable latency and has no unexplained critical-span regressions. The NCM-Edit/V1 fallback remains available.

### Stage 6 — Integrate context and desktop controls

Do this after raw recognition and editing are independently measured.

- Use only user-provided, locally stored context. Show which vocabulary terms are active for a request.
- Test the same audio with relevant, irrelevant, confusable, and absent context. A term in a dictionary must not be inserted without acoustic evidence.
- Keep recording visible and user initiated. Do not persist audio or transcripts by default.
- Add preview, cancel, raw fallback, deletion controls for any optional history, and a documented offline mode.
- Do not treat spoken content as executable commands or application instructions.

## 5. Model and memory settings for these devices

| Workload | RX 580 8 GiB | Future GPU 4 GiB |
|---|---|---|
| Initial use | Primary acceleration candidate; micro NCM training smoke passed | Auxiliary worker only after identity and backend checks |
| First NCM training run | Small generator, microbatch 1, FP32; increase only from measured headroom | Micro-model, microbatch 1; gradient accumulation; shorter supported bucket if needed |
| Feature preparation | Possible if the verified encoder runtime fits; otherwise CPU | Candidate for separate preprocessing/inference job if supported |
| Multi-GPU | Defer | Defer |
| Capacity accounting | Measure free VRAM at idle and during representative update | Measure independently; never add capacity to RX 580 |

For training, count parameters and optimizer state, but profile activations and temporary workspace too. Use cached features and code targets, short fixed batches, and checkpointing. Do not begin with full-model fine-tuning, large batch sizes, BF16 assumptions, multi-GPU distribution, or custom kernels. The first useful model size is determined by the tokenizer's actual output heads and measured memory, not a parameter-count slogan.

## 6. Data, provenance, and experiment records

- Use licensed public corpora or recordings made with explicit permission. Check the exact dataset revision and terms before downloading or processing.
- Do not use personal browser sessions, private conversations, contacts, or background microphone capture as training data.
- Keep audio local and temporary by default. Avoid putting recordings or sensitive transcripts in Git.
- Use a manifest containing sample ID, source/revision, license, speaker/session/document group, language, duration, transcript reference, split, preprocessing revision, and consent status where applicable.
- Keep train/dev/test splits grouped before augmentation. Do not tune against the final test set.
- Each run records code revision, config hash, dataset and split hashes, tokenizer/encoder/checkpoint hashes, seed, device/runtime, actual parameter counts, update count, throughput, peak memory, metrics, and stop reason.
- Use null or “not run” for unmeasured values. Never infer task quality from training loss alone.

## 7. Stop and continue rules

- If CPU ASR is not reproducible, fix the audio/runtime path before training.
- If the current Vulkan or future GPU fails the complete optimizer smoke, keep it out of training and continue on CPU.
- If the tokenizer changes names, numbers, negation, or identifiers, do not train a speech generator on that representation.
- If NCM-Edit cannot beat deterministic cleanup on held-out data, keep the raw/cleanup fallback and revise the data or objective before scaling.
- If NCM-ASR does not show useful held-out quality or latency against the matched baseline, report the result and keep it experimental.
- Do not scale hours, model width, training steps, or GPU complexity until the preceding measured gate passes.

## 8. First implementation sequence

1. Preserve this hardware snapshot and create the speech project in an isolated directory/environment.
2. Build a pinned CPU whisper.cpp baseline and evaluate a small fixed audio set.
3. Deliver the file-based offline dictation CLI with raw output and fallback.
4. Audit upstream NCM and run the tokenizer oracle.
5. Build and evaluate a small NCM-Edit pilot.
6. Only then run the direct acoustic NCM-ASR smoke and compare it with CTC/conventional ASR.
7. Re-inventory the 4 GiB GPU when access is available and add it only where measured results justify it.

## 9. References

- [Stanford NCM speech model blueprint](Stanford_NCM_Speech_Model_Blueprint.md)
- [Stanford NCM project page](https://scalingintelligence.stanford.edu/pubs/ncm/)
- [NCM paper](https://arxiv.org/abs/2610.14162)
- [Official NCM implementation](https://github.com/HazyResearch/ncm)
- [Whisper.cpp](https://github.com/ggml-org/whisper.cpp)
- [AMD ROCm compatibility information](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html)
- [PyTorch HIP semantics](https://docs.pytorch.org/docs/stable/notes/hip.html)

The machine snapshot above is local evidence. All model sizes, budgets, and acceptance gates are proposed starting points; validate them in the isolated project. This plan does not claim that the hardware can train native speech NCM until the measured smoke and held-out gates pass.
