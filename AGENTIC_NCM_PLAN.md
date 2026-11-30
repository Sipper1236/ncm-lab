# Build an Agentic NCM: Evidence, Plan, and Execution Log

**Status:** active research plan; remote continuation is blocked
**Updated:** 2026-11-30
**Scope:** turn the workspace-tool prototype into a small NCM coding agent that
can inspect a project, make bounded edits, run tests, repair failures, and stop
only after independent verification. This plan does not claim to reproduce the
Stanford paper's model or results.

The short status and immediate sequence remain in [NEXT_STEPS.md](NEXT_STEPS.md).
This file contains the full plan, evidence, commands, acceptance gates, and a
dated record of execution.

## 1. What “agentic NCM” means here

The model must make a sequence of decisions where each decision depends on the
task and the observations returned by earlier tools:

```text
task and workspace state
        ↓
NCM predicts an action from coarse to fine
        ↓
runtime parses and validates the action
        ↓
bounded tool runs and returns an observation
        ↓
updated history/state becomes the next model input
        ↓
tests pass → final response is accepted
```

The first target is a small Python project with `list_files`, `read_file`,
`write_file`, `inspect_diff`, and host-configured `run_tests` tools. The model
does not receive an unrestricted shell, network access, package installation,
or control over the test command. The runtime owns those boundaries and owns
the final success check.

“Agentic” requires more than generating a valid JSON object or reaching low
teacher-forced loss. The model must use observations, recover from a failed
change, pass tests on unseen inputs, and avoid false success claims. NCM is the
candidate architecture; a matched autoregressive model is the control.

## 2. Current evidence

The table distinguishes the existing command-line script agent from the newer
workspace-tool experiment. They use different data and evaluations.

| Area | Observed result | Evidence |
|---|---|---|
| Selected CLI checkpoint | 73/203 episodes; 54.88% raw-valid actions | [`NEXT_STEPS.md`](NEXT_STEPS.md), fixed rollout artifacts |
| Workspace training data v4 | 3,584 rows, 256 task groups, 972 unique prompts; four task families | `data/agent_workspace_pairs_v4.jsonl` |
| Workspace training data v5 | 3,584 rows, 256 task groups, 990 unique prompts; four task families | `data/agent_workspace_pairs_v5.jsonl` |
| Workspace NCM | 0/8 successes for seed 43; 0% raw-valid actions in that run; no tests ran | [`workspace-v4-mixed256-training.json`](artifacts/eval/workspace-v4-mixed256-training.json) |
| Two-seed workspace NCM | 0/16 successes; 20.72% aggregate raw-valid actions | Same training report |
| Matched byte-AR workspace model | 0/16 task successes; 93.1% aggregate raw-valid actions, but no writes or tests | [`ar-byte-v1-mixed-training.json`](artifacts/eval/ar-byte-v1-mixed-training.json) |
| NCM tokenizer, 64-code configuration | 24/64 exact workspace actions; 97.54% aligned byte accuracy | [`ncm-workspace-v4-tokenizer-diagnostics.json`](artifacts/eval/ncm-workspace-v4-tokenizer-diagnostics.json) |
| NCM tokenizer, 256-code configuration | 20/64 exact workspace actions; 91.97% aligned byte accuracy | [`workspace-v4-mixed256-workspace-diagnostics.json`](artifacts/eval/workspace-v4-mixed256-workspace-diagnostics.json) |
| Reviewed teacher set v2 | 40 rows from eight accepted episodes; all four task families | `data/agent_workspace_teacher_pairs_quality_v2.jsonl` and metadata |
| Teacher quality exclusions | Earlier reverse trace repeated a write; an earlier add trace hard-coded the sample. v8 and automated seed-51 uppercase/is_even traces duplicated known prompts and were not merged | Quality v2 metadata and raw v8/v9/seed-51 metadata |
| Mixed training candidate v5 | 3,606 rows across 260 groups: v5 synthetic corpus plus 22 accepted teacher rows | `data/agent_workspace_teacher_mix_v5.jsonl` |
| Mixed data hash | `bd6609b3a113122478f9a931bec7e252f7deeafe371b01858641f4b7f125f90b` | `sha256sum data/agent_workspace_teacher_mix_v5.jsonl` |
| Mixed training candidate v6 | 3,612 rows across 261 groups; 1,018 unique prompts and zero prompt conflicts | `data/agent_workspace_teacher_mix_v6.jsonl` |
| Mixed v6 data hash | `d6adf211d930ec8cdf92719e05b48a8e2b495a0d9f597918e7a7ec0a69ac39da` | `sha256sum data/agent_workspace_teacher_mix_v6.jsonl` |
| Synthetic candidate v8 | 14,336 rows, 1,024 groups, 13,358 unique prompts; zero exact train/validation prompt overlap | `data/agent_workspace_pairs_v8.jsonl` |
| Reviewed mixed candidate v9 | 14,376 rows, 1,032 groups, 13,398 unique prompts; zero conflicts and zero split overlap | `data/agent_workspace_teacher_mix_v9.jsonl` and metadata |
| NCM v2 generator | 10,000 RX 580 steps on mixed v8; validation loss 0.0180; full task suite not yet run | `artifacts/agentic-ncm-v2/` |
| Unattended seed-51 batch | Four raw episodes passed; two duplicate groups filtered; nine new rows used for remote cycle 1 | `artifacts/agentic-ncm-autoloop/teacher/` and `runner.log` |
| Current execution layout | Qwen runs locally on RX 580; NCM training runs on `macbookpro` CPU through raw SSH | `scripts/keep_distilling.py`; systemd unit `ncm-autodistill.service` |
| Lossless final-byte diagnostic | 64/64 exact reconstructions at the direct final level | `artifacts/eval/agentic-ncm-v1-tokenizer-diagnostics.json` |
| NCM v1 held-out smoke | 0/8 task successes; 15.62% raw-valid actions | `artifacts/eval/agentic-ncm-v1-heldout-smoke.jsonl` |
| NCM v1 training-template smoke | 0/8 task successes; 29.69% raw-valid actions | `artifacts/eval/agentic-ncm-v1-train-smoke.jsonl` |
| Matched AR v1 held-out smoke | 0/8 task successes; 96.36% raw-valid actions | `artifacts/eval/agentic-ar-v1-heldout-smoke.jsonl` |
| Matched AR v1 training-template smoke | 4/8 task successes; 98.33% raw-valid actions; successes were add and uppercase | `artifacts/eval/agentic-ar-v1-train-smoke.jsonl` |

The legacy decoder can alter punctuation, identifiers, and code even when byte
accuracy looks high. The opt-in final-byte representation now removes that
particular loss, but the first full NCM generator still produces malformed
tool JSON. The matched AR control generates valid actions more often, but
repeats reads and tests on held-out prompts. Neither currently establishes a
useful agent loop.

## 3. Execution principles

1. Keep the successful command-line checkpoint separate. Workspace work remains
   opt-in until it clears the release gates.
2. Keep the evaluation manifest, split seed, model size, and parameter budget
   fixed when comparing candidates.
3. Preserve task groups across train, validation, and test splits. Never place
   a prompt and its near-duplicate recovery row in different splits.
4. Store teacher actions and tool observations, not private reasoning text.
   Reject episodes unless the configured tests pass and the test files remain
   unchanged.
5. Measure complete episodes and task success. Use per-level loss, codebook
   usage, and byte accuracy to diagnose failures, not to select a winner alone.
6. Keep generated data, checkpoints, reports, and manifests identified by
   hashes and explicit seeds.
7. Do not promote, publish, or replace a default checkpoint based on a small
   pilot. Human integration and remote-promotion authority remain with the
   project owner.

## 4. Ordered plan

### Phase 0 — Freeze the baseline and inventory

**Status: done; keep the artifacts as a reference.**

- The current user-facing baseline remains the seed-43 CLI checkpoint.
- The workspace NCM-v4, workspace byte-AR-v1, tokenizer diagnostics, and
  workspace-v4 rollout reports are retained for comparison.
- The v5 synthetic workspace corpus has 3,584 rows over 256 groups and 990
  unique prompts. Mixed v5 adds 22 accepted teacher rows, for 3,606 rows
  across 260 groups. Mixed v6 adds six more accepted teacher rows, for 3,612
  rows across 261 groups with 1,018 unique prompts and no conflicts.
- The v8 synthetic corpus has 14,336 rows over 1,024 groups, 13,358 distinct
  prompts, and no exact prompt overlap across its seed-42 group split.
- Quality v2 contains 40 reviewed rows across eight episodes. Mix v9 contains
  14,376 rows across 1,032 groups, 13,398 distinct prompts, no conflicting
  labels, and no train/validation prompt overlap.
- NCM v2 finished 10,000 generator steps on the RX 580 with validation loss
  0.0180. This metric does not establish task success.
- Qwen3.8 Q4_K_M was copied from the MacBook to the local RX 580 host over raw
  SSH; the GGUF checksums match. Local llama.cpp serves Qwen at
  `127.0.0.1:8080` at about 21 generated tokens per second. The old remote
  Qwen server was stopped to free MacBook CPU and memory.
- The unattended runner synced the complete NCM source to
  `$HOME/Projects/ncm-teacher-distill`, installed Python 3.12 and CPU
  Torch there, and uploaded the NCM v2 generator/tokenizer bootstrap. Its first
  seed-51 batch accepted all four raw traces; two prompts duplicated existing
  quality rows, so only add and reverse (nine rows) entered remote cycle 1.
  Remote NCM training uses CPU; local Qwen uses Vulkan0 on the RX 580.
- The active `ncm-autodistill.service` persists after Codex exits. Its state,
  accepted local rows, logs, and data snapshots are under
  `artifacts/agentic-ncm-autoloop/`; remote checkpoints remain on macbookpro.

**Exit evidence:** each candidate report records data, tokenizer, generator,
manifest hashes, seeds, device, and episode metrics.

### Phase 1 — Make teacher traces efficient and trustworthy

**Status: in progress; ten unique reviewed episodes, 20-episode gate unmet.**
Quality v2 has 40 rows from eight episodes; seed 51 added two nonduplicate
episodes and nine rows. All four seed-51 episodes passed their tests, but exact
prompt duplicates for uppercase and is_even were discarded. The automated
runner keeps collecting with new seeds and refuses conflicting labels, failed
tests, non-general implementations, repeated group IDs, and exact train/test
prompt overlap. Its limit remains 20 unique reviewed episodes.

#### 1.1 Improve the tasks and tests

- State the general behavior in the task prompt; do not expose only a single
  example input/output pair for tasks such as addition.
- Give each generated project multiple independent tests: the sampled case,
  edge cases, and at least one additional value. Keep those tests out of the
  model prompt.
- Keep task family, prompt template, input seed, and solution pattern in the
  metadata so splits can hold out each dimension deliberately.
- Add project tasks beyond the four current function repairs only after the
  action loop and exact byte path are stable.

#### 1.2 Enforce good collection traces

- After a `write_file`, allow at most one `read_file` or `inspect_diff`, then
  require `run_tests` before another edit or final answer. If tests fail, allow
  another inspect/edit/test cycle.
- Reject duplicate actions, writes to tests, writes outside `app.py`, changed
  test hashes, final-before-passing-tests, overlong actions, and step-limit
  episodes.
- Save only accepted prompt/action rows. Save rejection reason, step count,
  action types, latency, and token counts in metadata; do not save reasoning.
- Keep the v3 rejected metadata for audit. Do not merge its empty JSONL file
  into training data.

#### 1.3 Collect a useful teacher set

- First collect a small follow-up covering all four existing families using
  the improved tests and collector guard.
- Inspect every accepted trace for unnecessary special cases, repeated reads,
  premature finals, and test usage before merging it.
- Then vary prompt wording and input values. Keep entire teacher episodes in a
  single split and report acceptance rate by family.

**Exit gate:** at least 20 accepted episodes across all four families, no
reasoning text in rows, all episodes pass independent project tests, and no
write-before-test violations in accepted traces. This is a minimum data
quality gate, not enough evidence for broad generalization.

### Phase 2 — Make NCM action decoding lossless

**Status: implemented and representation-verified on 64 validation pairs.**

The present learned VQ decoder changes bytes in JSON and Python. Increasing the
codebook size did not fix it. The opt-in lossless-final-level mode is now in
place:

1. Keep the existing coarse residual VQ levels as learned context codes.
2. Make the final full-resolution target codes the original byte IDs, including
   EOS and padding IDs, rather than another lossy vector quantization.
3. Let the NCM generator predict these final byte IDs as its last level.
4. Decode the predicted final IDs directly with `decode_bytes`; do not pass
   generated actions through the lossy latent-to-byte decoder.
5. Keep old tokenizer/checkpoint behavior unchanged unless the checkpoint
   explicitly enables the lossless mode.
6. Update sampling and tokenizer diagnostics to identify the exact decoding
   path. Record that exact reconstruction is guaranteed by the representation;
   generation accuracy is still measured separately.

Focused coverage is in `tests/test_lossless_output.py`,
`tests/test_teacher_guard.py`, and `tests/test_keep_distilling.py`; all 21
tests pass. The tokenizer trained for 5,000 steps and the current generator
completed 10,000 RX 580 steps. Its 0.0180 validation loss is diagnostic only.
The selected CLI count-words regression still passes with its existing
checkpoint.

**Exit gate:** representation, backward-compatibility, and strict-decoding
checks pass. End-to-end generation quality is tracked in Phases 3–4.

### Phase 3 — Build a matched training set and train candidates

**Status: remote continuation is blocked.** NCM v1 scored 78/128 on
training-template wording and 0/128 on held-out wording. NCM v2 completed
10,000 generator steps on mixed v8 with validation loss 0.0180, but it is a
bootstrap checkpoint, not a validated agent. The Qwen teacher was moved to the
RX 580 host and remote NCM training to the MacBook CPU. Seven completed
autoloop held-out evaluations scored 0/8 or 1/8; the best was 1/8. Cycle 8
evaluation failed. Cycle 9 repeatedly fails because the remote launcher cannot
import ncm_lab, and later SSH attempts time out. The local runner service is
currently inactive.

- The persistent runner is scripts/keep_distilling.py, normally managed by
  ncm-autodistill.service. It filters traces, updates mixed data, transfers it
  over raw SSH, trains a 1,000-step CPU increment, and saves a held-out smoke
  evaluation. The unit is currently inactive; the local collector is not active.

- Its starting tokenizer/generator are the RX 580 v2 artifacts; remote
  checkpoints are kept by cycle under
  `$HOME/Projects/ncm-teacher-distill/artifacts/agentic-ncm-autoloop/`.
- Keep the fixed group split, record each data hash, and add each accepted
  teacher episode at most once.
- Do not promote or replace the selected CLI checkpoint. These remote cycles
  remain exploratory until the full fixed evaluation passes.

Historical NCM v1 reference configuration (the unattended runner has its
current remote CPU settings in `scripts/keep_distilling.py`):

```sh
TORCHVULKAN_STRICT=1 uv run --extra vulkan ncm-train \
  --stage tokenizer \
  --data data/agent_workspace_teacher_mix_v5.jsonl \
  --output artifacts/agentic-ncm-v1 \
  --device vulkan \
  --steps 5000 --batch-size 4 --eval-pairs 64 \
  --prefix-len 512 --seq-len 256 \
  --latent-dim 64 --codebook-size 64 --tokenizer-layers 2 \
  --lossless-final-level --seed 43 --split-seed 42
```

Then train the generator from the saved tokenizer using the same dataset,
`--seed 43 --split-seed 42`, `--generator-width 128`,
`--generator-layers 2`, and `--corruption 0.3`:

```sh
TORCHVULKAN_STRICT=1 uv run --extra vulkan ncm-train \
  --stage generator \
  --data data/agent_workspace_teacher_mix_v5.jsonl \
  --output artifacts/agentic-ncm-v1 \
  --tokenizer artifacts/agentic-ncm-v1/tokenizer.pt \
  --device vulkan \
  --steps 1500 --batch-size 4 --eval-pairs 64 \
  --prefix-len 512 --seq-len 256 \
  --generator-width 128 --generator-layers 2 --corruption 0.3 \
  --seed 43 --split-seed 42
```

Train the AR control with `python src/ncm_lab/ar_baseline.py` on the same data,
seed, split, and training budget. For this configuration the
tokenizer has 203,203 parameters and the NCM generator has 682,179, for 885,382
total. An AR model with width 168 and two layers has 898,387 parameters, 1.47%
more than the NCM total.

```sh
TORCHVULKAN_STRICT=1 uv run --extra vulkan python src/ncm_lab/ar_baseline.py \
  --data data/agent_workspace_teacher_mix_v5.jsonl \
  --output artifacts/agentic-ar-v1 \
  --device vulkan \
  --steps 1500 --batch-size 4 --eval-pairs 64 \
  --prefix-len 512 --seq-len 256 --width 168 --layers 2 --heads 4 \
  --seed 43 --split-seed 42
```

**Exit gate:** both candidates train from the same data hash and split; the
NCM checkpoint emits exact bytes through the lossless final level; parameter
counts and training budgets are reported.

### Phase 4 — Evaluate complete agent episodes

**Status: NCM v1 full suites are complete; NCM v2 still needs full evaluation.**
The NCM v1 continuation scored 78/128 (60.94%) on training-template
wording and 0/128 on held-out wording. Raw-valid action rates were 80.4% and
45.5%, respectively. Training-template successes by family were add 24/32,
reverse 14/32, uppercase 25/32, and is_even 15/32. Held-out success was zero
for every family, and the 148 test runs in that suite all failed. The full
rollouts and hash-identified summary are in
[`artifacts/agentic-ncm-v1-long/training-report.json`](artifacts/agentic-ncm-v1-long/training-report.json).
The matched AR control still needs a full-size suite on the same cases. The
unattended runner currently records only a two-cases-per-family held-out smoke
after each remote training cycle; those smokes do not replace the fixed
32-case-per-family evaluation.

- Evaluate train-template prompts separately from held-out prompt templates.
- Use a fixed seed and at least 32 new cases per family for each prompt set.
- Report exact task success, raw-valid action rate, parser recovery, actions by
  tool and state, number of tests run, repair success, repeated actions,
  false-final attempts, latency, model evaluations, and peak memory.
- Compare the NCM and AR candidates on the same cases. Also run the selected
  CLI checkpoint on its existing regression manifest to detect regressions.
- Preserve complete rollout JSONL and a summary JSON beside each checkpoint.

Evaluation commands:

```sh
TORCHVULKAN_STRICT=1 uv run --extra vulkan python scripts/evaluate_workspace_agent.py \
  --backend ncm --device vulkan \
  --tokenizer artifacts/agentic-ncm-v1/tokenizer.pt \
  --generator artifacts/agentic-ncm-v1/generator.pt \
  --prompt-set heldout --cases-per-family 32 --seed 2027 \
  --output artifacts/eval/agentic-ncm-v1-heldout.jsonl

TORCHVULKAN_STRICT=1 uv run --extra vulkan python scripts/evaluate_workspace_agent.py \
  --backend ar --device vulkan \
  --generator artifacts/agentic-ar-v1/generator.pt \
  --prompt-set heldout --cases-per-family 32 --seed 2027 \
  --output artifacts/eval/agentic-ar-v1-heldout.jsonl
```

**Exit gate:** the NCM performs at least one full inspect/edit/test/final loop
on a held-out project and reports no false accepted finals. Continue training
and debugging if its fixed-suite score is zero.

### Phase 5 — Test repair, generalization, and workspace boundaries

**Status: not complete.**

- Hold out input values, prompt templates, solution patterns, and eventually
  entire task families. Report these tiers separately.
- Add at least one test-failure repair episode per task family. Include syntax
  failure, runtime failure, and wrong-but-running output.
- Add small multi-file projects after single-file repairs work. Include
  traversal, symlink, disallowed extension, oversized file, changed test file,
  and malicious test-command cases in the runtime boundary suite.
- Confirm that tool execution remains sandboxed and model input never receives
  hidden expected values.
- Preserve the fixed manifests; create a new manifest when changing evaluation
  content rather than silently replacing old cases.

**Exit gate:** at least 200 evaluated episodes across multiple splits, zero
accepted false finals, zero workspace boundary violations, and reported
success on held-out prompts and failure repair.

### Phase 6 — Tune NCM and establish whether it helps

**Status: not complete.** Run one variable at a time after Phases 2–4 work.

| Ablation | Variants | Decision metric |
|---|---|---|
| Corruption | 0, 0.15, 0.30, 0.50 | Held-out episode success and repair |
| Corruption schedule | Constant and coarse-to-fine schedules | Exact final-byte accuracy and rollouts |
| Model size | Current width/depth and one larger candidate | Success gain per compute |
| Candidate count | One vs. bounded small candidate set | Success at matched wall-clock budget |
| Teacher signal | Synthetic-only vs. accepted teacher mix | Held-out semantic generalization |

The NCM-specific claim must be about the complete agent loop. Compare task
success, action validity, decisions per success, model evaluations, wall-clock
time, and memory. Do not compare paper numbers from Stanford's larger models
with this local prototype.

**Exit gate:** repeated seeds and matched AR runs show a reproducible NCM
quality or efficiency advantage, or the report honestly concludes that this
configuration has no demonstrated advantage.

## 5. Promotion gates

These are targets for changing the default workspace experience, not claims
about the current checkpoint.

| Measure | Target |
|---|---:|
| Held-out task success on supported families | ≥90% |
| Held-out prompt paraphrase success | ≥80% |
| Repair success after one injected failure | ≥80% |
| Raw-valid actions before parser recovery | ≥98% |
| False finals accepted despite failed checks | 0 / ≥200 episodes |
| Hidden verification failures | 0 |
| Workspace boundary violations | 0 in reviewed adversarial cases |
| Reproducibility | Two seeds and fixed manifests reported |
| NCM vs. matched AR | Both quality and end-to-end cost reported |

Missing a gate means the workspace agent remains experimental and opt-in. A
passing training loss or successful hand-picked demo does not replace these
checks.

## 6. Current files and commands

- Workspace NCM loop: `src/ncm_lab/agent.py`, `src/ncm_lab/model.py`.
- Bounded tools and project execution: `src/ncm_lab/agent_tools.py`,
  `src/ncm_lab/workspace.py`.
- Synthetic workspace data: `scripts/prepare_workspace_pairs.py`.
- Teacher collection and acceptance metadata:
  `scripts/distill_workspace_teacher.py`.
- Workspace rollout evaluator: `scripts/evaluate_workspace_agent.py`.
- Tokenizer diagnostics: `scripts/diagnose_tokenizer.py`.
- Dataset mixer: `scripts/merge_agent_pairs.py`.
- Existing workspace datasets: `data/agent_workspace_pairs_v1.jsonl` through
  `v8.jsonl`; reviewed teacher rows are in
  `data/agent_workspace_teacher_pairs_quality_v1.jsonl` and
  `data/agent_workspace_teacher_pairs_quality_v2.jsonl`.
- Persistent local-Qwen/remote-NCM runner: `scripts/keep_distilling.py`.
  It uses `ssh macbookpro`, writes state and logs under
  `artifacts/agentic-ncm-autoloop/`, and runs as
  `ncm-autodistill.service`.

The following commands rebuild the historical v5/v6 mixes:

```sh
uv run python scripts/merge_agent_pairs.py \
  --base data/agent_workspace_pairs_v5.jsonl \
  --extra data/agent_workspace_teacher_pairs_v1.jsonl \
  --output data/agent_workspace_teacher_mix_stage5.jsonl

uv run python scripts/merge_agent_pairs.py \
  --base data/agent_workspace_teacher_mix_stage5.jsonl \
  --extra data/agent_workspace_teacher_pairs_v2.jsonl \
  --output data/agent_workspace_teacher_mix_v5.jsonl

uv run python scripts/merge_agent_pairs.py \
  --base data/agent_workspace_teacher_mix_v5.jsonl \
  --extra data/agent_workspace_teacher_pairs_v6.jsonl \
  --output data/agent_workspace_teacher_mix_v6.jsonl
```

Rebuild the current reviewed mix with:

```sh
uv run python scripts/merge_agent_pairs.py \
  --base data/agent_workspace_pairs_v8.jsonl \
  --extra data/agent_workspace_teacher_pairs_quality_v2.jsonl \
  --output data/agent_workspace_teacher_mix_v9.jsonl
```

The teacher JSONL files are locally generated artifacts and are ignored by the
current `.gitignore` data rule. Review licensing and trace quality before
changing that rule or preparing a public release.

## 7. Execution log

| Date | Work | Result |
|---|---|---|
| 2026-11-24 | Built remote llama.cpp Vulkan server and ran Qwen3.8 Q4_K_M teacher over raw SSH | Server used remote Intel UHD 620; model cache is temporary in remote `/tmp` |
| 2026-11-24 | Collected v1 and v2 teacher traces | 22 accepted action rows across four passing episodes; checksums matched after transfer |
| 2026-11-24 | Tried stricter seed-44 `add` prompt | Repeated writes before tests; rejected, zero rows; metadata preserved |
| 2026-11-24 | Regenerated synthetic workspace corpus v5 | 3,584 rows, 256 groups, 990 unique prompts, zero prompt conflicts |
| 2026-11-24 | Added write-inspect-test collection guard and ran v5 `add` pilot over raw SSH | Rejected after `read_file, write_file, read_file, write_file` without tests; zero rows; metadata copied and verified; server then restarted for v6 |
| 2026-11-24 | Implemented lossless final-byte tokenizer mode | 13 focused tests pass; final direct-byte level exact on 64/64 diagnostic pairs; 8-step CPU smoke still 0/8 task success |
| 2026-11-24 | Mixed v5 synthetic rows with accepted v1/v2 teacher rows | 3,606 rows across 260 groups in `data/agent_workspace_teacher_mix_v5.jsonl` |
| 2026-11-24 | Trained NCM v1 on RX 580 | 5,000 tokenizer steps and 1,500 generator steps, strict Vulkan, seed 43; validation generator loss 0.1642 |
| 2026-11-24 | Trained matched AR control | 1,500 steps, strict Vulkan, seed 43, width 168; 898,387 parameters, 1.47% more than the 885,382-parameter NCM stack |
| 2026-11-24 | Evaluated 8-case train-template and held-out smokes | NCM 0/8 on both; AR 4/8 train-template and 0/8 held-out; raw-valid rates 29.69%/15.62% for NCM and 98.33%/96.36% for AR |
| 2026-11-24 | Collected guarded v6 teacher traces over raw SSH | One uppercase episode accepted (6 rows); three episodes rejected; JSONL and metadata hashes matched after transfer |
| 2026-11-24 | Mixed the v6 teacher rows into a new training file | 3,612 rows, 261 groups, 1,018 unique prompts, zero prompt conflicts; data hash `d6adf211d930ec8cdf92719e05b48a8e2b495a0d9f597918e7a7ec0a69ac39da` |
| 2026-11-24 | Started longer NCM continuation | 5,000 extra generator steps at learning rate 1e-4 on mixed v5; the teacher gate remains unmet |
| 2026-11-24 | Improved teacher recovery for repeated and malformed actions | Guard blocks now give a short observation, malformed outputs are omitted and retried, and guard checks precede duplicate rejection; 13 tests pass and the script checksum matches on `macbookpro` |
| 2026-11-24 | Replaced the condensed status-only next step with this full execution plan | Plan remains active; continue the NCM recovery, teacher data collection, and full episode evaluation |
| 2026-11-24 | Completed the 5,000-step NCM continuation and full 32-case-per-family evaluation | Validation loss 0.0270; 78/128 training-template successes and 0/128 held-out successes on the RX 580 |
| 2026-11-24 | Audited accepted teacher traces and mixed only the reviewed episodes | Excluded one repeated-write reverse trace and one sample-specific add branch; quality set has 22 rows across four episodes, and mixed v7 has 3,606 rows, 260 groups, and no prompt conflicts |
| 2026-11-24 | Fixed workspace prompt packing and synced it over raw SSH | The latest action/observation is retained by shortening task text; 14 unit tests pass; v8 is underway |
| 2026-11-24 | Completed synthetic candidate v8 and audited its group split | 14,336 rows, 1,024 groups, 13,358 unique prompts; zero exact prompt overlap across train and validation; data hash `1af2cb381cb68124fa6b8e7894acdc5a7033d49e24c25f978722b78cca3fcd9e` |
| 2026-11-24 | Collected Qwen v9 over raw SSH and reviewed every episode | Four of four episodes accepted across all families; 18 rows; no prompt overlap with synthetic v8 or quality v1; JSONL hash `e01a06a8bdfff984a6ee4d7003dac99e3c6d2c01c39ec362ffe534cbff90831d` |
| 2026-11-24 | Built quality v2 and mixed v9 | 40 reviewed rows across eight episodes; mix has 14,376 rows, 1,032 groups, 13,398 prompts, zero conflicts, and zero split overlap; mix hash `2e4f8bf576311ad5a0d926784fc7177d7995726e64dc36eb006d2930c919f6ae` |
| 2026-11-24 | Completed NCM v2 generator training on the RX 580 | 10,000 steps on mix v8, seed 44; validation loss 0.0180; full task evaluation remains open |
| 2026-11-24 | Moved Qwen inference to the RX 580 host | Copied the 5.78 GB Q4_K_M GGUF from `macbookpro` via SSH; source and destination SHA-256 both `df13d66021cef676f82be74053220fd75af6bf2a6a7fb77f5222ab9e50744a7a`; local llama.cpp runs Vulkan0 at about 21 tokens/second |
| 2026-11-24 | Added the unattended local-teacher/remote-trainer runner | `scripts/keep_distilling.py` syncs code and data via raw SSH, validates traces, resumes NCM on the MacBook CPU, and records held-out smokes; 21 unit tests pass |
| 2026-11-24 | Started persistent systemd service and remote cycle 1 | `ncm-autodistill.service` is active. Seed 51 accepted four raw traces; exact uppercase/is_even duplicates were filtered, leaving nine new add/reverse rows. Mix has 14,385 rows, 1,034 groups, 13,407 unique prompts, zero split overlap, hash `a9e3e83dc660a3d1255881dc7b1c75e6dbbe25ef6b972cd67170db3986d5ed90` |
| 2026-11-24 | Completed remote cycle 1 and started cycle 2 | Cycle 1 trained 1,000 CPU steps; validation loss 0.0006, held-out smoke 0/8, raw-valid action rate 71.43%, 12 invalid actions, two repeated actions, and six parser recoveries. Seed 52 produced 15 accepted rows from add/uppercase/is_even; reverse was skipped for an unsupported action. Cycle 2 is training on 14,400 rows, 1,037 groups, 13,422 prompts, zero split overlap, with remote seed 53 |

## 8. References

- [Stanford NCM publication page](https://scalingintelligence.stanford.edu/pubs/ncm/)
- [NCM paper](https://arxiv.org/html/2610.14162v1)
- [Official NCM implementation](https://github.com/HazyResearch/ncm)
- [Project README](README.md)

| 2026-11-30 | Reviewed autoloop capability and current service state | Seven completed held-out smokes scored 0/8 or 1/8; best 1/8. Cycle 8 evaluation has no valid score. Cycle 9 failed repeatedly with ModuleNotFoundError: No module named ncm_lab; later SSH timed out. The local systemd unit is inactive. |
