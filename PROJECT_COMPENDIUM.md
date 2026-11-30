# NCM Lab — Complete Project Compendium

**Snapshot:** 2026-11-30, America/Halifax
**Repository:** ncm-lab, branch work/ncm-prototype
**Purpose:** a large handoff containing the project’s purpose, architecture, source map, datasets, models, hardware, training evidence, operations, known failures, and next steps.

> **Current status:** This is an experimental Python implementation of a small Neural Code Model coding-agent prototype, not a proven coding agent. Qwen3.8 runs locally on this host’s RX 580 and supplies teacher traces. NCM training is intended to run on the MacBook CPU. The local collection service is currently inactive, and the remote training path is blocked: repeated cycle-9 attempts fail with “No module named ncm_lab”, and recent SSH attempts to macbookpro time out. The best completed held-out smoke result is 1/8 tasks.

## Contents

1. Purpose and scope
2. Current state and capability
3. Architecture
4. Repository map
5. Hardware and environments
6. Data and trace quality
7. Training/evaluation history
8. Operating commands
9. Known problems and recovery
10. Next steps
11. Git and artifact notes
12. References
13. Archived project documents

---

## 1. Purpose and scope

This project asks whether a small prompt-conditioned Neural Code Model can perform short coding tasks through repeated tool decisions. The intended loop is: read a task, inspect a bounded workspace, make a focused edit, run prescribed tests, interpret observations, repair a failure if needed, and finish only after checks pass.

“Agentic” means the program chooses follow-up actions based on earlier observations. It does not mean unrestricted shell access, web browsing, package installation, or infinite operation. The available tools are deliberately narrow.

This repository is an independent small implementation. It is not the Stanford NCM model itself, is not a reproduction of the paper’s scale or results, and should not claim those results. Capability is measured by held-out task success and fair baseline comparison, not by the model name or training loss.

## 2. Current state and capability

### Hardware split

| Work | Machine | Runtime | Current state |
|---|---|---|---|
| Qwen teacher generation | This host, RX 580 | Local llama.cpp, Vulkan0 | Service currently inactive; last health check was healthy |
| NCM training | macbookpro | Python 3.12, PyTorch CPU | Not currently confirmed; SSH unavailable and cycle-9 launcher has import errors |
| Held-out evaluation | Previously remote | Workspace evaluator | Cycle 8 has no valid score; cycle 9 has no completed run |

Local Qwen model file:

    $HOME/.cache/ncm-models/Qwen3.8-9B-Q4_K_M.gguf

Recorded SHA-256:

    df13d66021cef676f82be74053220fd75af6bf2a6a7fb77f5222ab9e50744a7a

The local server binds to 127.0.0.1:8080, uses the alias qwen-teacher, context length 4096, Vulkan device Vulkan0, and 99 GPU layers. The local health endpoint previously returned {"status":"ok"}. Earlier observed throughput was about 21 tokens/second. The RX 580 is the intended GPU. An Intel HD 4600 was skipped because its Vulkan support was too old.

The MacBook is reported as an Intel i5-8350U with 8 logical CPUs and 16 GB RAM. NCM training uses the CPU there, not the RX 580.

### Persistent local service

- systemd unit: ncm-autodistill.service
- Runner: scripts/keep_distilling.py
- Latest checked unit state: inactive/dead, zero restarts
- Runner log: artifacts/agentic-ncm-autoloop/runner.log
- State JSON: artifacts/agentic-ncm-autoloop/state.json
- Qwen log: artifacts/agentic-ncm-autoloop/logs/qwen-local.log
- Local raw teacher batches: artifacts/agentic-ncm-autoloop/teacher/
- Local mixed snapshots: artifacts/agentic-ncm-autoloop/mix/
- Remote checkpoints: $HOME/Projects/ncm-teacher-distill/artifacts/agentic-ncm-autoloop/

The unit is transient. When started, it survives the Codex process exiting, but not a host reboot. It is currently inactive. Starting it will restore local collection if the Qwen endpoint is available; data transfer, remote training, and remote evaluation also require SSH.

The persisted state last read on 2026-11-30 recorded cycle 8 as the latest completed generator and seed 172 as the next seed. Earlier log entries show local collection through seed 167. Four raw episodes passed collection, but the mixer skipped their groups for conflicting labels, duplicates, or guard failures. “Accepted” at the collector stage is not the same as “added to the training mix.”

Cycle 9 is blocked. Repeated launch logs show:

    ModuleNotFoundError: No module named 'ncm_lab'

Later attempts also show:

    ssh: connect to host macbookpro port 22: Connection timed out

Tailscale ping and SSH timed out in the last explicit connectivity check. The local side can continue collecting examples, but the next remote cycle is not confirmed.

### Capability evidence

The held-out smoke suite uses two cases in each of four families: add, reverse, uppercase, and is_even.

| Completed cycle | Held-out successes | Raw-valid action rate |
|---:|---:|---:|
| 1 | 0/8 | 71.43% |
| 2 | 0/8 | 85.71% |
| 3 | 1/8 | 82.81% |
| 4 | 1/8 | 87.72% |
| 5 | 0/8 | 73.44% |
| 6 | 0/8 | 84.38% |
| 7 | 0/8 | 90.32% |
| 8 | No valid score recorded | Evaluator failed |
| 9 | No valid score | Import failure, then SSH timeouts |

The best completed result is 1/8 (12.5%). Five of seven completed evaluations scored 0/8. The latest successful evaluation was cycle 7 at 0/8. Cycle 8 has a checkpoint path in local state but its evaluator returned a nonzero exit status. Cycle 9 has no confirmed checkpoint.

Raw-valid action rate means the action string parsed before recovery. A parseable action can still be wrong, repeated, or fail to complete the task. High raw-validity is not task success. Training loss is also not task success. The model is an experimental prototype, not a dependable coding agent.

## 3. Architecture

### Neural Code Model

The package implements a byte-level multiscale residual vector-quantized tokenizer and prompt-conditioned NCM generator. The tokenizer represents outputs across byte-window scales. The generator predicts codes within each scale in parallel and proceeds from coarse to fine. The small generator configuration used for remote increments has width 128, two transformer layers, and four attention heads.

A byte autoregressive model is included as a comparison. The comparison matters because good results must show an NCM-specific benefit under a fair data and compute budget.

An earlier v2 bootstrap generator trained locally for 10,000 steps on synthetic mix v8, seed 44. Validation loss was 0.0180. That is teacher-forced prediction loss, not a task-solving score.

### Workspace interaction

The workspace agent uses a bounded tool set for listing files, reading files, writing the target file, running a prescribed test command, and returning a final answer. The evaluator records each action and observation. The final response is only accepted when task checks pass.

Relevant implementation is in src/ncm_lab/agent.py, agent_tools.py, workspace.py, and scripts/evaluate_workspace_agent.py. Parser recovery and repeated-action detection are runtime safeguards; they do not make an incorrect solution correct.

### Safety boundary

Keep execution inside the temporary workspace and expose only the tools implemented for the agent. Teacher output is untrusted data. Do not add arbitrary shell, network, or package-install tools without a separate threat model and isolated implementation.

## 4. Repository map

### Package modules: src/ncm_lab/

| File | Responsibility |
|---|---|
| __init__.py | Package initialization |
| model.py | NCM tokenizer and generator |
| data.py | Dataset loading and batching |
| train.py | Training entry points and loops |
| sample.py | Sampling and decoding |
| checkpoint.py | Checkpoint load/save |
| agent.py | Iterative model/tool loop |
| agent_tools.py | Tool schemas, parser, and recovery |
| workspace.py | Bounded files and test execution |
| ar_baseline.py | Autoregressive comparison model |

### Scripts

| File | Responsibility |
|---|---|
| scripts/prepare_agent_pairs.py | Build the original short-task corpus |
| scripts/prepare_code_pairs.py | Prepare code training pairs |
| scripts/prepare_hidden_cases.py | Prepare hidden-input checks |
| scripts/augment_repeat_recovery.py | Add repeat-action recovery data |
| scripts/augment_invalid_action_recovery.py | Add invalid-action recovery data |
| scripts/diagnose_tokenizer.py | Diagnose tokenizer behavior |
| scripts/evaluate_agent.py | Evaluate the original single-script agent |
| scripts/prepare_workspace_pairs.py | Build workspace episodes and next-action data |
| scripts/merge_agent_pairs.py | Merge and audit data/splits |
| scripts/distill_workspace_teacher.py | Collect guarded teacher episodes |
| scripts/evaluate_workspace_agent.py | Run workspace-agent evaluation |
| scripts/keep_distilling.py | Persistent local-teacher/remote-trainer loop |

### Docs and tests

- README.md: setup and usage
- NEXT_STEPS.md: concise roadmap and run commands
- AGENTIC_NCM_PLAN.md: evidence, project phases, and execution log
- data/README.md and data/SOURCES.md: data notes and attribution
- tests/test_keep_distilling.py: runner guards and state
- tests/test_lossless_output.py: lossless output tests
- tests/test_teacher_guard.py: teacher trace checks

Previous work recorded 21 runner tests passing, Python compilation, and git diff checks. This document-writing task did not rerun tests.

## 5. Hardware and environments

### Local Qwen runtime

The service uses:

    $HOME/Projects/llama.cpp/build/bin/llama-server
      --model $HOME/.cache/ncm-models/Qwen3.8-9B-Q4_K_M.gguf
      --alias qwen-teacher
      --host 127.0.0.1 --port 8080
      --ctx-size 4096
      --device Vulkan0
      --n-gpu-layers 99

Check health:

    python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2).read().decode())"

A previous attempt used sudo uv run and failed because root could not access the user-owned .venv interpreter. Do not use sudo with the normal project virtual environment.

### Remote NCM training

Remote checkout:

    $HOME/Projects/ncm-teacher-distill

Training configuration per increment:

- Python 3.12 and CPU PyTorch
- Generator stage, CPU device
- 1,000 steps, batch size 4
- 64 evaluation pairs
- Prefix length 512, sequence length 256
- Width 128, two transformer layers, four attention heads
- Corruption 0.3, learning rate 0.0001
- Fixed split seed 42; per-cycle training seed changes

The remote entry point is launched from the remote project directory using uv. The import error must be fixed and verified before another long training run.

## 6. Data and trace quality

### Original corpus

The checked-in corpus contains 14,976 prompt/action rows from 2,304 synthetic episodes across nine short-task families. Tasks include word and line counts, arithmetic, sorting, reversal, means, CSV totals, JSON maximums, and sorted unique integers. Some episodes deliberately begin with faulty scripts and demonstrate execution, observation, repair, and rerun.

Fixed evaluation manifests are separate from training data. Hidden expected outputs are checked by the runtime and are not given to the model as prompts.

### Workspace teacher families

The persistent collector requests examples from:

1. add
2. reverse
3. uppercase
4. is_even

Qwen attempts one example per family for each seed. A trace can pass initial collection but fail the mixer because it duplicates prior data, conflicts with a label, uses an unsupported action, exceeds action limits, skips testing, fails the final gate, or does not match the guard’s expected sequence.

### Dataset snapshots

| Dataset | Rows | Groups | Unique prompts | Note |
|---|---:|---:|---:|---|
| Synthetic workspace v8 | 14,336 | 1,024 | 13,358 | Zero exact prompt overlap across group split |
| Reviewed quality v2 | 40 | 8 episodes | — | Human-reviewed teacher traces |
| Mixed v9 baseline | 14,376 | 1,032 | 13,398 | No conflicts or split overlap |
| Cycle 1 mix | 14,385 | 1,034 | 13,407 | Nine new rows |
| Latest persisted cycle-8 mix | 14,433 | 1,044 | 13,455 | 940 train groups, 104 validation groups, zero exact overlap |

Hashes recorded:

- Mixed v9: 2e4f8bf576311ad5a0d926784fc7177d7995726e64dc36eb006d2930c919f6ae
- Cycle 1 mix: a9e3e83dc660a3d1255881dc7b1c75e6dbbe25ef6b972cd67170db3986d5ed90
- Cycle 8 persisted mix: 237e2600d4b3dc781a947aec234165161c80890f3d773a1a4534c8fef95b9059

Later local mix files may be from attempts that never trained. Do not call an attempted mix a trained model.

### Data standards

- Split by whole group/episode, not individual rows.
- Prevent exact prompt overlap between train and validation.
- Reject conflicting labels.
- Keep only test-passing traces with the required focused action sequence.
- Record data/checkpoint hashes and split audits.
- Do not use training loss as the only promotion gate.

## 7. Training and evaluation history

The original agent wrote one fixed script, ran it against stdin in a sandbox, and accepted a final response only after runtime checks. Early reports included malformed tool JSON, incorrect scripts, repeats, and false final claims.

A small matched AR/NCM comparison found the AR baseline solved 4/8 training-template tasks while NCM solved 0/8; both scored 0/8 on held-out wording. The raw-valid action rate was much higher for AR. These were small diagnostics, not broad benchmarks.

NCM v1 later scored 78/128 on training-template wording and 0/128 on held-out wording. NCM v2 trained 10,000 steps on synthetic mix v8, seed 44; validation loss 0.0180, with full task capability still unproven.

Autoloop timeline:

1. Qwen Q4_K_M was copied to the RX 580 host and verified with SHA-256.
2. The persistent local-teacher/remote-trainer runner was added.
3. Seed 51 collected four raw traces. Exact uppercase/is_even duplicates were filtered; nine new add/reverse rows entered cycle 1.
4. Cycle 1 trained 1,000 remote CPU steps; held-out score was 0/8.
5. Cycles 2 through 7 trained further increments; success remained 0/8 or 1/8.
6. Cycle 8 checkpoint path was saved, but its evaluator exited unsuccessfully.
7. Cycle 9 repeatedly failed with missing ncm_lab import and then remote SSH timeouts.
8. Local Qwen continued collection through seed 167. The latest shown groups were filtered for conflict, duplication, or guard failure.

For every evaluation, record checkpoint/tokenizer hashes, prompt set, case count, successes, raw invalid actions, parser recoveries, repeats, tests passed, final acceptance, elapsed time, and compute.

## 8. Operating commands

Run these from $HOME/Projects/ncm-lab.

Monitor service/log:

    systemctl status ncm-autodistill.service
    journalctl -u ncm-autodistill.service -f
    tail -f artifacts/agentic-ncm-autoloop/runner.log

Stop:

    systemctl stop ncm-autodistill.service

Start after stopping or reboot (check first to avoid duplicate collectors):

    systemd-run --unit=ncm-autodistill \
      --description='Qwen-local NCM distillation loop' \
      --property=Restart=on-failure --property=RestartSec=30s \
      --working-directory=$HOME/Projects/ncm-lab \
      /usr/bin/uv run python scripts/keep_distilling.py

Transient service does not survive reboot.

Check MacBook:

    tailscale ping macbookpro
    ssh -o BatchMode=yes -o ConnectTimeout=5 macbookpro 'hostname; date'

Once a CPU training process has started on an awake MacBook, losing Wi-Fi alone does not stop its local computation. This workflow still needs SSH for data transfer and launching the next cycle. Sleep or shutdown stops remote computation.

Check Qwen:

    python -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:8080/health', timeout=2).read().decode())"

Example local CLI smoke:

    TORCHVULKAN_STRICT=1 uv run --extra vulkan ncm-agent \
      --device vulkan \
      --task "Write a Python script that counts words in stdin." \
      --stdin "red blue green"

Expected word count: three. This is close to known training wording and is not evidence of held-out generalization. Do not prefix uv run with sudo.

## 9. Known problems and recovery

### MacBook unreachable

Tailscale ping and SSH have timed out. Wake the laptop, ensure Tailscale is connected on both machines, then verify hostname/date over SSH. Local Qwen may still collect, but upload and remote launch will fail.

### Remote ncm_lab import error

Observed:

    ModuleNotFoundError: No module named 'ncm_lab'

When SSH returns:

    ssh macbookpro
    cd $HOME/Projects/ncm-teacher-distill
    uv sync --python 3.12
    uv run --python 3.12 python -c 'import ncm_lab; print(ncm_lab.__file__)'

If import still fails, inspect pyproject package settings and verify src/ncm_lab exists in the remote checkout. Ensure uv installs the project package; editable installation or explicit PYTHONPATH=src may be needed. Verify import before starting a long run. Do not launch overlapping jobs into one cycle directory.

### Cycle 8 evaluation failure

The local state contains a cycle-8 checkpoint path, but the evaluator returned a nonzero status. When the MacBook is reachable, inspect that stderr and retry evaluation on the existing checkpoint before training again.

### Teacher duplicates/conflicts

The raw teacher can produce syntactically valid episodes that are rejected by the mixer. Review reasons before spending more collection time. Vary wording and inputs without leaking held-out cases into training.

### GPU selection and permissions

Use explicit Vulkan selection for the RX 580 and inspect llama.cpp logs. An older Intel HD 4600 warning is expected. Do not use sudo with the user-owned uv environment.

## 10. Next work, in order

1. Restore MacBook reachability; verify Tailscale and SSH.
2. Fix remote packaging and confirm import ncm_lab in the exact uv environment.
3. Recover cycle-8 evaluator stderr and score its checkpoint.
4. Complete a full cycle 9: transfer, verify hash, train, checkpoint, evaluate, log, advance state.
5. Review trace rejection rates and collect more distinct, valid tasks.
6. Build at least 20 unique reviewed episodes.
7. Add test-failure repair episodes and study action-level failure traces.
8. Run larger fixed held-out suites and a matched AR baseline.
9. Keep the existing CLI checkpoint unchanged until all task, repair, validity, and workspace-safety gates pass.

## 11. Git and artifacts

At compendium creation, branch work/ncm-prototype had uncommitted source, script, data-metadata, test, and documentation changes. The configured origin is the GitHub repo for this checkout. This request creates a local documentation file only; it does not commit or push.

Large checkpoints, model weights, logs, raw teacher batches, and mixes are local/generated artifacts. Review size and privacy before including them in a public repository.

Important paths:

| Artifact | Path |
|---|---|
| Runner state, logs, mixes | artifacts/agentic-ncm-autoloop/ |
| Local Qwen weights | $HOME/.cache/ncm-models/ |
| llama.cpp server | $HOME/Projects/llama.cpp/build/bin/llama-server |
| Local bootstrap artifacts | artifacts/agentic-ncm-v2/ |
| Remote NCM artifacts | $HOME/Projects/ncm-teacher-distill/artifacts/agentic-ncm-autoloop/ |

## 12. References

- Stanford NCM publication page: https://scalingintelligence.stanford.edu/pubs/ncm/
- NCM paper: https://arxiv.org/html/2610.14162v1
- Official implementation: https://github.com/HazyResearch/ncm
- Qwen GGUF: https://huggingface.co/empero-ai/Qwen3.8-9B-Distill-GGUF

---

## 13. Archived project documents

The appendices preserve the repository documentation at the time of this upload.
The operational status in Sections 1–12 is the current snapshot; older execution
log entries are historical.


### Appendix: Repository README — README.md

# NCM Lab

A small, independent PyTorch implementation of Next-Concept Modeling (NCM),
trained here as a tool-using Python coding agent. The model chooses one action
at a time: write `main.py`, run it on supplied stdin, inspect the result, then
finish or revise the script. NCM itself generates each action coarse to fine;
the surrounding loop runs the tools and returns observations to the next step.

This is a small research prototype, not a reproduction of Stanford's reported
model sizes, data, or results. The current byte-level model has a short context
and output window, so it is intended for compact scripts and tasks.

For an evidence-based plan to improve this prototype, see
[NEXT_STEPS.md](NEXT_STEPS.md). It separates demonstrated behavior from the
current gaps and lists the next evaluation and training milestones.

## Setup

Python 3.12 and `uv` are used here. The AMD RX 580 uses RADV Vulkan; the
experimental [torchvulkan backend](https://pypi.org/project/torchvulkan/0.2.2/)
is an optional dependency. Its source and operator/fallback notes are in the
[project repository](https://github.com/zainsharief/torchvulkan).

```sh
cd ~/Projects/ncm-lab
uv sync --python 3.12 --extra vulkan
```

Run `uv` and `ncm-agent` as your normal user; do not use `sudo`. The agent
prints the selected Vulkan device at startup when `--device vulkan` is used.
On the RX 580 setup here, Intel HD Graphics 4600 is skipped and Vulkan device
0 is the AMD Radeon RX 580 2048SP.

`--device auto` tries CUDA, MPS, Vulkan, then CPU. To require the RX 580 and
fail on unsupported Vulkan operations instead of silently falling back, set
`TORCHVULKAN_STRICT=1` and pass `--device vulkan`.

## Agent training data

Create synthetic, multi-step Python coding traces:

```sh
uv run python scripts/prepare_agent_pairs.py \
  --output data/agent_pairs_varied_lines_v2.jsonl \
  --episodes-per-task 256 \
  --cases-per-task 64 \
  --prefix-bytes 510 \
  --seq-len 256 \
  --exclude-manifest data/agent_eval_manifest.jsonl
```

The corpus covers nine short script tasks: count non-empty lines, sum or sort
numbers, count words, reverse lines, compute a mean, sum a CSV column, find a
maximum in JSON, and deduplicate numbers. Each family has multiple prompt
templates and 64 sample inputs by default. Three quarters of the 2,304 episodes
ask for a new script. The rest provide a faulty existing script; the agent runs
it, uses its error or wrong output to choose a fix, and runs the corrected
script. Faults include runtime errors, syntax errors, and wrong-but-running
output. Wrong-output traces include a pass/fail observation like the optional
output checker. Count-lines inputs vary from zero to seven nonblank lines and
include spaces and tabs. CSV inputs vary headers, quoted labels, and positive
or negative values. Each input group gets a repair example. The corpus builder
also creates a compact invalid-action recovery example for each next-action
target, giving 14,976 prompt/action rows. `--focus-families`,
`--focus-episodes-per-task`, and `--focus-cases-per-task` support separate
coverage experiments. All episodes are synthetic and generated locally; no
downloaded agent-trace dataset is used.

`data/agent_pairs.jsonl` is the original corpus used to train the checked-in
seed-43 generator. The generator now writes the varied-line corpus to
`data/agent_pairs_varied_lines_v2.jsonl`; later coverage candidates remain
experiments. The checkpoint is independent of Stanford's checkpoints.

To make a separate corpus with recovery examples for duplicate actions, run:

```sh
uv run python scripts/augment_repeat_recovery.py \
  --input data/agent_pairs.jsonl \
  --output data/agent_pairs_repeat_recovery_v1.jsonl \
  --max-bytes 510
```

This preserves the source rows and adds examples where the previous action is
repeated and the runtime returns `repeated_action`. The resulting candidate is
an experiment; it does not replace the selected checkpoint.

To create retry examples for malformed `write_script` JSON, run:

```sh
uv run python scripts/augment_invalid_action_recovery.py \
  --input data/agent_pairs.jsonl \
  --output data/agent_pairs_malformed_code_recovery_v1.jsonl \
  --max-bytes 510
```

This adds examples where the `code` key has a malformed separator and the
runtime returns `invalid_action`.

Each JSONL record trains one next action. The trainer keeps all episodes using
the same sample stdin in one split, so validation examples use inputs absent
from training. The selected checkpoint uses a small JSON action protocol. The
CLI also has an experimental `--action-format lines_v1` option; its matched
candidate produced no valid actions on the fixed evaluations, so JSON remains
the default. See [NEXT_STEPS.md](NEXT_STEPS.md) for results. The selected
checkpoint's default mode has only these tools:

- `write_script(code)` writes one fixed file, `main.py`.
- `run_script()` runs it on the task's `SAMPLE_STDIN` and returns exit status,
  stdout, and stderr.
- A final action ends the loop after the current script has passed available
  checks.

The default runner needs Bubblewrap (`bwrap`) and Linux user namespaces. It runs
Python with network disabled, system files read-only, only a temporary script
directory writable, a short timeout, and memory/file limits. The script
interface has no shell, arbitrary path, or package installation tool.

An opt-in `--workspace-tools` mode adds `list_files`, `read_file`, `write_file`,
`inspect_diff`, and `run_tests`. File operations stay under `--workspace`, use
an extension allowlist, reject traversal and symlinks, and cap content and
output sizes. `run_tests()` takes no model-supplied command; it runs the argv
provided as a JSON array through `--test-command` inside Bubblewrap with
networking disabled.
In this mode, the agent can finish only after the configured tests pass. This
mode is experimental and has not been trained into the selected checkpoint;
the two matched seeds scored 0/16 held-out projects, with 20.7% aggregate
raw-valid actions. They ran no tests and failed the word-count CLI regression,
so this mode remains opt-in. See the [workspace-v4 report](artifacts/eval/workspace-v4-mixed256-training.json)
and [held-out traces](artifacts/eval/workspace-v4-mixed256-rollouts.jsonl).

`ncm-agent --backend ar --generator CHECKPOINT` selects an experimental
byte-autoregressive checkpoint. Two matched seeds scored 4/56 on the fixed
suite with 99.6% raw-valid actions, compared with 10/28 for the selected NCM
model; it is not the default. See the [baseline report](artifacts/eval/ar-byte-v1-mixed-training.json)
and [NEXT_STEPS.md](NEXT_STEPS.md).

## Evaluate end-to-end behavior

Run the fixed rollout evaluator, including in-training prompts, paraphrases,
the count-words regression, and one repair episode per task family:

```sh
TORCHVULKAN_STRICT=1 uv run --extra vulkan python scripts/evaluate_agent.py \
  --device vulkan \
  --manifest data/agent_eval_manifest.jsonl \
  --output artifacts/eval/rollouts.jsonl
```

It generates test inputs absent from the training corpus, checks stdout against
independent task oracles, and records action validity, parser recoveries,
repairs, checkpoint hashes, and full traces. It keeps the oracle output out of
the prompt but gives the agent a pass/fail observation when a script exits
successfully with the wrong output. The repair suite at
`data/agent_eval_repairs_v2.jsonl` has 184 episodes and tests runtime, syntax,
and wrong-output faults. Its 203-episode extension at
`data/agent_eval_repairs_203.jsonl` adds new held-out input values and prompt
variants. The 84-episode manifest at
`data/agent_eval_manifest_extended.jsonl` remains a fixed checkpoint
comparison. Increase `--cases-per-family` for more coverage by choosing a new
`--manifest` path. The rollout score, not teacher-forced loss by itself, is the
main quality signal. The current checkpoint scores 72/203 on the original
larger extension; its full traces are in
`artifacts/eval/repair-v3-203-rollouts.jsonl`.

The multi-input suite adds two fixed verification inputs to each of the 203
episodes. Generate or refresh it with:

```sh
uv run python scripts/prepare_hidden_cases.py \
  --manifest data/agent_eval_repairs_203.jsonl \
  --data data/agent_pairs_varied_lines_v2.jsonl \
  --output data/agent_eval_repairs_203_multitest.jsonl \
  --hidden-cases 2 \
  --seed 20261126
```

Evaluate the checked-in seed-43 checkpoint on that suite with:

```sh
TORCHVULKAN_STRICT=1 uv run --extra vulkan python scripts/evaluate_agent.py \
  --device vulkan \
  --data data/agent_pairs_varied_lines_v2.jsonl \
  --manifest data/agent_eval_repairs_203_multitest.jsonl \
  --output artifacts/eval/repair-v3-multitest-seed43-rollouts.jsonl
```

The visible sample stays in the prompt. Hidden inputs and expected outputs do
not; after the visible sample passes, the runner checks immutable copies of the
same script on each hidden input and returns only an aggregate pass/fail result.
Episodes without a successful visible run are reported as unchecked.

Measure the tokenizer separately before spending more generator training:

```sh
TORCHVULKAN_STRICT=1 uv run --extra vulkan python scripts/diagnose_tokenizer.py \
  --device vulkan \
  --max-pairs 1520 \
  --output artifacts/eval/tokenizer-diagnostics.json
```

This reports exact byte reconstruction after every residual level, codebook
usage and entropy, and full-depth mismatch examples across the full held-out
split. A smaller `--max-pairs` value gives a faster diagnostic sample.

## Train both NCM stages

Train the multiscale residual VQ tokenizer:

```sh
TORCHVULKAN_STRICT=1 uv run --extra vulkan python -m ncm_lab.train \
  --stage tokenizer \
  --data data/agent_pairs_varied_lines_v2.jsonl \
  --output artifacts/agent \
  --device vulkan \
  --steps 3000 \
  --batch-size 4 \
  --eval-pairs 64 \
  --prefix-len 512 \
  --seq-len 256 \
  --latent-dim 64 \
  --tokenizer-layers 2
```

Freeze that tokenizer and train the prompt-conditioned generator:

```sh
TORCHVULKAN_STRICT=1 uv run --extra vulkan python -m ncm_lab.train \
  --stage generator \
  --data data/agent_pairs_varied_lines_v2.jsonl \
  --output artifacts/agent \
  --tokenizer artifacts/agent/tokenizer.pt \
  --device vulkan \
  --steps 1500 \
  --batch-size 4 \
  --eval-pairs 64 \
  --prefix-len 512 \
  --seq-len 256 \
  --generator-width 128 \
  --generator-layers 2 \
  --corruption 0.3 \
  --seed 43 \
  --split-seed 42
```

To continue training an existing generator with the same configuration, add
`--resume-generator artifacts/agent/generator.pt`.
The corruption value applies a linearly decreasing replacement rate across
levels, helping generation tolerate mistakes in earlier codes.
The checked-in generator received a 1,500-step repair-aware continuation with
seed 43 and split seed 42. On the original single-input 203-case suite it
scores 72/203, compared with 64/203 for seed 42; on the shared 184 repair
episodes it scores 64/184 vs 59/184. Seed 43 is one task behind on the fixed
84-case set (34/84 vs 35/84), but has higher raw validity and fewer rejected
false-final attempts. Both have zero accepted false finals because the
checker blocks them.

On the new multi-input 203-case suite, seed 43 scores 73/203, with 77 exact
visible outputs and 58.6% raw valid actions. Each of those 77 visible successes
also passed both hidden inputs; 126 episodes were unchecked. A matched seed-44
run scored 83/203, 36/84, and 11/28, versus seed 43's 73/203, 34/84, and
10/28. Seed 44's raw action validity was much lower (48.0% vs 58.6% on the
multi-input suite), with 74 vs 26 rejected false-final attempts. Seed 43 stays
the default for cleaner action generation and fewer false-final attempts.

A seed-43 candidate trained on varied line-count targets and a shorter
canonical script scored 76/203 on the multi-input suite, but fell to 28/84 on
the fixed comparison versus 34/84 for the default. It was not promoted. Keep
`--split-seed` fixed when comparing model seeds; it controls the train/validation
group split independently of `--seed`.

The repeated-action recovery corpus adds 4,237 examples to the original 14,976.
Its matched seed-43 candidate reduced repeat-triggered stops from 81 to 35 and
raised episodes with a different valid action after repeat feedback from 12 to
32. Exact visible outputs rose from 77 to 80, but task success stayed at 73/203.
Raw valid-action rate was 54.75%, slightly below the guarded default's 54.88%,
and rejected false-final attempts rose from 10 to 21, so it was not promoted.
The candidate training and rollout details are in
[`repeat-recovery-v1-training.json`](artifacts/eval/repeat-recovery-v1-training.json)
and
[`repeat-recovery-v1-multitest203.jsonl`](artifacts/eval/repeat-recovery-v1-multitest203.jsonl).

A second candidate trained with 1,981 malformed-code retry examples scored
84/203 on the multi-input suite and passed all 88 hidden-check runs. It scored
32/84 on the fixed comparison versus 33/84 for the guarded default, with lower
raw validity on both suites; count-words fell from 18/27 to 14/27. It was not
promoted, though it passed the exact `red blue green` word-count regression.
The details are in
[`malformed-code-recovery-v1-training.json`](artifacts/eval/malformed-code-recovery-v1-training.json),
[`malformed-code-recovery-v1-multitest203.jsonl`](artifacts/eval/malformed-code-recovery-v1-multitest203.jsonl),
and [`malformed-code-recovery-v1-fixed84.jsonl`](artifacts/eval/malformed-code-recovery-v1-fixed84.jsonl).

## Run the coding agent

```sh
TORCHVULKAN_STRICT=1 uv run --extra vulkan ncm-agent \
  --device vulkan \
  --task "Write a Python script that prints the sum of integers from stdin." \
  --stdin "3 5 7"
```

The default checkpoints are `artifacts/agent/tokenizer.pt` and
`artifacts/agent/generator.pt`. Use `--max-steps` to change the number of
write/run/revise decisions allowed for one task.
The optional `--stdin` value is shown to the model as `SAMPLE_STDIN` and is
limited to 100 UTF-8 bytes. Pass `--initial-script` to give it an existing
script to run and debug; the source is limited to 160 UTF-8 bytes.
If you know the expected stdout for the sample input, pass
`--expected-stdout $'15\n'`. The runtime checks it without showing the value to
the model and will not accept a final response until the current script passes.
Without that option, the runtime can only check that the script exits
successfully.

## Model overview

- Text is encoded as UTF-8 bytes with BOS, EOS, and padding IDs.
- The tokenizer quantizes a sequence into residual code levels from coarse to
  fine, then reconstructs text from the cumulative latent representation.
- The generator predicts all codes within one level in parallel and moves
  through levels sequentially.
- Workspace candidates can be trained with `--lossless-final-level`. In that
  mode, the final full-resolution codes are byte token IDs and inference
  decodes those IDs directly, avoiding edits by the learned latent decoder.
  This guarantees lossless decoding of predicted IDs; it does not guarantee
  that the model predicts the correct action. Existing checkpoints keep their
  original decoder behavior unless the tokenizer config enables this mode.
- Each agent turn generates one JSON action. The runtime executes only the
  named local tool, appends its observation, and asks the model for its next
  action. It retries invalid actions with runtime feedback, accepts obvious
  near-miss `run_script` and `final` actions, and requires a successful script
  run before accepting a final response. When an expected output is supplied,
  it also requires an exact output match and returns only a pass/fail mismatch
  signal to the model. Repeated identical actions are blocked after the first
  retry; a third consecutive identical output stops the turn. The evaluator
  reports repeated outputs separately from invalid actions and parser recovery.

## Focused regression tests

Run the lossless-output and teacher-collection guard tests with:

```sh
uv run python -m unittest discover -s tests -p 'test_*.py'
```

The earlier instruction-to-code experiment used
[`flytech/python-codes-25k`](https://huggingface.co/datasets/flytech/python-codes-25k),
whose dataset card lists an MIT license. That corpus remains available through
`scripts/prepare_code_pairs.py`, but it is separate from the synthetic agent
traces used above. Its attribution is recorded in `data/SOURCES.md`.

## References

- [Stanford NCM page](https://scalingintelligence.stanford.edu/pubs/ncm/)
- [NCM paper](https://arxiv.org/html/2610.14162v1)
- [Official reference implementation](https://github.com/HazyResearch/ncm)

## Optional phone-teacher experiments

The phone-teacher scripts use environment variables instead of embedding a
private Tailscale address or local SSH-key path. Set NCM_PHONE_TEACHER_URL
to the teacher's reachable HTTP endpoint. The multi-stage model switch also
uses NCM_PHONE_HOST, NCM_PHONE_BIND_HOST, NCM_PHONE_SSH_USER,
NCM_PHONE_SSH_PORT, and NCM_PHONE_SSH_KEY. SSH uses normal host-key
verification; add the phone host key to your known-hosts file before running
model-switch commands. The defaults use localhost and the standard
~/.ssh/id_ed25519 key.

The unattended MacBook trainer accepts NCM_REMOTE_PROJECT to override its
remote project directory. Do not commit local endpoint addresses or private
keys.


### Appendix: Roadmap and next steps — NEXT_STEPS.md

# NCM: What to do next

The full evidence, ordered implementation plan, commands, acceptance gates, and
execution log are in [AGENTIC_NCM_PLAN.md](AGENTIC_NCM_PLAN.md).

## Goal

Build a compact coding agent that uses bounded workspace tools, repairs its
changes from test results, and reports success only after independent checks.
The selected command-line agent remains separate while workspace mode is
experimental.

## What the experiments say

- The selected CLI checkpoint succeeds on **73/203** cases, with **54.88%**
  raw-valid actions. JSON remains the working action format.
- The earlier workspace NCM did not solve the task loop: its two-seed result
  was **0/16** successes and **20.72%** aggregate raw-valid actions. The
  matched byte-AR control was also **0/16**, though it produced more valid
  actions. Neither ran tests or changed a project successfully.
- The legacy learned tokenizer reconstructs code imperfectly: its diagnostics
  found **24/64** exact actions at **97.54%** aligned byte accuracy. A new
  opt-in lossless final-byte level now bypasses that decoder. In a four-sample
  diagnostic, the direct final IDs round-tripped **4/4** targets exactly.
- Exact decoding is only a representation guarantee. The eight-step CPU
  smoke model still produced **0/8** successful workspace tasks and no valid
  tool actions; it is not a usable candidate.
- A 5,000-step tokenizer plus 1,500-step NCM generator trained on the RX 580.
  Its first 8-case held-out Vulkan smoke scored **0/8** with **15.6%**
  raw-valid actions; the matched AR control scored **0/8** on held-out wording
  with **96.4%** raw-valid actions. On training templates, NCM scored **0/8**
  while AR scored **4/8** (addition and uppercase only). These are small
  diagnostics; neither model passed the project loop.
- The failures differ: NCM corrupts tool JSON (`path` became `ppth`); AR emits
  valid actions but repeats reads/tests and can claim success after failed
  tests. A further 5,000-step NCM continuation lowered validation loss to
  **0.0270**, but its full suite scored **78/128** on training-template wording
  and **0/128** on held-out wording. Raw-valid rates were **80.4%** and
  **45.5%**, respectively; more optimization alone did not generalize.
- The refreshed synthetic corpus has **3,584** rows, **256** groups, **990**
  unique prompts, and four task families. The current mixed training file adds
  22 previously accepted teacher rows for **3,606** rows across **260** groups.
  The v6 mix adds six more accepted teacher rows for **3,612** rows across
  **261** groups, with 1,018 unique prompts and no prompt conflicts.
- Synthetic candidate v8 has **14,336 rows, 1,024 groups, and 13,358 unique
  prompts**. Its group split has no exact train/validation prompt overlap.
- The reviewed Qwen set now has **40 rows across eight accepted episodes**.
  New v9 traces cover all four families; blocked premature actions appear only
  as guard context before the model recovers and runs passing tests. Two earlier
  traces remain excluded for a repeated write and a sample-specific branch.
- Mix v9 has **14,376 rows, 1,032 groups, and 13,398 unique prompts**, with no
  conflicting labels or exact prompt overlap across its group split.
- NCM v2 finished **10,000 generator steps** on the RX 580 using mix v8. Its
  validation loss was **0.0180**. This is teacher-forced loss, not a task
  success result; the full v2 episode suite has not run.
- Qwen3.8 Q4_K_M was moved to the RX 580 host; NCM training uses the
  MacBook CPU over raw SSH. The local systemd runner is currently inactive.
  Its last persisted state recorded cycle 8 as the latest generator checkpoint;
  held-out results through cycle 7 were 0/8 or 1/8, with a best score of 1/8.
  Cycle 8 evaluation failed. Cycle 9 repeatedly failed with
  ModuleNotFoundError: No module named ncm_lab; later SSH attempts timed out.
  The runner log and state file are under artifacts/agentic-ncm-autoloop/.


Reports and evaluation artifacts are under `artifacts/eval/`. No NCM candidate
has yet passed the full end-to-end held-out evaluation.

## Next sequence

1. Leave `ncm-autodistill.service` running while the host is available. It
   collects Qwen traces locally, filters them, sends each mixed data snapshot
   to `macbookpro`, resumes remote NCM training, and saves a small held-out
   smoke evaluation per cycle.
2. Review the cycle logs and keep collecting until at least **20 unique
   episodes** pass tests and the trace-quality filters. The reviewed set
   currently has ten episodes; duplicate prompts are discarded automatically.
3. Run the fixed 32-case-per-family train and held-out suites against the best
   remote checkpoint. Teacher-forced loss alone is not an acceptance result.
4. Add repair-after-failure and workspace-boundary cases, then rerun the
   selected CLI checkpoint's existing regression manifest.

## Unattended runner

The runner is currently inactive. After fixing remote access, start it and monitor it with:

```sh
systemctl status ncm-autodistill.service
tail -f artifacts/agentic-ncm-autoloop/runner.log
```

Stop it with `systemctl stop ncm-autodistill.service`. To start it again after
the service is stopped or the host reboots:

```sh
systemd-run --unit=ncm-autodistill \\
  --description='Qwen-local NCM distillation loop' \\
  --property=Restart=on-failure --property=RestartSec=30s \\
  --working-directory=$HOME/Projects/ncm-lab \\
  /usr/bin/uv run python scripts/keep_distilling.py
```

The runner state and local teacher batches are under
`artifacts/agentic-ncm-autoloop/`; remote cycle checkpoints are under
`$HOME/Projects/ncm-teacher-distill/artifacts/agentic-ncm-autoloop/`.

## Focused verification

Run the regression tests, including the unattended runner's trace filters, with:

```sh
uv run python -m unittest discover -s tests -p 'test_*.py'
```

The unattended setup uses the RX 580 for local llama.cpp inference and CPU
training on `macbookpro`; it does not run NCM training on the RX 580. Manual
local Vulkan training should still use `TORCHVULKAN_STRICT=1`.

## Promotion gates

| Measure | Target |
|---|---:|
| Held-out task success | 90% |
| Held-out prompt paraphrases | 80% |
| Repair after one injected failure | 80% |
| Raw-valid actions before parser recovery | 98% |
| False finals accepted despite failed checks | 0 / 200 episodes |
| Hidden verification failures | 0 |
| Workspace boundary violations | 0 in reviewed adversarial cases |

These are targets, not current results. Keep evaluation splits fixed when
comparing candidates. Workspace mode remains opt-in until the gates are met.


### Appendix: Agentic NCM plan and execution log — AGENTIC_NCM_PLAN.md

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


### Appendix: Data directory README — data/README.md

# Training data

The NCM coding agent uses synthetic, grouped action traces generated by
`python scripts/prepare_agent_pairs.py`. Each episode covers a short Python
stdin-to-stdout task and includes calls to write, run, and sometimes repair one
script. Repair traces include runtime errors, syntax errors, and wrong-but-
running output; expected values stay out of training prompts. Example runs use
Bubblewrap, with network disabled and a temporary workspace. No external agent
traces are downloaded.

The older instruction-to-code experiment uses `python
scripts/prepare_code_pairs.py` to download the corpus listed in
[`SOURCES.md`](SOURCES.md) and create `pairs.jsonl`. That file contains
natural-language prompts paired with Python source, not agent actions.

Generated corpora, downloaded sources, and local files are ignored by Git.
Keep only data you are allowed to use, and do not add private files or secrets
to a corpus.


### Appendix: Data sources and attribution — data/SOURCES.md

# Dataset sources

## Synthetic coding-agent traces

`scripts/prepare_agent_pairs.py` creates local synthetic episodes for nine
short Python script tasks. It varies prompt wording and input cases, includes
faulty-script repair trajectories with runtime, syntax, and wrong-output faults,
and adds compact invalid-action recovery examples. Wrong-output traces include
a pass/fail mismatch observation without the expected value. The expected
actions and observations are derived by running the scripts through the
project's isolated Python tool. No external agent-trace corpus or
model-generated teacher outputs are used.

`agent_eval_*.jsonl` files are separate fixed sets of prompt/input
cases with expected stdout for end-to-end evaluation. Corpus generation
reserves the small baseline manifest; larger manifests are created from input
cases verified absent from the corpus so the evaluator can compare checkpoints
without leaking test inputs into training. Expected outputs are held by the
evaluator and runtime checker, not placed in model prompts.

## Earlier instruction-to-code corpus

The starter prompt/code corpus is derived from
[flytech/python-codes-25k](https://huggingface.co/datasets/flytech/python-codes-25k).

- The Hugging Face dataset card lists the MIT license and fields for
  instruction, optional input, and Python output.
- `scripts/prepare_code_pairs.py` extracts fenced Python or plain code, keeps
  unique syntax-valid examples within the selected byte length, and adds a
  “Return Python code only” suffix.
- Preserve upstream attribution and license terms if distributing derived
  data or model artifacts.


### Appendix: Synthetic dictation data quick guide — NCM_Training_Data_Quick_Guide.md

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


### Appendix: RX 580 dictation plan — Practical_NCM_RX580_Master_Plan.md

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


### Appendix: NCM speech research blueprint — Stanford_NCM_Speech_Model_Blueprint.md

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


### Appendix: Python project configuration — pyproject.toml

<pre>
[project]
name = "ncm-lab"
version = "0.1.0"
description = "A small Vulkan- and CPU-capable NCM agent with multi-step tool use."
requires-python = ">=3.12,<3.13"
dependencies = ["numpy>=1.26", "torch>=2.5"]

[project.scripts]
ncm-train = "ncm_lab.train:main"
ncm-sample = "ncm_lab.sample:main"
ncm-agent = "ncm_lab.agent:main"

[project.optional-dependencies]
vulkan = [
    "torchvulkan>=0.2.2,<0.3",
]

[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[tool.setuptools]
package-dir = {"" = "src"}

[tool.setuptools.packages.find]
where = ["src"]

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cpu" }
</pre>
