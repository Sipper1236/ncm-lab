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
