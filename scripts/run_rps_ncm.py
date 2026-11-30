#!/usr/bin/env python3
"""RPS-NCM Autonomous Distillation & Training Orchestrator.

Teacher: Qwen3.8-9B-abliterated on Samsung Galaxy S25 Ultra (via Tailscale HTTP API).
Student: RPS-NCM Model trained locally on Host PC.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import subprocess
import sys
import time
import urllib.request
import urllib.error
from collections import defaultdict
from pathlib import Path
from typing import Any

from prepare_workspace_pairs import TASKS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "artifacts/rps-ncm"
DEFAULT_MIX = ROOT / "data/agent_workspace_teacher_mix_v9.jsonl"
DEFAULT_TOKENIZER = ROOT / "artifacts/agentic-ncm-v2/tokenizer.pt"
DEFAULT_GENERATOR = ROOT / "artifacts/agentic-ncm-v2/generator.pt"
PHONE_TEACHER_URL = os.environ.get("NCM_PHONE_TEACHER_URL", "http://127.0.0.1:8080")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


def atomic_json(path: Path, val: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(val, indent=2) + "\n", encoding="utf-8")


def check_phone_teacher(url: str) -> bool:
    try:
        req = urllib.request.Request(f"{url.rstrip('/')}/v1/models", headers={"User-Agent": "RPS-NCM-Client"})
        with urllib.request.urlopen(req, timeout=5) as res:
            return res.status == 200
    except Exception:
        return False


def test_passed_in_prompt(prompt: str) -> bool:
    return "tests: passed" in prompt or "exit: 0" in prompt


def evaluate_teacher_episode(family: str, rows: list[dict[str, Any]]) -> tuple[bool, str]:
    if family not in TASKS or not rows:
        return False, "unknown family or empty episode"
    actions = []
    for row in rows:
        try:
            action = json.loads(row["completion"])
            actions.append(action)
        except Exception:
            return False, "invalid completion JSON"
    tool_names = [a.get("tool", "final" if "final" in a else "") for a in actions]
    writes = [i for i, n in enumerate(tool_names) if n == "write_file"]
    tests = [i for i, n in enumerate(tool_names) if n == "run_tests"]
    finals = [i for i, n in enumerate(tool_names) if n == "final"]
    if len(writes) != 1 or not tests or len(finals) != 1:
        return False, "expected one focused write, tests, and one final"
    if not (writes[0] < tests[-1] < finals[0] == len(rows) - 1):
        return False, "tests and final out of order"
    write = actions[writes[0]]
    if write.get("args", {}).get("path") != "app.py":
        return False, "write escaped app.py"
    if write.get("args", {}).get("content") != TASKS[family]["correct"]:
        return False, "solution differs from expected general implementation"
    return True, "accepted"


def filter_teacher_rows(
    rows: list[dict[str, Any]],
    existing_rows: list[dict[str, Any]],
    logger: logging.Logger,
) -> list[dict[str, Any]]:
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["task_group"]].append(row)
    existing_groups = {r["task_group"] for r in existing_rows}
    accepted: list[dict[str, Any]] = []
    for group, group_rows in by_group.items():
        if group in existing_groups:
            logger.info("Skip already existing group: %s", group)
            continue
        family = group_rows[0].get("task_family", "")
        ok, reason = evaluate_teacher_episode(family, group_rows)
        if ok:
            accepted.extend(group_rows)
            logger.info("Accepted verified trace: %s (%d rows)", group, len(group_rows))
        else:
            logger.warning("Rejected trace: %s reason: %s", group, reason)
    return accepted


def run_training_cycle(
    mix_file: Path,
    output_dir: Path,
    tokenizer_file: Path,
    resume_checkpoint: Path,
    steps: int,
    batch_size: int,
    seed: int,
    logger: logging.Logger,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "uv", "run", "--python", "3.12", "ncm-train",
        "--stage", "generator",
        "--data", str(mix_file),
        "--output", str(output_dir),
        "--tokenizer", str(tokenizer_file),
        "--resume-generator", str(resume_checkpoint),
        "--device", "auto",
        "--steps", str(steps),
        "--batch-size", str(batch_size),
        "--eval-pairs", "64",
        "--prefix-len", "512",
        "--seq-len", "256",
        "--generator-width", "128",
        "--generator-layers", "2",
        "--heads", "4",
        "--corruption", "0.3",
        "--learning-rate", "0.0001",
        "--seed", str(seed),
        "--split-seed", "42",
    ]
    logger.info("Initiating local NCM training (%d steps)...", steps)
    start_time = time.time()
    subprocess.run(cmd, check=True)
    logger.info("Training cycle finished in %.1f seconds", time.time() - start_time)
    return output_dir / "generator.pt"


def run_heldout_evaluation(
    generator_file: Path,
    tokenizer_file: Path,
    eval_output_file: Path,
    seed: int,
    logger: logging.Logger,
) -> None:
    cmd = [
        "uv", "run", "--python", "3.12", "python", "scripts/evaluate_workspace_agent.py",
        "--tokenizer", str(tokenizer_file),
        "--generator", str(generator_file),
        "--output", str(eval_output_file),
        "--device", "cpu",
        "--backend", "ncm",
        "--prompt-set", "heldout",
        "--cases-per-family", "2",
        "--seed", str(seed),
    ]
    logger.info("Evaluating RPS-NCM checkpoint on held-out tasks...")
    try:
        subprocess.run(cmd, check=True)
        logger.info("Evaluation complete. Results saved to %s", eval_output_file)
    except Exception as exc:
        logger.warning("Evaluation warning: %s", exc)


def main():
    parser = argparse.ArgumentParser(description="RPS-NCM Autonomous Distillation and Training Engine")
    parser.add_argument("--teacher-url", default=PHONE_TEACHER_URL)
    parser.add_argument("--teacher-model", default="qwen3.8-9b")
    parser.add_argument("--base-mix", type=Path, default=DEFAULT_MIX)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--initial-generator", type=Path, default=DEFAULT_GENERATOR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--steps-per-cycle", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--target-cycles", type=int, default=20)
    parser.add_argument("--start-seed", type=int, default=2026)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "logs").mkdir(exist_ok=True)

    log_file = args.output / "logs/rps_ncm_runner.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    logger = logging.getLogger("RPS-NCM")

    logger.info("==================================================")
    logger.info("  RPS-NCM: Autonomous Training & Distillation     ")
    logger.info("  Teacher: %s (%s)", args.teacher_url, args.teacher_model)
    logger.info("  Student: RPS-NCM Generator (PC)                ")
    logger.info("==================================================")

    if not check_phone_teacher(args.teacher_url):
        logger.error("Phone teacher at %s is unreachable! Aborting.", args.teacher_url)
        sys.exit(1)

    accepted_teacher_file = args.output / "teacher/accepted_teacher_traces.jsonl"
    existing_teacher = read_jsonl(accepted_teacher_file)
    base_rows = read_jsonl(args.base_mix)

    current_generator = args.initial_generator
    seed = args.start_seed
    cycle = 1

    while cycle <= args.target_cycles:
        logger.info(">>> CYCLE %d / %d (Seed %d) <<<", cycle, args.target_cycles, seed)

        batch_file = args.output / f"teacher/batch-seed-{seed}.jsonl"
        collect_cmd = [
            sys.executable, str(ROOT / "scripts/distill_workspace_teacher.py"),
            "--base-url", args.teacher_url,
            "--model", args.teacher_model,
            "--families", "add,reverse,uppercase,is_even",
            "--groups-per-family", "1",
            "--max-steps", "8",
            "--prefix-bytes", "510",
            "--seq-len", "256",
            "--max-tokens", "384",
            "--temperature", "0.2",
            "--timeout", "300",
            "--seed", str(seed),
            "--output", str(batch_file),
        ]

        logger.info("Streaming new reasoning and tool traces from S25 Ultra teacher...")
        try:
            subprocess.run(collect_cmd, check=True)
        except subprocess.CalledProcessError as err:
            logger.error("Teacher batch collection failed: %s. Retrying after 30s...", err)
            time.sleep(30)
            seed += 1
            continue

        batch_rows = read_jsonl(batch_file)
        new_accepted = filter_teacher_rows(batch_rows, existing_teacher, logger)

        if new_accepted:
            existing_teacher.extend(new_accepted)
            atomic_jsonl(accepted_teacher_file, existing_teacher)

            mix_file = args.output / f"mix/rps_ncm_mix_cycle_{cycle:04d}.jsonl"
            combined_data = base_rows + existing_teacher
            atomic_jsonl(mix_file, combined_data)
            logger.info("Active dataset expanded to %d total rows (%d accepted teacher rows)",
                        len(combined_data), len(existing_teacher))

            cycle_dir = args.output / f"models/cycle_{cycle:04d}"
            current_generator = run_training_cycle(
                mix_file=mix_file,
                output_dir=cycle_dir,
                tokenizer_file=args.tokenizer,
                resume_checkpoint=current_generator,
                steps=args.steps_per_cycle,
                batch_size=args.batch_size,
                seed=seed,
                logger=logger,
            )

            eval_file = args.output / f"eval/eval_cycle_{cycle:04d}.jsonl"
            run_heldout_evaluation(
                generator_file=current_generator,
                tokenizer_file=args.tokenizer,
                eval_output_file=eval_file,
                seed=seed,
                logger=logger,
            )

            cycle += 1
        else:
            logger.info("Batch yielded duplicate or rejected traces. Advancing seed to vary task prompts...")

        seed += 1
        time.sleep(5)

    logger.info("All %d distillation cycles completed successfully! RPS-NCM is trained.", args.target_cycles)


if __name__ == "__main__":
    main()
