#!/usr/bin/env python3
"""Run continuous NCM distillation: Qwen Teacher on S25 Ultra, NCM Student on local PC."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shlex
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
DEFAULT_OUT = ROOT / "artifacts/agentic-ncm-autoloop"
DEFAULT_MIX = ROOT / "data/agent_workspace_teacher_mix_v9.jsonl"
DEFAULT_TOKENIZER = ROOT / "artifacts/agentic-ncm-v2/tokenizer.pt"
DEFAULT_GENERATOR = ROOT / "artifacts/agentic-ncm-v2/generator.pt"
PHONE_TEACHER_URL = os.environ.get("NCM_PHONE_TEACHER_URL", "http://127.0.0.1:8080")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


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
    metadata: dict[str, Any],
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
            logger.info("skip duplicate group %s", group)
            continue
        family = group_rows[0].get("task_family", "")
        ok, reason = evaluate_teacher_episode(family, group_rows)
        if ok:
            accepted.extend(group_rows)
            logger.info("accepted group %s (%d rows)", group, len(group_rows))
        else:
            logger.warning("rejected group %s: %s", group, reason)
    return accepted


def train_local_ncm(
    mix_path: Path,
    output_dir: Path,
    tokenizer_path: Path,
    resume_generator: Path,
    steps: int,
    batch_size: int,
    seed: int,
    logger: logging.Logger,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "uv", "run", "--python", "3.12", "ncm-train",
        "--stage", "generator",
        "--data", str(mix_path),
        "--output", str(output_dir),
        "--tokenizer", str(tokenizer_path),
        "--resume-generator", str(resume_generator),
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
    logger.info("Running local NCM training: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return output_dir / "generator.pt"


def main():
    parser = argparse.ArgumentParser(description="Distill with Qwen Teacher on S25 Ultra, NCM Student on PC")
    parser.add_argument("--teacher-url", default=PHONE_TEACHER_URL)
    parser.add_argument("--teacher-model", default="qwen3.8-9b")
    parser.add_argument("--base-mix", type=Path, default=DEFAULT_MIX)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--initial-generator", type=Path, default=DEFAULT_GENERATOR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--groups-per-family", type=int, default=1)
    parser.add_argument("--steps-per-cycle", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=170)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger("phone_distill")

    logger.info("=== STARTING DISTILLATION PIPELINE ===")
    logger.info("Teacher: S25 Ultra at %s (%s)", args.teacher_url, args.teacher_model)
    logger.info("Student: Local PC NCM Generator")

    state_path = args.output / "state_phone.json"
    teacher_path = args.output / "accepted-teacher.jsonl"
    existing_teacher = read_jsonl(teacher_path) if teacher_path.exists() else []
    base_rows = read_jsonl(args.base_mix)

    cycle = 1
    seed = args.seed
    last_generator = args.initial_generator

    while True:
        logger.info("--- Cycle %d (Seed %d) ---", cycle, seed)
        batch_path = args.output / "teacher" / f"teacher-seed-{seed}.jsonl"
        collect_cmd = [
            sys.executable, str(ROOT / "scripts/distill_workspace_teacher.py"),
            "--base-url", args.teacher_url,
            "--model", args.teacher_model,
            "--families", "add,reverse,uppercase,is_even",
            "--groups-per-family", str(args.groups_per_family),
            "--max-steps", "8", "--prefix-bytes", "510", "--seq-len", "256",
            "--max-tokens", "384", "--temperature", "0.1", "--timeout", "300",
            "--seed", str(seed), "--output", str(batch_path),
        ]
        logger.info("Collecting teacher traces from S25 Ultra...")
        subprocess.run(collect_cmd, check=True)

        batch_rows = read_jsonl(batch_path)
        batch_meta = json.loads(batch_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        new_accepted = filter_teacher_rows(batch_rows, batch_meta, existing_teacher, logger)

        if new_accepted:
            existing_teacher.extend(new_accepted)
            atomic_jsonl(teacher_path, existing_teacher)
            mix_rows = base_rows + existing_teacher
            mix_path = args.output / "mix" / f"mix-cycle-{cycle:04d}.jsonl"
            atomic_jsonl(mix_path, mix_rows)

            cycle_out = args.output / f"cycle-{cycle:04d}"
            last_generator = train_local_ncm(
                mix_path=mix_path,
                output_dir=cycle_out,
                tokenizer_path=args.tokenizer,
                resume_generator=last_generator,
                steps=args.steps_per_cycle,
                batch_size=args.batch_size,
                seed=seed,
                logger=logger,
            )
            logger.info("Cycle %d complete! Checkpoint saved to %s", cycle, last_generator)
            cycle += 1
        else:
            logger.info("No new non-duplicate accepted rows in seed %d; moving to next seed", seed)

        seed += 1
        time.sleep(5)


if __name__ == "__main__":
    main()
