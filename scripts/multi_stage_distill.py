#!/usr/bin/env python3
"""Multi-stage Autonomous Distillation Orchestrator for RPS-NCM.

Stage 1: Distill tool-use, code repair, & syntax loops from Qwen3.8-9B-abliterated.
Stage 2: Switch server to Ternary-Bonsai-2.5-27B and distill advanced agentic reasoning.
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
PHONE_HOST = os.environ.get("NCM_PHONE_HOST", "127.0.0.1")
PHONE_URL = os.environ.get("NCM_PHONE_TEACHER_URL", f"http://{PHONE_HOST}:8080")
PHONE_BIND_HOST = os.environ.get("NCM_PHONE_BIND_HOST", PHONE_HOST)
SSH_KEY = os.path.expanduser(os.environ.get("NCM_PHONE_SSH_KEY", str(Path.home() / ".ssh" / "id_ed25519")))
SSH_USER = os.environ.get("NCM_PHONE_SSH_USER", "android")
SSH_PORT = os.environ.get("NCM_PHONE_SSH_PORT", "8022")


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


def check_phone_model(url: str) -> str:
    try:
        req = urllib.request.Request(f"{url.rstrip('/')}/v1/models", headers={"User-Agent": "RPS-NCM-Client"})
        with urllib.request.urlopen(req, timeout=5) as res:
            data = json.loads(res.read().decode("utf-8"))
            if data.get("data"):
                return data["data"][0].get("id", "")
    except Exception:
        pass
    return ""


def switch_phone_model(model_name: str, logger: logging.Logger) -> bool:
    logger.info("Requesting S25 Ultra to switch active model to: %s", model_name)
    ssh_cmd = [
        "ssh", "-i", SSH_KEY, "-p", SSH_PORT, f"{SSH_USER}@{PHONE_HOST}",
        f"pkill -x llama-server || true; sleep 2; nohup ~/llama.cpp/build/bin/llama-server -m ~/models/{model_name} --host {PHONE_BIND_HOST} --port 8080 -c 4096 -t 8 --alias {model_name} > ~/llama.cpp/server.log 2>&1 &"
    ]
    subprocess.run(ssh_cmd, check=True)
    for _ in range(30):
        time.sleep(3)
        current = check_phone_model(PHONE_URL)
        if current == model_name:
            logger.info("Successfully switched to model: %s", current)
            return True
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
    # distill_workspace_teacher.py only writes verified accepted episodes to the output jsonl!
    existing_prompts = {r["prompt"] for r in existing_rows}
    accepted: list[dict[str, Any]] = []
    for row in rows:
        if row["prompt"] not in existing_prompts:
            accepted.append(row)
            existing_prompts.add(row["prompt"])
    logger.info("Found %d new accepted teacher rows (out of %d total rows in batch)", len(accepted), len(rows))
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
        "docker", "run", "--rm",
        "--network", "host",
        "--device=/dev/kfd",
        "--device=/dev/dri",
        "--group-add", "983",
        "--group-add", "987",
        "-v", f"{ROOT}:/ncm-project",
        "-w", "/ncm-project",
        "-e", "PYTHONPATH=/ncm-project/src",
        "ghcr.io/schaka/rocm-migraphx-ort-torch-builder:latest-gfx803",
        "python", "-u", "-m", "ncm_lab.train",
        "--stage", "generator",
        "--data", str(Path("/ncm-project") / mix_file.resolve().relative_to(ROOT)),
        "--output", str(Path("/ncm-project") / output_dir.resolve().relative_to(ROOT)),
        "--tokenizer", str(Path("/ncm-project") / tokenizer_file.resolve().relative_to(ROOT)),
        "--resume-generator", str(Path("/ncm-project") / resume_checkpoint.resolve().relative_to(ROOT)),
        "--device", "cuda",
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


def main():
    parser = argparse.ArgumentParser(description="Multi-Stage Distillation for RPS-NCM")
    parser.add_argument("--base-mix", type=Path, default=DEFAULT_MIX)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--initial-generator", type=Path, default=DEFAULT_GENERATOR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--stage1-cycles", type=int, default=5, help="Cycles with Qwen-9B")
    parser.add_argument("--stage2-cycles", type=int, default=15, help="Cycles with Ternary-Bonsai-27B")
    parser.add_argument("--steps-per-cycle", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "logs").mkdir(exist_ok=True)
    log_file = args.output / "logs/multi_stage_runner.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    logger = logging.getLogger("RPS-NCM-MultiStage")

    logger.info("==================================================")
    logger.info("  RPS-NCM: Multi-Stage Distillation Initiated    ")
    logger.info("  Stage 1: Qwen3.8-9B (%d cycles)                 ", args.stage1_cycles)
    logger.info("  Stage 2: Ternary-Bonsai-2.5-27B (%d cycles)     ", args.stage2_cycles)
    logger.info("==================================================")

    accepted_file = args.output / "teacher/accepted_traces.jsonl"
    existing_teacher = read_jsonl(accepted_file)
    base_rows = read_jsonl(args.base_mix)

    current_generator = args.initial_generator
    seed = args.seed
    total_cycles = args.stage1_cycles + args.stage2_cycles
    cycle = 1

    current_loaded_model = None
    while cycle <= total_cycles:
        is_stage_2 = cycle > args.stage1_cycles
        stage_name = "Stage 2 (Bonsai 27B)" if is_stage_2 else "Stage 1 (Qwen 9B)"
        active_model = "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf" if is_stage_2 else "Qwen3.8-9B-abliterated-25.Q4_K_M.gguf"

        if current_loaded_model != active_model:
            if check_phone_model(PHONE_URL) != active_model:
                if not switch_phone_model(active_model, logger):
                    raise RuntimeError("Teacher failed to load")
            current_loaded_model = active_model

        logger.info(">>> CYCLE %d / %d [%s] (Seed %d) <<<", cycle, total_cycles, stage_name, seed)
        batch_file = args.output / f"teacher/batch-cycle-{cycle:04d}-seed-{seed}.jsonl"

        collect_cmd = [
            sys.executable, str(ROOT / "scripts/distill_workspace_teacher.py"),
            "--base-url", PHONE_URL,
            "--model", active_model,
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

        # Clean up stale non-accepted outputs if retrying
        if batch_file.exists():
            batch_file.unlink()
        meta_file = batch_file.with_suffix('.meta.json')
        if meta_file.exists():
            meta_file.unlink()

        logger.info("Streaming teacher traces from S25 Ultra...")
        try:
            subprocess.run(collect_cmd, check=True)
        except subprocess.CalledProcessError as err:
            logger.error("Batch collection failed: %s. Retrying in 15s...", err)
            time.sleep(15)
            seed += 1
            continue

        batch_rows = read_jsonl(batch_file)
        new_accepted = filter_teacher_rows(batch_rows, existing_teacher, logger)

        if new_accepted:
            existing_teacher.extend(new_accepted)
            atomic_jsonl(accepted_file, existing_teacher)

            mix_file = args.output / f"mix/mix_cycle_{cycle:04d}.jsonl"
            combined = base_rows + existing_teacher
            atomic_jsonl(mix_file, combined)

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
            logger.info("Cycle %d complete! Checkpoint saved: %s", cycle, current_generator)
            cycle += 1
        else:
            logger.info("No new unique accepted traces; incrementing seed.")

        seed += 1
        time.sleep(5)

    logger.info("ALL %d CYCLES COMPLETE! RPS-NCM IS FULLY TRAINED ACROSS BOTH STAGES.", total_cycles)


if __name__ == "__main__":
    main()
