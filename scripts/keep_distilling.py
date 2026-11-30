from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import random
import shlex
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

from prepare_workspace_pairs import TASKS

ROOT = Path(__file__).resolve().parents[1]
OWNER_HOME = ROOT.parents[1]
DEFAULT_OUT = ROOT / "artifacts/agentic-ncm-autoloop"
DEFAULT_MIX = ROOT / "data/agent_workspace_teacher_mix_v9.jsonl"
DEFAULT_TOKENIZER = ROOT / "artifacts/agentic-ncm-v2/tokenizer.pt"
DEFAULT_GENERATOR = ROOT / "artifacts/agentic-ncm-v2/generator.pt"
DEFAULT_MODEL = OWNER_HOME / ".cache/ncm-models/Qwen3.8-9B-Q4_K_M.gguf"
DEFAULT_SERVER = OWNER_HOME / "Projects/llama.cpp/build/bin/llama-server"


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
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def split_audit(
    rows: list[dict[str, Any]], seed: int = 42, validation_fraction: float = 0.1
) -> dict[str, int]:
    targets: dict[str, str] = {}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for index, row in enumerate(rows):
        previous = targets.setdefault(row["prompt"], row["completion"])
        if previous != row["completion"]:
            raise ValueError(f"conflicting labels for prompt: {row['prompt'][:100]!r}")
        group = row.get("group", f"ungrouped:{index}")
        groups[group].append(row)
    ids = list(groups)
    if len(ids) < 2:
        raise ValueError("at least two task groups are required for a held-out split")
    random.Random(seed).shuffle(ids)
    n_validation = min(len(ids) - 1, max(1, round(len(ids) * validation_fraction)))
    validation = set(ids[:n_validation])
    train_prompts = {
        row["prompt"]
        for group, items in groups.items()
        if group not in validation
        for row in items
    }
    validation_prompts = {
        row["prompt"]
        for group, items in groups.items()
        if group in validation
        for row in items
    }
    overlap = train_prompts & validation_prompts
    if overlap:
        raise ValueError(f"{len(overlap)} exact prompts cross the train/validation split")
    return {
        "rows": len(rows),
        "groups": len(groups),
        "unique_prompts": len(targets),
        "training_groups": len(ids) - n_validation,
        "validation_groups": n_validation,
        "exact_prompt_overlap": 0,
    }


def test_passed_in_prompt(prompt: str) -> bool:
    marker = "tool:run_tests:"
    if marker not in prompt:
        return False
    observation = prompt.rsplit(marker, 1)[1].split("\nNEXT:", 1)[0].strip()
    try:
        return json.loads(observation).get("exit_code") == 0
    except (json.JSONDecodeError, AttributeError):
        return False


def validate_episode(
    family: str, rows: list[dict[str, Any]], metadata: dict[str, Any]
) -> tuple[bool, str]:
    if family not in TASKS or not rows:
        return False, "unknown family or empty episode"
    if any(row.get("task_family") != family for row in rows):
        return False, "episode contains mixed task families"
    actions: list[dict[str, Any]] = []
    for row in rows:
        try:
            action = json.loads(row["completion"])
        except (KeyError, json.JSONDecodeError):
            return False, "invalid completion JSON"
        if not isinstance(action, dict):
            return False, "completion is not an action object"
        actions.append(action)
    tool_names = [
        action.get("tool", "final" if "final" in action else "")
        for action in actions
    ]
    supported = {"read_file", "write_file", "inspect_diff", "run_tests", "final"}
    if any(name not in supported for name in tool_names):
        return False, "episode contains an unsupported action"
    writes = [i for i, name in enumerate(tool_names) if name == "write_file"]
    tests = [i for i, name in enumerate(tool_names) if name == "run_tests"]
    finals = [i for i, name in enumerate(tool_names) if name == "final"]
    if len(writes) != 1 or not tests or len(finals) != 1:
        return False, "expected one focused write, tests, and one final"
    if not (writes[0] < tests[-1] < finals[0] == len(rows) - 1):
        return False, "tests and final are out of order"
    if any(index > tests[-1] for index in writes):
        return False, "a write follows the last test"
    write = actions[writes[0]]
    if write.get("args", {}).get("path") != "app.py":
        return False, "write escaped the expected source file"
    if write.get("args", {}).get("content") != TASKS[family]["correct"]:
        return False, "solution differs from the reviewed general implementation"
    if not test_passed_in_prompt(rows[finals[0]]["prompt"]):
        return False, "final does not follow a passing test observation"
    return True, "accepted"


def filter_teacher_rows(
    rows: list[dict[str, Any]],
    metadata: dict[str, Any],
    existing_rows: list[dict[str, Any]],
    logger: logging.Logger,
) -> list[dict[str, Any]]:
    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_group[row["group"]].append(row)
    known = {row["prompt"]: row["completion"] for row in existing_rows}
    known_groups = {row["group"] for row in existing_rows}
    additions: list[dict[str, Any]] = []
    for episode in metadata.get("episodes", []):
        if episode.get("status") != "accepted":
            continue
        group = episode.get("group")
        if group in known_groups:
            logger.info("skip teacher group already present: %s", group)
            continue
        group_rows = by_group.get(group, [])
        family = group_rows[0].get("task_family", "") if group_rows else ""
        safe, reason = validate_episode(family, group_rows, episode)
        if not safe:
            logger.warning("skip %s: %s", group, reason)
            continue
        group_targets: dict[str, str] = {}
        conflict = False
        for row in group_rows:
            previous = group_targets.setdefault(row["prompt"], row["completion"])
            if previous != row["completion"]:
                conflict = True
                break
        if conflict:
            logger.warning("skip %s: conflicting prompt labels inside episode", group)
            continue
        duplicates = [
            row for row in group_rows if row["prompt"] in known
        ]
        if duplicates:
            if all(known[row["prompt"]] == row["completion"] for row in duplicates):
                logger.info("skip duplicate teacher group %s", group)
            else:
                logger.warning("skip conflicting teacher group %s", group)
            continue
        additions.extend(group_rows)
        known_groups.add(group)
        for row in group_rows:
            known[row["prompt"]] = row["completion"]
        logger.info("accepted teacher group %s (%d rows)", group, len(group_rows))
    return additions


def run_logged(command: list[str], logger: logging.Logger) -> None:
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=environment,
    )
    assert process.stdout is not None
    for line in process.stdout:
        logger.info("%s", line.rstrip())
    code = process.wait()
    if code:
        raise subprocess.CalledProcessError(code, command)


def teacher_ready(base_url: str) -> bool:
    for suffix in ("/health", "/v1/models"):
        try:
            with urllib.request.urlopen(base_url.rstrip("/") + suffix, timeout=3):
                return True
        except (OSError, urllib.error.URLError):
            pass
    return False


def start_teacher_server(args: argparse.Namespace, output: Path, logger: logging.Logger):
    if teacher_ready(args.teacher_url):
        logger.info("using existing local teacher at %s", args.teacher_url)
        return None
    if not args.model_file.is_file():
        raise FileNotFoundError(f"local Qwen GGUF not found: {args.model_file}")
    if not args.server_bin.is_file():
        raise FileNotFoundError(f"local llama-server not found: {args.server_bin}")
    address = urllib.parse.urlparse(args.teacher_url)
    host = address.hostname or "127.0.0.1"
    port = address.port or 8080
    command = [
        str(args.server_bin), "--model", str(args.model_file),
        "--alias", args.teacher_model, "--host", host, "--port", str(port),
        "--ctx-size", str(args.context), "--device", args.server_device,
        "--n-gpu-layers", "99",
    ]
    log_stream = (output / "logs/qwen-local.log").open("ab", buffering=0)
    process = subprocess.Popen(
        command, stdout=log_stream, stderr=subprocess.STDOUT, start_new_session=True
    )
    logger.info("started local Qwen server pid=%d; log=%s", process.pid, output / "logs/qwen-local.log")
    deadline = time.monotonic() + args.server_wait
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {process.returncode}")
        if teacher_ready(args.teacher_url):
            return process
        time.sleep(3)
    process.terminate()
    raise TimeoutError("local llama-server did not become ready before timeout")


def remote(host: str, command: str, *, data: bytes | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ssh", host, command],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )


def sync_remote_source(host: str, remote_project: str, logger: logging.Logger) -> None:
    members = [Path("pyproject.toml")]
    lock = ROOT / "uv.lock"
    if lock.exists():
        members.append(Path("uv.lock"))
    members.extend(sorted(Path("src/ncm_lab").glob("*.py")))
    members.extend(sorted(Path("scripts").glob("*.py")))
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as bundle:
        for member in members:
            bundle.add(ROOT / member, arcname=str(member))
    command = (
        f"mkdir -p {shlex.quote(remote_project)} && "
        f"tar -xzf - -C {shlex.quote(remote_project)}"
    )
    result = remote(host, command, data=archive.getvalue())
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    logger.info("synced %d source files to %s via ssh", len(members), remote_project)


def send_file(host: str, source: Path, destination: str) -> None:
    parent = str(Path(destination).parent)
    command = f"mkdir -p {shlex.quote(parent)} && cat > {shlex.quote(destination)}"
    with source.open("rb") as stream:
        result = subprocess.run(
            ["ssh", host, command], stdin=stream, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace"))


def remote_sha256(host: str, path: str) -> str:
    result = remote(host, f"sha256sum {shlex.quote(path)}")
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace"))
    return result.stdout.decode().split()[0]


def remote_stream(
    host: str, remote_project: str, command: str, logger: logging.Logger
) -> None:
    run_logged(
        ["ssh", host, f"cd {shlex.quote(remote_project)} && {command}"], logger
    )


def initialize_remote(
    args: argparse.Namespace, state: dict[str, Any] | None, logger: logging.Logger
) -> dict[str, Any]:
    sync_remote_source(args.ssh_host, args.remote_project, logger)
    remote_stream(
        args.ssh_host,
        args.remote_project,
        "uv python install 3.12 && uv sync --python 3.12",
        logger,
    )
    remote_root = str(Path(args.remote_project) / "artifacts/agentic-ncm-autoloop")
    bootstrap = str(Path(remote_root) / "bootstrap/generator.pt")
    tokenizer = str(Path(remote_root) / "tokenizer.pt")
    if state is None:
        send_file(args.ssh_host, args.initial_generator, bootstrap)
        send_file(args.ssh_host, args.tokenizer, tokenizer)
        if remote_sha256(args.ssh_host, bootstrap) != sha256(args.initial_generator):
            raise RuntimeError("initial generator checksum differs after SSH transfer")
        if remote_sha256(args.ssh_host, tokenizer) != sha256(args.tokenizer):
            raise RuntimeError("tokenizer checksum differs after SSH transfer")
        return {
            "cycle": 0,
            "next_seed": args.seed,
            "trained_teacher_rows": 0,
            "last_generator": bootstrap,
            "tokenizer": tokenizer,
            "base_mix_sha256": sha256(args.base_mix),
        }
    if state.get("base_mix_sha256") != sha256(args.base_mix):
        raise ValueError("base mix changed since this runner state was created")
    if remote(args.ssh_host, f"test -s {shlex.quote(state['last_generator'])}").returncode != 0:
        send_file(args.ssh_host, args.initial_generator, bootstrap)
        if remote_sha256(args.ssh_host, bootstrap) != sha256(args.initial_generator):
            raise RuntimeError("recovery generator checksum differs after SSH transfer")
        state["last_generator"] = bootstrap
        state["trained_teacher_rows"] = 0
    if (
        remote(args.ssh_host, f"test -s {shlex.quote(tokenizer)}").returncode != 0
        or remote_sha256(args.ssh_host, tokenizer) != sha256(args.tokenizer)
    ):
        send_file(args.ssh_host, args.tokenizer, tokenizer)
        if remote_sha256(args.ssh_host, tokenizer) != sha256(args.tokenizer):
            raise RuntimeError("tokenizer checksum differs after recovery transfer")
    state["tokenizer"] = tokenizer
    return state


def collect_batch(
    args: argparse.Namespace, seed: int, path: Path, logger: logging.Logger
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    meta_path = path.with_suffix(".meta.json")
    if path.exists() and meta_path.exists():
        return read_jsonl(path), json.loads(meta_path.read_text(encoding="utf-8"))
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(ROOT / "scripts/distill_workspace_teacher.py"),
        "--base-url", args.teacher_url, "--model", args.teacher_model,
        "--families", "add,reverse,uppercase,is_even",
        "--groups-per-family", str(args.groups_per_family),
        "--max-steps", "8", "--prefix-bytes", "510", "--seq-len", "256",
        "--max-tokens", "384", "--temperature", "0.1", "--timeout", "300",
        "--seed", str(seed), "--output", str(path),
    ]
    run_logged(command, logger)
    return read_jsonl(path), json.loads(meta_path.read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Keep Qwen local on the RX 580 and train NCM on macbookpro."
    )
    parser.add_argument("--ssh-host", default="macbookpro")
    parser.add_argument("--remote-project", default=os.environ.get("NCM_REMOTE_PROJECT", str(Path.home() / "Projects" / "ncm-teacher-distill")))
    parser.add_argument("--teacher-url", default="http://127.0.0.1:8080")
    parser.add_argument("--teacher-model", default="qwen-teacher")
    parser.add_argument("--model-file", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--server-bin", type=Path, default=DEFAULT_SERVER)
    parser.add_argument("--server-device", default="Vulkan0")
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--server-wait", type=int, default=240)
    parser.add_argument("--base-mix", type=Path, default=DEFAULT_MIX)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--initial-generator", type=Path, default=DEFAULT_GENERATOR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--groups-per-family", type=int, default=1)
    parser.add_argument("--steps-per-cycle", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-cycles", type=int, default=0, help="0 keeps running until interrupted")
    parser.add_argument("--seed", type=int, default=51)
    parser.add_argument("--pause-seconds", type=int, default=15)
    parser.add_argument("--retry-seconds", type=int, default=60)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    for path in (args.base_mix, args.tokenizer, args.initial_generator):
        if not path.is_file():
            raise SystemExit(f"required local training file not found: {path}")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(args.output / "runner.log", encoding="utf-8"),
        ],
    )
    logger = logging.getLogger("keep_distilling")
    state_path = args.output / "state.json"
    teacher_rows_path = args.output / "accepted-teacher.jsonl"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else None
    base_rows = read_jsonl(args.base_mix)
    teacher_rows = read_jsonl(teacher_rows_path) if teacher_rows_path.exists() else []
    server = None
    try:
        server = start_teacher_server(args, args.output, logger)
        state = initialize_remote(args, state, logger)
        atomic_json(state_path, state)
        batches = 0
        logger.info(
            "ready: local Qwen; remote NCM; base rows=%d; next seed=%d",
            len(base_rows), state["next_seed"],
        )
        while not args.max_cycles or batches < args.max_cycles:
            seed = state["next_seed"]
            batch_path = args.output / "teacher" / f"teacher-seed-{seed}.jsonl"
            try:
                rows, metadata = collect_batch(args, seed, batch_path, logger)
                additions = filter_teacher_rows(
                    rows, metadata, base_rows + teacher_rows, logger
                )
                if additions:
                    teacher_rows.extend(additions)
                    atomic_jsonl(teacher_rows_path, teacher_rows)
                state["next_seed"] = seed + 1
                state["last_seed"] = seed
                state["accepted_teacher_rows"] = len(teacher_rows)
                atomic_json(state_path, state)
                batches += 1

                if len(teacher_rows) > state["trained_teacher_rows"]:
                    mix_rows = base_rows + teacher_rows
                    audit = split_audit(mix_rows)
                    cycle = state["cycle"] + 1
                    mix_path = args.output / "mix" / f"mix-cycle-{cycle:04d}.jsonl"
                    atomic_jsonl(mix_path, mix_rows)
                    remote_mix = (
                        Path(args.remote_project) / "data/autoloop" / mix_path.name
                    )
                    send_file(args.ssh_host, mix_path, str(remote_mix))
                    if remote_sha256(args.ssh_host, str(remote_mix)) != sha256(mix_path):
                        raise RuntimeError("training data checksum differs after SSH transfer")
                    remote_cycle = (
                        Path(args.remote_project) / "artifacts/agentic-ncm-autoloop"
                        / f"cycle-{cycle:04d}"
                    )
                    previous = state["last_generator"]
                    command = (
                        f"mkdir -p {shlex.quote(str(remote_cycle))} && "
                        f"PYTHONUNBUFFERED=1 uv run --python 3.12 ncm-train --stage generator "
                        f"--data {shlex.quote(str(remote_mix))} "
                        f"--output {shlex.quote(str(remote_cycle))} "
                        f"--tokenizer {shlex.quote(state['tokenizer'])} "
                        f"--resume-generator {shlex.quote(previous)} --device cpu "
                        f"--steps {args.steps_per_cycle} --batch-size {args.batch_size} "
                        f"--eval-pairs 64 --prefix-len 512 --seq-len 256 "
                        f"--generator-width 128 --generator-layers 2 --heads 4 "
                        f"--corruption 0.3 --learning-rate 0.0001 "
                        f"--seed {args.seed + cycle} --split-seed 42"
                    )
                    logger.info("training remote cycle %d on %s", cycle, audit)
                    remote_stream(args.ssh_host, args.remote_project, command, logger)
                    next_generator = str(remote_cycle / "generator.pt")
                    check = remote(
                        args.ssh_host, f"test -s {shlex.quote(next_generator)}"
                    )
                    if check.returncode:
                        raise RuntimeError("remote training returned without generator.pt")
                    state.update(
                        cycle=cycle,
                        last_generator=next_generator,
                        trained_teacher_rows=len(teacher_rows),
                        last_mix_sha256=sha256(mix_path),
                        last_split_audit=audit,
                    )
                    atomic_json(state_path, state)
                    eval_path = str(remote_cycle / "eval-heldout.jsonl")
                    evaluation = (
                        f"PYTHONUNBUFFERED=1 uv run --python 3.12 python scripts/evaluate_workspace_agent.py "
                        f"--tokenizer {shlex.quote(state['tokenizer'])} "
                        f"--generator {shlex.quote(next_generator)} "
                        f"--output {shlex.quote(eval_path)} --device cpu --backend ncm "
                        f"--prompt-set heldout --cases-per-family 2 "
                        f"--seed {2027 + cycle}"
                    )
                    try:
                        remote_stream(args.ssh_host, args.remote_project, evaluation, logger)
                    except Exception:
                        logger.exception("cycle %d evaluation failed; checkpoint is retained", cycle)
                else:
                    logger.info("no new clean teacher rows; training will wait for better traces")
            except KeyboardInterrupt:
                raise
            except Exception:
                logger.exception("cycle failed; retrying in %d seconds", args.retry_seconds)
                time.sleep(args.retry_seconds)
            if not args.max_cycles or batches < args.max_cycles:
                time.sleep(args.pause_seconds)
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    main()
