from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import random
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ncm_lab.agent import run_agent
from prepare_workspace_pairs import TASKS, TEST_COMMAND, make_case

EVAL_TEMPLATES = {
    "add": [
        "Correct add(a, b) in app.py so add(LEFT, RIGHT) equals TOTAL. Inspect the project and run its tests.",
        "The app's add function subtracts. Fix it to sum LEFT and RIGHT, then verify the project tests pass.",
    ],
    "reverse": [
        "Update reverse_text in app.py so it maps TEXT to EXPECTED. Run the project test suite before finishing.",
        "Repair reverse_text(text): the value TEXT must produce EXPECTED. Inspect the project and run tests.",
    ],
    "uppercase": [
        "Change normalize in app.py so TEXT becomes EXPECTED. Use the project tests to verify the fix.",
        "Fix normalize(text) to uppercase the input, including TEXT. Run the test suite before you finish.",
    ],
    "is_even": [
        "Fix is_even in app.py so the even value VALUE returns True. Inspect the project and run its tests.",
        "Correct the parity check in app.py, then run tests for both even and odd integers.",
    ],
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_test_command(value: str) -> list[str]:
    try:
        command = json.loads(value)
    except json.JSONDecodeError as error:
        raise SystemExit("--test-command must be a JSON argv array") from error
    if not isinstance(command, list) or not all(
        isinstance(argument, str) for argument in command
    ):
        raise SystemExit("--test-command must be a JSON argv array of strings")
    return command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate NCM tool use on held-out temporary projects."
    )
    parser.add_argument("--tokenizer", default="artifacts/agent/tokenizer.pt")
    parser.add_argument("--generator", required=True)
    parser.add_argument("--output", default="artifacts/eval/workspace-rollouts.jsonl")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--backend", choices=("ncm", "ar"), default="ncm")
    parser.add_argument(
        "--prompt-set",
        choices=("heldout", "train"),
        default="heldout",
        help="Use held-out task wording or the training task templates.",
    )
    parser.add_argument("--cases-per-family", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument(
        "--test-command",
        default=json.dumps(TEST_COMMAND),
        help="Host-configured command as a JSON argv array.",
    )
    return parser


def evaluate_case(
    family: str,
    index: int,
    task: str,
    tests: str,
    args: argparse.Namespace,
    test_command: list[str],
) -> dict[str, Any]:
    trace: list[dict[str, Any]] = []
    console = io.StringIO()
    with tempfile.TemporaryDirectory(prefix="ncm-workspace-eval-") as directory:
        root = Path(directory)
        (root / "app.py").write_text(TASKS[family]["wrong"], encoding="utf-8")
        (root / "test_app.py").write_text(tests, encoding="utf-8")
        run_args = SimpleNamespace(
            tokenizer=args.tokenizer,
            generator=args.generator,
            task=task,
            stdin="",
            expected_stdout=None,
            initial_script="",
            device=args.device,
            backend=args.backend,
            action_format="json",
            state_format="legacy",
            workspace_tools=True,
            workspace=str(root),
            test_command=test_command,
            max_steps=args.max_steps,
            temperature=0.0,
            top_k=16,
            verification_cases=[],
        )
        started = time.perf_counter()
        with contextlib.redirect_stdout(console):
            final = run_agent(run_args, trace=trace)
        elapsed = time.perf_counter() - started

        tests = [
            event["result"]
            for event in trace
            if event.get("type") == "observation" and event.get("tool") == "run_tests"
        ]
        tests_passed = bool(tests and tests[-1].get("exit_code") == 0)
        actions = [event for event in trace if event.get("type") == "action"]
        invalid_actions = [
            event for event in trace if event.get("type") == "invalid_action"
        ]
        repeated_actions = [
            event for event in trace if event.get("type") == "repeated_action"
        ]
        parser_recoveries = [
            event
            for event in [*actions, *repeated_actions]
            if event.get("parser_recovered") is True
        ]
        invalid_action_count = len(invalid_actions) + sum(
            event.get("parser_invalid") is True for event in repeated_actions
        )
        decision_events = [*actions, *invalid_actions, *repeated_actions]
        return {
            "family": family,
            "case": index,
            "task": task,
            "final_accepted": final is not None
            and any(
                event.get("type") == "final" and event.get("accepted") is True
                for event in trace
            ),
            "tests_run": len(tests),
            "tests_passed": tests_passed,
            "task_success": final is not None and tests_passed,
            "decision_count": len(actions) + len(invalid_actions) + len(repeated_actions),
            "model_evaluations": sum(
                event.get("model_evaluations", 0) for event in decision_events
            ),
            "elapsed_seconds": round(elapsed, 3),
            "tool_call_count": sum("tool" in event.get("action", {}) for event in actions),
            "invalid_action_count": invalid_action_count,
            "parser_recovery_count": len(parser_recoveries),
            "repeated_action_count": len(repeated_actions),
            "repeated_action_stop_count": sum(
                event.get("stopped") is True for event in repeated_actions
            ),
            "trace": trace,
            "console": console.getvalue(),
        }


def main() -> None:
    args = build_parser().parse_args()
    if args.cases_per_family < 1 or args.max_steps < 1:
        raise SystemExit("--cases-per-family and --max-steps must be positive")
    test_command = parse_test_command(args.test_command)
    rng = random.Random(args.seed)
    episodes: list[dict[str, Any]] = []
    for family in TASKS:
        for index in range(args.cases_per_family):
            task, tests = make_case(
                family,
                1000 + index,
                rng,
                task_templates=(
                    EVAL_TEMPLATES[family]
                    if args.prompt_set == "heldout"
                    else TASKS[family]["templates"]
                ),
                include_example_for_generic=args.prompt_set == "train",
            )
            episodes.append(
                evaluate_case(family, index, task, tests, args, test_command)
            )
            print(f"evaluated workspace {family} ({index + 1}/{args.cases_per_family})")

    generator_path = Path(args.generator)
    metadata = {
        "type": "run_metadata",
        "seed": args.seed,
        "device": args.device,
        "backend": args.backend,
        "prompt_set": args.prompt_set,
        "template_version": (
            "heldout-v1" if args.prompt_set == "heldout" else "train-v2"
        ),
        "selected_device": next(
            (
                line.split("=", 1)[1]
                for episode in episodes
                for line in episode["console"].splitlines()
                if line.startswith("vulkan_device=")
            ),
            None,
        ),
        "tokenizer_sha256": (
            sha256(Path(args.tokenizer)) if args.backend == "ncm" else None
        ),
        "generator_sha256": sha256(generator_path),
        "test_command": test_command,
        "cases_per_family": args.cases_per_family,
        "episodes": len(episodes),
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata, ensure_ascii=False) + "\n")
        for episode in episodes:
            stream.write(json.dumps(episode, ensure_ascii=False) + "\n")
    successes = sum(episode["task_success"] for episode in episodes)
    invalid = sum(episode["invalid_action_count"] for episode in episodes)
    decisions = sum(episode["decision_count"] for episode in episodes)
    repeated = sum(episode["repeated_action_count"] for episode in episodes)
    parser_recoveries = sum(
        episode["parser_recovery_count"] for episode in episodes
    )
    model_evaluations = sum(episode["model_evaluations"] for episode in episodes)
    print(
        json.dumps(
            {
                "episodes": len(episodes),
                "task_successes": successes,
                "invalid_actions": invalid,
                "decisions": decisions,
                "model_evaluations": model_evaluations,
                "mean_model_evaluations_per_decision": round(
                    model_evaluations / max(1, decisions), 3
                ),
                "elapsed_seconds": round(
                    sum(episode["elapsed_seconds"] for episode in episodes), 3
                ),
                "repeated_actions": repeated,
                "parser_recoveries": parser_recoveries,
                "raw_valid_action_rate": round(
                    max(0, decisions - invalid - parser_recoveries)
                    / max(1, decisions),
                    4,
                ),
                "output": str(output_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
