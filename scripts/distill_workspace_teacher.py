from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ncm_lab.agent_tools import (
    compact_json,
    execute_tool,
    format_agent_prompt,
    parse_action,
)
from ncm_lab.workspace import Workspace
from prepare_workspace_pairs import TASKS, TEST_COMMAND, make_case

SYSTEM_PROMPT = """You are a careful coding agent repairing a small Python project.
The user message contains the current task, available tools, and tool history.
Choose one next action at a time. Return exactly one JSON object and no prose:
{"tool":"name","args":{...}} or {"final":"..."}.
Use only the listed tools and relative workspace paths. Edit app.py only; never
change tests. Inspect the project, fix the requested behavior, and run the
configured tests after your final edit. Finish only after those tests pass.
For these small repairs, be economical: if the task names app.py, read it
directly instead of listing files. Implement the general behavior; do not
hardcode the example inputs or add input-specific special cases. Make one
focused write, then run_tests before any further write or final answer. You may
read the changed file or inspect its diff once before testing if needed. If
tests fail, use the failure output to repair and rerun. Do not rewrite unchanged
content. After a write and one inspection, the next action must be run_tests.
If the tool reports that an action was blocked by this rule, run_tests next.
Once tests pass, give the final answer.
Do not include analysis or a <think> block in the response."""

TEACHER_TEMPLATES = {
    "add": [
        "Repair the faulty add implementation in app.py so it returns the arithmetic sum for integer inputs. Run the project tests.",
        "The add function in app.py subtracts instead of adding. Correct its general behavior and verify the configured tests.",
    ],
    "reverse": [
        "Repair reverse_text in app.py so it returns the input string in reverse order. Run the project tests.",
        "The reverse_text function should reverse any input string. Correct it and verify the configured tests.",
    ],
    "uppercase": [
        "Repair normalize in app.py so it returns uppercase text. Run the project tests.",
        "Correct normalize to uppercase its string input and verify the configured tests.",
    ],
    "is_even": [
        "Repair is_even in app.py so it classifies integer inputs as even or odd. Run the project tests.",
        "Correct the parity behavior for general positive and negative integer inputs; verify the configured tests.",
    ],
}


class InvalidTeacherAction(RuntimeError):
    def __init__(self, completion_tokens: int) -> None:
        super().__init__("teacher response did not contain a valid action")
        self.completion_tokens = completion_tokens


def api_endpoint(base_url: str) -> str:
    base = base_url.rstrip("/")
    return base + "/chat/completions" if base.endswith("/v1") else base + "/v1/chat/completions"


def ask_teacher(
    endpoint: str,
    model: str,
    prompt: str,
    seed: int,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], int]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "seed": seed,
    }
    if args.json_mode:
        payload["response_format"] = {"type": "json_object"}
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            result = json.loads(response.read())
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"teacher API returned HTTP {error.code}") from None
    except (urllib.error.URLError, TimeoutError) as error:
        raise RuntimeError(f"teacher API request failed: {error.__class__.__name__}") from None

    choices = result.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError("teacher API response has no choice")
    message = choices[0].get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise RuntimeError("teacher response content is not text")

    # Keep only the action. Reasoning tokens and raw model text never enter data or logs.
    visible = re.sub(
        r"<(think|analysis)>.*?</\1>", "", content, flags=re.IGNORECASE | re.DOTALL
    )
    visible = re.sub(
        r"<(think|analysis)>.*\Z", "", visible, flags=re.IGNORECASE | re.DOTALL
    )
    usage = result.get("usage", {})
    completion_tokens = usage.get("completion_tokens", 0) if isinstance(usage, dict) else 0
    completion_tokens = completion_tokens if isinstance(completion_tokens, int) else 0
    try:
        action = parse_action(visible.strip(), workspace_tools=True)
    except ValueError as error:
        raise InvalidTeacherAction(completion_tokens) from error
    return action, completion_tokens


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def post_write_action_allowed(action_type: str, inspection_used: bool) -> bool:
    return action_type == "run_tests" or (
        action_type in {"read_file", "inspect_diff"} and not inspection_used
    )


def post_write_guard_observation(action_type: str) -> dict[str, Any]:
    return {
        "blocked": True,
        "attempted_action": action_type,
        "error": "tests_required_after_write",
        "required_action": {"tool": "run_tests", "args": {}},
        "message": (
            "Do not inspect or edit again before testing. Return the required "
            "run_tests action now, then use its result."
        ),
    }


def blocked_action_recovery_entries(action_type: str) -> list[dict[str, str]]:
    return [
        {"role": "assistant", "content": f"[blocked action: {action_type}]"},
        {
            "role": "tool:policy_guard",
            "content": compact_json(post_write_guard_observation(action_type)),
        },
    ]


def invalid_action_recovery_entries() -> list[dict[str, str]]:
    return [
        {"role": "assistant", "content": "[invalid action omitted]"},
        {
            "role": "tool:runtime",
            "content": compact_json(
                {
                    "error": "invalid_action",
                    "message": "Return one JSON tool action or final answer.",
                }
            ),
        },
    ]


def action_rejection_reason(
    action_type: str,
    completion: str,
    previous_action: str | None,
    write_needs_test: bool,
    inspection_used: bool,
) -> str | None:
    if write_needs_test and not post_write_action_allowed(
        action_type, inspection_used
    ):
        return "post_write_guard"
    if completion == previous_action:
        return "repeated_action"
    return None


def run_episode(
    family: str,
    index: int,
    task: str,
    tests: str,
    args: argparse.Namespace,
    endpoint: str,
) -> tuple[list[dict[str, str]] | None, dict[str, Any]]:
    group = f"teacher:seed{args.seed}:{family}:case{index:04d}"
    history: list[dict[str, str]] = []
    rows: list[dict[str, str]] = []
    action_types: list[str] = []
    blocked_action_types: list[str] = []
    invalid_actions = 0
    started = time.perf_counter()
    completion_tokens = 0
    last_run_succeeded = False
    last_check_kind: str | None = None
    previous_action: str | None = None
    write_needs_test = False
    post_write_inspection_used = False

    with tempfile.TemporaryDirectory(prefix="ncm-teacher-") as directory:
        root = Path(directory)
        (root / "app.py").write_text(TASKS[family]["wrong"], encoding="utf-8")
        (root / "test_app.py").write_text(tests, encoding="utf-8")
        original_tests_hash = sha256_bytes((root / "test_app.py").read_bytes())
        environment = {
            "workdir": root,
            "workspace": Workspace(root),
            "workspace_tools": True,
            "test_command": TEST_COMMAND,
        }

        for step in range(args.max_steps):
            prompt = format_agent_prompt(
                task, history, args.prefix_bytes, workspace_tools=True
            )
            if len(prompt.encode("utf-8")) > args.prefix_bytes:
                return None, {"group": group, "status": "rejected", "reason": "prompt_too_long"}
            if history and "\nHISTORY:none\nNEXT:" in prompt:
                return None, {"group": group, "status": "rejected", "reason": "history_dropped"}
            try:
                action, used_tokens = ask_teacher(
                    endpoint,
                    args.model,
                    prompt,
                    args.seed + index * args.max_steps + step,
                    args,
                )
            except InvalidTeacherAction as error:
                completion_tokens += error.completion_tokens
                invalid_actions += 1
                history.extend(invalid_action_recovery_entries())
                if invalid_actions >= 3:
                    return None, {
                        "group": group,
                        "status": "rejected",
                        "reason": "invalid_action_recovery_limit",
                        "steps": step + 1,
                        "action_types": action_types,
                        "blocked_action_types": blocked_action_types,
                        "invalid_actions": invalid_actions,
                        "completion_tokens": completion_tokens,
                        "elapsed_seconds": round(time.perf_counter() - started, 3),
                    }
                continue
            except RuntimeError as error:
                return None, {
                    "group": group,
                    "status": "rejected",
                    "reason": str(error),
                    "steps": step,
                    "action_types": action_types,
                    "completion_tokens": completion_tokens,
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                }
            completion_tokens += used_tokens
            completion = compact_json(action)
            action_type = action.get("tool", "final")
            if len(completion.encode("utf-8")) + 1 > args.seq_len:
                return None, {
                    "group": group,
                    "status": "rejected",
                    "reason": "action_too_long",
                    "steps": step + 1,
                    "action_types": action_types + [action_type],
                }
            rejection_reason = action_rejection_reason(
                action_type,
                completion,
                previous_action,
                write_needs_test,
                post_write_inspection_used,
            )
            if rejection_reason == "repeated_action":
                return None, {
                    "group": group,
                    "status": "rejected",
                    "reason": "repeated_action",
                    "steps": step + 1,
                    "action_types": action_types + [action_type],
                    "completion_tokens": completion_tokens,
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                }
            if rejection_reason == "post_write_guard":
                blocked_action_types.append(action_type)
                previous_action = completion
                history.extend(blocked_action_recovery_entries(action_type))
                if len(blocked_action_types) >= 3:
                    return None, {
                        "group": group,
                        "status": "rejected",
                        "reason": "write_guard_recovery_limit",
                        "steps": step + 1,
                        "action_types": action_types,
                        "blocked_action_types": blocked_action_types,
                        "invalid_actions": invalid_actions,
                        "completion_tokens": completion_tokens,
                        "elapsed_seconds": round(time.perf_counter() - started, 3),
                    }
                continue
            previous_action = completion
            action_types.append(action_type)
            rows.append(
                {
                    "prompt": prompt,
                    "completion": completion,
                    "group": group,
                    "task_family": family,
                    "source": "qwen_teacher_verified",
                    "teacher_model": args.model,
                }
            )

            if "final" in action:
                if last_run_succeeded and last_check_kind == "tests":
                    return rows, {
                        "group": group,
                        "status": "accepted",
                        "steps": step + 1,
                        "action_types": action_types,
                        "blocked_action_types": blocked_action_types,
                        "invalid_actions": invalid_actions,
                        "completion_tokens": completion_tokens,
                        "elapsed_seconds": round(time.perf_counter() - started, 3),
                    }
                return None, {
                    "group": group,
                    "status": "rejected",
                    "reason": "final_before_passing_tests",
                    "steps": step + 1,
                    "action_types": action_types,
                    "completion_tokens": completion_tokens,
                    "elapsed_seconds": round(time.perf_counter() - started, 3),
                }

            name = action["tool"]
            if name == "write_file" and action["args"]["path"] != "app.py":
                return None, {
                    "group": group,
                    "status": "rejected",
                    "reason": "write_outside_app_py",
                    "steps": step + 1,
                    "action_types": action_types,
                }
            result = execute_tool(name, action["args"], environment)
            if name == "write_file":
                last_run_succeeded = False
                last_check_kind = None
                write_needs_test = True
                post_write_inspection_used = False
            elif name == "run_tests":
                write_needs_test = False
                post_write_inspection_used = False
                last_run_succeeded = result.get("exit_code") == 0
                last_check_kind = "tests" if last_run_succeeded else None
            elif write_needs_test and name in {"read_file", "inspect_diff"}:
                post_write_inspection_used = True
            elif name == "inspect_diff":
                # The runtime accepts a final answer after a passing test run and diff inspection.
                pass
            if sha256_bytes((root / "test_app.py").read_bytes()) != original_tests_hash:
                return None, {
                    "group": group,
                    "status": "rejected",
                    "reason": "tests_changed",
                    "steps": step + 1,
                    "action_types": action_types,
                }
            history.extend(
                [
                    {"role": "assistant", "content": completion},
                    {"role": f"tool:{name}", "content": compact_json(result)},
                ]
            )

    return None, {
        "group": group,
        "status": "rejected",
        "reason": "step_limit",
        "steps": args.max_steps,
        "action_types": action_types,
        "blocked_action_types": blocked_action_types,
        "invalid_actions": invalid_actions,
        "completion_tokens": completion_tokens,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect verified workspace-action traces from a local OpenAI-compatible teacher."
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen-teacher")
    parser.add_argument("--output", default="data/agent_workspace_teacher_pairs_v1.jsonl")
    parser.add_argument("--groups-per-family", type=int, default=8)
    parser.add_argument(
        "--families",
        default="",
        help="Comma-separated task families; defaults to all supported families.",
    )
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--prefix-bytes", type=int, default=510)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json-mode", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if min(args.groups_per_family, args.max_steps, args.max_tokens) < 1:
        raise SystemExit("groups, steps, and max tokens must be positive")
    if args.prefix_bytes < 128 or args.seq_len < 64 or args.timeout <= 0:
        raise SystemExit("prefix, sequence, or timeout is too small")
    if args.temperature < 0:
        raise SystemExit("temperature must be nonnegative")
    selected_families = [
        family.strip() for family in args.families.split(",") if family.strip()
    ] or list(TASKS)
    if len(set(selected_families)) != len(selected_families):
        raise SystemExit("task families must not be repeated")
    unknown_families = [family for family in selected_families if family not in TASKS]
    if unknown_families:
        raise SystemExit(f"unknown task families: {', '.join(unknown_families)}")

    output = Path(args.output)
    metadata_path = output.with_suffix(".meta.json")
    if output.exists() and output.stat().st_size:
        raise SystemExit(f"refusing to overwrite non-empty output: {output}")
    if metadata_path.exists() and metadata_path.stat().st_size:
        raise SystemExit(f"refusing to overwrite existing metadata: {metadata_path}")
    output.parent.mkdir(parents=True, exist_ok=True)
    endpoint = api_endpoint(args.base_url)
    rng = random.Random(args.seed)
    prompt_targets: dict[str, str] = {}
    episode_reports: list[dict[str, Any]] = []
    accepted = rejected = rows_written = 0
    output.parent.mkdir(parents=True, exist_ok=True); output.write_text("", encoding="utf-8")

    for family_index, family in enumerate(selected_families):
        for index in range(args.groups_per_family):
            case_index = family_index * args.groups_per_family + index
            task, tests = make_case(
                family,
                1000 + case_index,
                rng,
                task_templates=TEACHER_TEMPLATES[family],
                include_example_for_generic=True,
            )
            rows, report = run_episode(
                family, case_index, task, tests, args, endpoint
            )
            if rows is not None:
                unique_rows: list[dict[str, str]] = []
                local_targets: dict[str, str] = {}
                conflict = False
                for row in rows:
                    prompt = row["prompt"]
                    completion = row["completion"]
                    previous = prompt_targets.get(prompt, local_targets.get(prompt))
                    if previous is not None and previous != completion:
                        conflict = True
                        break
                    if previous is None:
                        local_targets[prompt] = completion
                        unique_rows.append(row)
                if conflict:
                    report = {**report, "status": "rejected", "reason": "conflicting_prompt_label"}
                    rows = None
                else:
                    prompt_targets.update(local_targets)
                    with output.open("a", encoding="utf-8") as stream:
                        for row in unique_rows:
                            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                        stream.flush()
                    accepted += 1
                    rows_written += len(unique_rows)
            if rows is None:
                rejected += 1
            episode_reports.append(report)
            print(
                json.dumps(
                    {
                        "group": report["group"],
                        "status": report["status"],
                        "reason": report.get("reason"),
                        "rows": len(rows) if rows is not None else 0,
                        "action_types": report.get("action_types", []),
                        "elapsed_seconds": report.get("elapsed_seconds"),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )

    metadata = {
        "teacher_model": args.model,
        "endpoint": endpoint,
        "seed": args.seed,
        "groups_per_family": args.groups_per_family,
        "families": selected_families,
        "max_steps": args.max_steps,
        "prefix_bytes": args.prefix_bytes,
        "seq_len": args.seq_len,
        "temperature": args.temperature,
        "json_mode": args.json_mode,
        "accepted_episodes": accepted,
        "rejected_episodes": rejected,
        "rows": rows_written,
        "unique_prompts": len(prompt_targets),
        "episodes": episode_reports,
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: metadata[key] for key in (
        "accepted_episodes", "rejected_episodes", "rows", "unique_prompts"
    )}))


if __name__ == "__main__":
    main()
