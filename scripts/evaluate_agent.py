from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import random
import resource
import re
import time
from pathlib import Path
from typing import Any

from ncm_lab.agent import run_agent
from prepare_agent_pairs import REPAIR_FAULTS, TASKS, make_case


PARAPHRASES = {
    "count_lines": "How many lines in this input contain non-whitespace text? Print the count.",
    "sum_numbers": "What do all the supplied integers add up to? Print the result.",
    "count_words": "Read this text with Python and report how many words it contains.",
    "sort_numbers": "Output these numbers from lowest to highest, each on a new line.",
    "reverse_lines": "Print the input lines in the same order, but spell each line backwards.",
    "mean_numbers": "Calculate the average value of the numbers I provide and print it.",
    "csv_total": "In the CSV input, total the values in the column headed amount.",
    "json_max": "From the supplied JSON, output the highest number in the scores array.",
    "unique_sorted": "Print the distinct input integers in increasing order, one per line.",
}

USER_REGRESSION = "Write a Python script that counts words in stdin."


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure end-to-end NCM Python-agent task success."
    )
    parser.add_argument("--tokenizer", default="artifacts/agent/tokenizer.pt")
    parser.add_argument("--generator", default="artifacts/agent/generator.pt")
    parser.add_argument(
        "--backend",
        choices=("ncm", "ar"),
        default="ncm",
        help="Select the NCM or byte autoregressive checkpoint format.",
    )
    parser.add_argument("--data", default="data/agent_pairs.jsonl")
    parser.add_argument("--manifest", default="data/agent_eval_manifest.jsonl")
    parser.add_argument("--output", default="artifacts/eval/rollouts.jsonl")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--action-format", choices=("json", "lines_v1"), default="json"
    )
    parser.add_argument(
        "--state-format", choices=("legacy", "state_v1"), default="legacy"
    )
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--cases-per-family", type=int, default=1)
    parser.add_argument(
        "--repair-variants",
        type=int,
        default=1,
        help="Number of repair fault types to include for each input.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--families", nargs="+", choices=sorted(TASKS))
    parser.add_argument(
        "--skip-repairs",
        action="store_true",
        help="Do not run the faulty-script repair episode for each family.",
    )
    return parser


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def known_inputs(path: Path) -> dict[str, set[str]]:
    known: dict[str, set[str]] = {}
    if not path.is_file():
        return known
    pattern = re.compile(r"SAMPLE_STDIN:(.*?)(?:\nHISTORY:|$)", re.DOTALL)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            match = pattern.search(row.get("prompt", ""))
            if match:
                try:
                    value = json.loads(match.group(1).strip())
                except json.JSONDecodeError:
                    continue
                group = row.get("group", "")
                family = group.split(":", 1)[0] if isinstance(group, str) else ""
                if isinstance(value, str):
                    known.setdefault(family, set()).add(value)
    return known


def build_manifest(
    families: list[str],
    cases_per_family: int,
    seed: int,
    known: dict[str, set[str]],
    include_repairs: bool,
    repair_variants: int,
) -> list[dict[str, Any]]:
    manifest: list[dict[str, Any]] = []
    for family_index, family in enumerate(families):
        cases = unseen_cases(
            family,
            cases_per_family,
            seed + family_index * 1009,
            known.setdefault(family, set()),
        )
        for stdin in cases:
            expected = expected_stdout(family, stdin)
            for variant, task in prompt_variants(family):
                manifest.append(
                    {
                        "family": family,
                        "variant": variant,
                        "task": task,
                        "stdin": stdin,
                        "expected_stdout": expected,
                        "initial_script": "",
                    }
                )
            if include_repairs:
                for fault_type, faulty_script in REPAIR_FAULTS[family][
                    :repair_variants
                ]:
                    manifest.append(
                        {
                            "family": family,
                            "variant": f"repair_{fault_type}",
                            "task": TASKS[family][0],
                            "stdin": stdin,
                            "expected_stdout": expected,
                            "initial_script": faulty_script,
                        }
                    )
    return manifest


def load_or_create_manifest(
    path: Path,
    families: list[str],
    args: argparse.Namespace,
    known: dict[str, set[str]],
) -> list[dict[str, Any]]:
    training_inputs = {family: set(values) for family, values in known.items()}
    if path.is_file():
        rows: list[dict[str, Any]] = []
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid evaluation manifest row {line_number}: {error}"
                    ) from error
                if row.get("type") != "manifest_metadata":
                    rows.append(row)
        rows = [row for row in rows if row.get("family") in families]
        if args.skip_repairs:
            rows = [
                row
                for row in rows
                if not str(row.get("variant", "")).startswith("repair")
            ]
    else:
        used_inputs = {family: set(values) for family, values in training_inputs.items()}
        rows = build_manifest(
            families,
            args.cases_per_family,
            args.seed,
            used_inputs,
            include_repairs=not args.skip_repairs,
            repair_variants=args.repair_variants,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "type": "manifest_metadata",
            "seed": args.seed,
            "cases_per_family": args.cases_per_family,
            "families": families,
            "includes_repairs": not args.skip_repairs,
            "repair_variants": args.repair_variants,
        }
        with path.open("w", encoding="utf-8") as stream:
            stream.write(json.dumps(metadata, ensure_ascii=False) + "\n")
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    for row in rows:
        family = row.get("family")
        stdin = row.get("stdin")
        if family not in TASKS or not isinstance(stdin, str):
            raise ValueError(f"Invalid evaluation case in {path}: {row}")
        if stdin in training_inputs.get(family, set()):
            raise ValueError(
                f"Evaluation input for {family} appears in training data. "
                "Regenerate the corpus with --exclude-manifest pointing to "
                f"{path}, or choose a new manifest."
            )
        if row.get("expected_stdout") != expected_stdout(family, stdin):
            raise ValueError(f"Incorrect oracle output in evaluation manifest: {row}")
        verification_cases = row.get("verification_cases", [])
        if (
            not isinstance(verification_cases, list)
            or len(verification_cases) > 8
        ):
            raise ValueError(f"Invalid hidden verification cases in {path}: {row}")
        for hidden_case in verification_cases:
            if (
                not isinstance(hidden_case, dict)
                or set(hidden_case) != {"stdin", "expected_stdout"}
                or not isinstance(hidden_case["stdin"], str)
                or not isinstance(hidden_case["expected_stdout"], str)
            ):
                raise ValueError(f"Invalid hidden verification case in {path}: {row}")
            hidden_stdin = hidden_case["stdin"]
            if len(hidden_stdin.encode("utf-8")) > 4096:
                raise ValueError(f"Hidden input is too large in {path}: {row}")
            if len(hidden_case["expected_stdout"].encode("utf-8")) > 80:
                raise ValueError(f"Hidden oracle output is too large in {path}: {row}")
            if hidden_stdin == stdin or hidden_stdin in training_inputs.get(
                family, set()
            ):
                raise ValueError(f"Hidden input is not independent in {path}: {row}")
            if hidden_case["expected_stdout"] != expected_stdout(family, hidden_stdin):
                raise ValueError(f"Incorrect hidden oracle output in {path}: {row}")
    return rows


def unseen_cases(
    family: str,
    count: int,
    seed: int,
    already_seen: set[str],
) -> list[str]:
    rng = random.Random(seed)
    result: list[str] = []
    for case_index in range(100_000):
        stdin, _ = make_case(family, case_index, rng)
        if stdin in already_seen:
            continue
        already_seen.add(stdin)
        result.append(stdin)
        if len(result) == count:
            return result
    raise RuntimeError(
        f"Could not generate {count} unseen inputs for {family}; "
        "increase the task's input variety."
    )


def expected_stdout(family: str, stdin: str) -> str:
    if family == "count_lines":
        value = sum(bool(line.strip()) for line in stdin.splitlines())
        return f"{value}\n"
    if family == "sum_numbers":
        return f"{sum(map(int, stdin.split()))}\n"
    if family == "count_words":
        return f"{len(stdin.split())}\n"
    if family == "sort_numbers":
        values = sorted(map(int, stdin.split()))
        return "".join(f"{value}\n" for value in values)
    if family == "reverse_lines":
        return "".join(f"{line[::-1]}\n" for line in stdin.splitlines())
    if family == "mean_numbers":
        values = list(map(float, stdin.split()))
        return f"{sum(values) / len(values)}\n"
    if family == "csv_total":
        rows = csv.reader(io.StringIO(stdin))
        next(rows, None)
        return f"{sum(int(row[1]) for row in rows)}\n"
    if family == "json_max":
        values = json.loads(stdin)["scores"]
        return f"{max(values)}\n"
    if family == "unique_sorted":
        values = sorted(set(map(int, stdin.split())))
        return "".join(f"{value}\n" for value in values)
    raise ValueError(f"Unknown task family: {family}")


def prompt_variants(family: str) -> list[tuple[str, str]]:
    variants = [("training_template", TASKS[family][0])]
    if family == "count_words":
        variants.append(("user_regression", USER_REGRESSION))
    variants.append(("paraphrase", PARAPHRASES[family]))
    return variants


def evaluate_episode(
    *,
    family: str,
    variant: str,
    task: str,
    stdin: str,
    expected: str,
    args: argparse.Namespace,
    initial_script: str = "",
    verification_cases: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    from argparse import Namespace

    trace: list[dict[str, Any]] = []
    agent_args = Namespace(
        tokenizer=args.tokenizer,
        generator=args.generator,
        task=task,
        stdin=stdin,
        expected_stdout=expected,
        verification_cases=verification_cases or [],
        initial_script=initial_script,
        device=args.device,
        backend=getattr(args, "backend", "ncm"),
        action_format=getattr(args, "action_format", "json"),
        state_format=getattr(args, "state_format", "legacy"),
        max_steps=args.max_steps,
        temperature=0.0,
        top_k=16,
    )
    output = io.StringIO()
    started = time.perf_counter()
    runtime_error: str | None = None
    try:
        with contextlib.redirect_stdout(output):
            final = run_agent(agent_args, trace=trace)
    except Exception as error:  # Keep other task-family results if one episode crashes.
        final = None
        runtime_error = f"{type(error).__name__}: {error}"
    elapsed = time.perf_counter() - started

    run_observations = [
        event
        for event in trace
        if event.get("type") == "observation" and event.get("tool") == "run_script"
    ]
    last_run = run_observations[-1] if run_observations else None
    result = last_run.get("result", {}) if last_run else {}
    stdout = result.get("stdout") if isinstance(result, dict) else None
    exit_code = result.get("exit_code") if isinstance(result, dict) else None
    exact = exit_code == 0 and stdout == expected
    hidden_case_count = len(verification_cases or [])
    hidden_verification = (
        result.get("verification") if isinstance(result, dict) else None
    )
    hidden_test_passed: bool | None = None
    hidden_test_cases_checked = 0
    if hidden_case_count and isinstance(hidden_verification, dict):
        hidden_test_passed = hidden_verification.get("passed") is True
        hidden_test_cases_checked = int(hidden_verification.get("case_count", 0))
    actions = [event for event in trace if event.get("type") == "action"]
    invalid_actions = [event for event in trace if event.get("type") == "invalid_action"]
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
    final_accepted = any(
        event.get("type") == "final" and event.get("accepted") is True
        for event in trace
    )
    rejected_false_final_attempts = sum(
        event.get("type") == "final_rejected"
        and event.get("reason")
        in {"expected_output_mismatch", "hidden_test_mismatch"}
        for event in trace
    )
    verification_failures = sum(
        event.get("type") == "verification_failure" for event in trace
    )
    model_evaluations = sum(
        event.get("model_evaluations", 0)
        for event in [*actions, *invalid_actions, *repeated_actions]
    )
    return {
        "family": family,
        "variant": variant,
        "repair": bool(initial_script),
        "task": task,
        "stdin": stdin,
        "expected_stdout": expected,
        "actual_stdout": stdout,
        "last_exit_code": exit_code,
        "exact_output": exact,
        "hidden_test_case_count": hidden_case_count,
        "hidden_test_cases_checked": hidden_test_cases_checked,
        "hidden_test_passed": hidden_test_passed,
        "final_accepted": final_accepted,
        "rejected_false_final_attempts": rejected_false_final_attempts,
        "verification_failures": verification_failures,
        "task_success": exact
        and final_accepted
        and (not hidden_case_count or hidden_test_passed is True),
        "decision_count": len(actions) + len(invalid_actions) + len(repeated_actions),
        "model_evaluations": model_evaluations,
        "tool_call_count": sum("tool" in event.get("action", {}) for event in actions),
        "invalid_action_count": invalid_action_count,
        "parser_recovery_count": len(parser_recoveries),
        "repeated_action_count": len(repeated_actions),
        "repeated_action_stop_count": sum(
            event.get("stopped") is True for event in repeated_actions
        ),
        "elapsed_seconds": round(elapsed, 3),
        "final_text": final,
        "runtime_error": runtime_error,
        "trace": trace,
        "console": output.getvalue(),
    }


def main() -> None:
    args = build_parser().parse_args()
    if args.cases_per_family < 1:
        raise SystemExit("--cases-per-family must be positive")
    if args.repair_variants < 1:
        raise SystemExit("--repair-variants must be positive")
    if args.max_steps < 1:
        raise SystemExit("--max-steps must be positive")

    families = args.families or list(TASKS)
    if any(args.repair_variants > len(REPAIR_FAULTS[family]) for family in families):
        raise SystemExit("--repair-variants exceeds available faults for a task family")
    seen = known_inputs(Path(args.data))
    manifest_path = Path(args.manifest)
    manifest = load_or_create_manifest(manifest_path, families, args, seen)
    episodes: list[dict[str, Any]] = []
    for index, case in enumerate(manifest, start=1):
        episodes.append(
            evaluate_episode(
                family=case["family"],
                variant=case["variant"],
                task=case["task"],
                stdin=case["stdin"],
                expected=case["expected_stdout"],
                args=args,
                initial_script=case.get("initial_script", ""),
                verification_cases=case.get("verification_cases", []),
            )
        )
        print(f"evaluated {case['family']} {case['variant']} ({index}/{len(manifest)})")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "type": "run_metadata",
        "seed": args.seed,
        "device": args.device,
        "action_format": args.action_format,
        "state_format": args.state_format,
        "backend": args.backend,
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
            file_sha256(Path(args.tokenizer)) if args.backend == "ncm" else None
        ),
        "generator_sha256": file_sha256(Path(args.generator)),
        "data_path": str(Path(args.data)),
        "data_sha256": file_sha256(Path(args.data)) if Path(args.data).is_file() else None,
        "manifest_path": str(manifest_path),
        "manifest_sha256": file_sha256(manifest_path),
        "episodes": len(episodes),
        "peak_host_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    with output_path.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps(metadata, ensure_ascii=False) + "\n")
        for episode in episodes:
            stream.write(json.dumps(episode, ensure_ascii=False) + "\n")

    model_outputs = sum(item["decision_count"] for item in episodes)
    model_evaluations = sum(item["model_evaluations"] for item in episodes)
    invalid_actions = sum(item["invalid_action_count"] for item in episodes)
    parser_recoveries = sum(item["parser_recovery_count"] for item in episodes)
    repeated_action_count = sum(item["repeated_action_count"] for item in episodes)
    repeated_action_stop_count = sum(
        item["repeated_action_stop_count"] for item in episodes
    )
    per_family: dict[str, dict[str, int]] = {}
    for episode in episodes:
        row = per_family.setdefault(
            episode["family"], {"episodes": 0, "successes": 0, "repairs": 0}
        )
        row["episodes"] += 1
        row["successes"] += int(episode["task_success"])
        row["repairs"] += int(episode["repair"] and episode["task_success"])
    summary = {
        "episodes": len(episodes),
        "peak_host_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "exact_output_successes": sum(item["exact_output"] for item in episodes),
        "task_successes": sum(item["task_success"] for item in episodes),
        "finals_accepted": sum(item["final_accepted"] for item in episodes),
        "false_finals": sum(
            item["final_accepted"] and not item["exact_output"] for item in episodes
        ),
        "rejected_false_final_attempts": sum(
            item["rejected_false_final_attempts"] for item in episodes
        ),
        "verification_failures": sum(
            item["verification_failures"] for item in episodes
        ),
        "hidden_test_episodes": sum(
            item["hidden_test_case_count"] > 0 for item in episodes
        ),
        "hidden_test_episodes_checked": sum(
            item["hidden_test_cases_checked"] > 0 for item in episodes
        ),
        "hidden_test_passes": sum(
            item["hidden_test_passed"] is True for item in episodes
        ),
        "hidden_test_failures": sum(
            item["hidden_test_passed"] is False for item in episodes
        ),
        "hidden_test_unchecked": sum(
            item["hidden_test_case_count"] > 0
            and item["hidden_test_passed"] is None
            for item in episodes
        ),
        "hidden_test_cases_checked": sum(
            item["hidden_test_cases_checked"] for item in episodes
        ),
        "model_outputs": model_outputs,
        "model_evaluations": model_evaluations,
        "mean_model_evaluations_per_output": round(
            model_evaluations / max(1, model_outputs), 3
        ),
        "raw_valid_action_rate": round(
            max(0, model_outputs - invalid_actions - parser_recoveries)
            / max(1, model_outputs),
            4,
        ),
        "invalid_actions": invalid_actions,
        "parser_recoveries": parser_recoveries,
        "repeated_action_count": repeated_action_count,
        "repeated_action_stop_count": repeated_action_stop_count,
        "episodes_with_repeated_actions": sum(
            item["repeated_action_count"] > 0 for item in episodes
        ),
        "repair_episodes": sum(item["repair"] for item in episodes),
        "per_family": per_family,
        "output": str(output_path),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
