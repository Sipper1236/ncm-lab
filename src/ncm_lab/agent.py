from __future__ import annotations

import argparse
import json
import tempfile
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch

from ncm_lab.agent_tools import (
    compact_json,
    execute_tool,
    format_agent_prompt,
    parse_action,
    serialize_action,
)
from ncm_lab.ar_baseline import AutoregressiveByteGenerator
from ncm_lab.checkpoint import load_tokenizer
from ncm_lab.data import bytes_from_ids, decode_bytes, encode_prefix
from ncm_lab.model import NCMGenerator
from ncm_lab.train import choose_device
from ncm_lab.workspace import Workspace


def current_script_text(environment: dict[str, Any]) -> str | None:
    workspace = environment.get("workspace")
    if isinstance(workspace, Workspace):
        source = workspace.read_bytes("main.py")
        if not isinstance(source, bytes):
            return None
    else:
        script_path = environment["workdir"] / "main.py"
        if not script_path.is_file():
            return None
        try:
            source = script_path.read_bytes()
        except OSError:
            return None
    try:
        return source.decode("utf-8")
    except UnicodeDecodeError:
        return None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the NCM coding agent with isolated Python-script tools."
    )
    parser.add_argument("--tokenizer", default="artifacts/agent/tokenizer.pt")
    parser.add_argument("--generator", default="artifacts/agent/generator.pt")
    parser.add_argument(
        "--backend",
        choices=("ncm", "ar"),
        default="ncm",
        help="Use the selected NCM checkpoint or a byte autoregressive checkpoint.",
    )
    parser.add_argument("--task", required=True)
    parser.add_argument("--stdin", default="", help="sample input used by run_script()")
    parser.add_argument(
        "--expected-stdout",
        default=None,
        help="Optional expected output checked by the runtime and kept out of the prompt.",
    )
    parser.add_argument("--initial-script", default="", help="existing main.py source to debug")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--workspace",
        default="",
        help="Use this existing directory as the agent's bounded workspace.",
    )
    parser.add_argument(
        "--workspace-tools",
        action="store_true",
        help="Enable experimental list/read/write/diff/test tools for the workspace.",
    )
    parser.add_argument(
        "--test-command",
        default="",
        metavar="JSON_ARGV",
        help="Host-configured JSON argv for run_tests; never selected by the model.",
    )
    parser.add_argument(
        "--action-format", choices=("json", "lines_v1"), default="json"
    )
    parser.add_argument(
        "--state-format", choices=("legacy", "state_v1"), default="legacy"
    )
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=16)
    return parser


def run_agent(
    args: argparse.Namespace,
    trace: list[dict[str, Any]] | None = None,
) -> str | None:
    if len(args.stdin.encode("utf-8")) > 100:
        raise SystemExit("--stdin is limited to 100 UTF-8 bytes")
    if len(args.initial_script.encode("utf-8")) > 160:
        raise SystemExit("--initial-script is limited to 160 UTF-8 bytes")
    expected_stdout = getattr(args, "expected_stdout", None)
    if expected_stdout is not None and len(expected_stdout.encode("utf-8")) > 80:
        raise SystemExit("--expected-stdout is limited to 80 UTF-8 bytes")
    action_format = getattr(args, "action_format", "json")
    state_format = getattr(args, "state_format", "legacy")
    workspace_tools = getattr(args, "workspace_tools", False)
    test_command_value = getattr(args, "test_command", "")
    if isinstance(test_command_value, str):
        try:
            test_command = json.loads(test_command_value) if test_command_value else []
        except json.JSONDecodeError as error:
            raise SystemExit("--test-command must be a JSON argv array") from error
    else:
        test_command = test_command_value
    if not isinstance(test_command, list) or not all(
        isinstance(argument, str) for argument in test_command
    ):
        raise SystemExit("--test-command must be a JSON argv array of strings")
    if workspace_tools and action_format != "json":
        raise SystemExit("workspace tools require --action-format json")
    if workspace_tools and state_format != "legacy":
        raise SystemExit("workspace tools currently require --state-format legacy")
    if workspace_tools and not test_command:
        raise SystemExit("--workspace-tools requires a host --test-command")
    if not workspace_tools and test_command:
        raise SystemExit("--test-command requires --workspace-tools")
    workspace_argument = getattr(args, "workspace", "")
    backend = getattr(args, "backend", "ncm")
    if backend not in {"ncm", "ar"}:
        raise SystemExit("--backend must be ncm or ar")
    workspace_path = None
    if workspace_argument:
        workspace_path = Path(workspace_argument).expanduser().resolve(strict=True)
        if not workspace_path.is_dir():
            raise SystemExit("--workspace must name an existing directory")
    device = choose_device(args.device)
    if device.type == "vulkan":
        import torchvulkan

        print(f"vulkan_device={torchvulkan.get_device_name()}")
    payload = torch.load(args.generator, map_location=device, weights_only=True)
    if backend == "ncm":
        tokenizer, _ = load_tokenizer(args.tokenizer, device)
        generator = NCMGenerator(tokenizer, **payload["generator_config"])
    else:
        tokenizer = None
        generator = AutoregressiveByteGenerator(**payload["config"])
    generator.load_state_dict(payload["model"])
    generator.to(device)
    if tokenizer is not None:
        tokenizer.eval()
    generator.eval()

    history: list[dict[str, str]] = []
    last_run_succeeded = False
    last_run_result: dict[str, Any] | None = None
    last_check_kind: str | None = None
    last_decision_key: str | None = None
    consecutive_repeats = 0
    stopped_reason = "decision_budget_exhausted"
    verification_cases = getattr(args, "verification_cases", [])
    agent_state = {
        "script": "present" if args.initial_script else "absent",
        "last_run": "not_run",
        "verification": "not_checked",
        "changed_since_run": "unknown",
    }
    with ExitStack() as stack:
        if workspace_path is not None:
            workdir = workspace_path
        else:
            workdir = Path(
                stack.enter_context(tempfile.TemporaryDirectory(prefix="ncm-agent-"))
            )
        environment = {
            "workdir": workdir,
            "stdin": args.stdin,
            "expected_stdout": expected_stdout,
            "verification_cases": verification_cases,
            "verification_cache": {},
            "workspace_tools": workspace_tools,
            "test_command": test_command,
        }
        project_workspace = Workspace(workdir)
        task = args.task
        if args.initial_script:
            initial_write = project_workspace.write_file("main.py", args.initial_script)
            if initial_write.get("written") is not True:
                raise SystemExit("could not safely write --initial-script into workspace")
            task += "\nCURRENT_SCRIPT:" + json.dumps(
                args.initial_script, ensure_ascii=False
            )
            if workspace_tools:
                project_workspace = Workspace(workdir)
        environment["workspace"] = project_workspace
        if not workspace_tools:
            task += "\nSAMPLE_STDIN:" + json.dumps(args.stdin, ensure_ascii=False)
        initial_prompt = format_agent_prompt(
            task,
            history,
            max_bytes=generator.prefix_len - 2,
            action_format=action_format,
            state=agent_state if state_format == "state_v1" else None,
            workspace_tools=workspace_tools,
        )
        if f"TASK:{task}\nHISTORY:none\nNEXT:" not in initial_prompt:
            raise SystemExit("task context exceeds the model prompt window; shorten it")
        for index in range(args.max_steps):
            prompt = format_agent_prompt(
                task,
                history,
                max_bytes=generator.prefix_len - 2,
                action_format=action_format,
                state=agent_state if state_format == "state_v1" else None,
                workspace_tools=workspace_tools,
            )
            prefix = encode_prefix(prompt, generator.prefix_len).unsqueeze(0).to(device)
            with torch.no_grad():
                if backend == "ar":
                    generated, model_evaluations = generator.generate(
                        prefix,
                        max_new_tokens=generator.seq_len,
                        temperature=args.temperature,
                        top_k=args.top_k,
                    )
                    token_ids = generated[0].cpu().tolist()
                else:
                    codes = generator.generate_codes(
                        prefix,
                        temperature=args.temperature,
                        top_k=args.top_k,
                    )
                    token_ids = tokenizer.decode_codes(codes)[0].cpu().tolist()
                    model_evaluations = len(tokenizer.levels)

            action: dict[str, Any] | None = None
            parse_error: ValueError | None = None
            strict_utf8 = tokenizer is not None and tokenizer.lossless_final_level
            try:
                raw = decode_bytes(
                    token_ids,
                    errors="strict" if strict_utf8 else "replace",
                )
            except (UnicodeDecodeError, ValueError):
                raw_bytes = bytes_from_ids(token_ids)
                raw = f"<invalid_utf8:{raw_bytes.hex()}>"
                parse_error = ValueError("generated bytes are not valid UTF-8")
            if parse_error is None:
                try:
                    action = parse_action(raw, action_format, workspace_tools)
                except ValueError as error:
                    parse_error = error

            parser_recovered = (
                action is not None
                and raw.strip() != serialize_action(action, action_format)
            )
            decision_key = (
                f"action:{compact_json(action)}"
                if action is not None
                else f"invalid:{raw.strip()}"
            )
            if decision_key == last_decision_key:
                consecutive_repeats += 1
            else:
                last_decision_key = decision_key
                consecutive_repeats = 0

            if consecutive_repeats:
                stopped = consecutive_repeats >= 2
                repeat_event: dict[str, Any] = {
                    "step": index + 1,
                    "type": "repeated_action",
                    "raw": raw,
                    "action": action,
                    "parser_invalid": parse_error is not None,
                    "parser_recovered": parser_recovered,
                    "repeat_count": consecutive_repeats,
                    "model_evaluations": model_evaluations,
                }
                if stopped:
                    repeat_event["stopped"] = True
                    stopped_reason = "repeated_action"
                    print(
                        f"step {index + 1}: stopping after "
                        f"{consecutive_repeats + 1} identical outputs"
                    )
                else:
                    print(
                        f"step {index + 1}: repeated action blocked; "
                        "asking model to recover"
                    )
                if trace is not None:
                    trace.append(repeat_event)
                if stopped:
                    break
                if index + 1 >= args.max_steps:
                    print(
                        f"step {index + 1}: repeated action blocked; "
                        "decision budget exhausted"
                    )
                    break
                history.append({"role": "assistant", "content": raw[:48]})
                history.append(
                    {
                        "role": "tool:runtime",
                        "content": compact_json({"error": "repeated_action"}),
                    }
                )
                continue

            if parse_error is not None:
                error = parse_error
                print(f"step {index + 1}: invalid action: {error}")
                print(f"model output: {raw!r}")
                if trace is not None:
                    trace.append(
                        {
                            "step": index + 1,
                            "type": "invalid_action",
                            "raw": raw,
                            "error": str(error),
                            "model_evaluations": model_evaluations,
                        }
                    )
                history.append({"role": "assistant", "content": raw[:48]})
                history.append(
                    {
                        "role": "tool:runtime",
                        "content": compact_json({"error": "invalid_action"}),
                    }
                )
                continue

            assert action is not None
            print(f"step {index + 1} action: {compact_json(action)}")
            if trace is not None:
                trace.append(
                    {
                        "step": index + 1,
                        "type": "action",
                        "raw": raw,
                        "action": action,
                        "parser_recovered": parser_recovered,
                        "model_evaluations": model_evaluations,
                    }
                )
            if "final" in action:
                verification_passed = last_run_succeeded and (
                    not workspace_tools or last_check_kind == "tests"
                )
                if not verification_passed:
                    sample_mismatch = (
                        expected_stdout is not None
                        and last_run_result is not None
                        and last_run_result.get("exit_code") == 0
                        and last_run_result.get("stdout") != expected_stdout
                    )
                    verification = (
                        last_run_result.get("verification", {})
                        if last_run_result is not None
                        else {}
                    )
                    hidden_mismatch = verification.get("passed") is False
                    reason = "no_successful_current_script_run"
                    if workspace_tools:
                        reason = (
                            "tests_not_run"
                            if last_check_kind != "tests"
                            else "test_command_failed"
                        )
                    if sample_mismatch:
                        reason = "expected_output_mismatch"
                    elif hidden_mismatch:
                        reason = "hidden_test_mismatch"
                    rejection_message = (
                        "final rejected: workspace tests have not passed"
                        if workspace_tools
                        else "final rejected: current script has not passed available checks"
                    )
                    print(rejection_message)
                    if trace is not None:
                        trace.append(
                            {
                                "step": index + 1,
                                "type": "final_rejected",
                                "reason": reason,
                            }
                        )
                    history.append(
                        {"role": "assistant", "content": compact_json(action)}
                    )
                    history.append(
                        {
                            "role": "tool:runtime",
                            "content": compact_json({"error": reason}),
                        }
                    )
                    continue
                print(f"final: {action['final']}")
                if trace is not None:
                    trace.append(
                        {"step": index + 1, "type": "final", "accepted": True}
                    )
                return action["final"]

            result = execute_tool(action["tool"], action["args"], environment)
            print(f"step {index + 1} observation: {compact_json(result)}")
            if trace is not None:
                observation: dict[str, Any] = {
                    "step": index + 1,
                    "type": "observation",
                    "tool": action["tool"],
                    "result": result,
                }
                if action["tool"] == "run_script":
                    observation["script"] = current_script_text(environment)
                trace.append(observation)
            runtime_observation: dict[str, str] | None = None
            if action["tool"] in {"write_script", "write_file"}:
                last_run_succeeded = False
                last_run_result = None
                last_check_kind = None
                if action["tool"] == "write_script" and result.get("written") is True:
                    agent_state["script"] = "present"
                    agent_state["verification"] = "stale"
                    agent_state["changed_since_run"] = "yes"
            elif action["tool"] == "run_script":
                last_run_result = result
                last_run_succeeded = result.get("exit_code") == 0
                last_check_kind = "script" if last_run_succeeded else None
                script_exists = current_script_text(environment) is not None
                agent_state["script"] = "present" if script_exists else "absent"
                agent_state["changed_since_run"] = "no" if script_exists else "unknown"
                if result.get("exit_code") != 0:
                    agent_state["last_run"] = "runtime_error" if script_exists else "tool_error"
                    agent_state["verification"] = "failed"
                else:
                    agent_state["last_run"] = "exit_ok"
                    agent_state["verification"] = "not_checked"
                if (
                    last_run_succeeded
                    and expected_stdout is not None
                    and result.get("stdout") != expected_stdout
                ):
                    last_run_succeeded = False
                    agent_state["last_run"] = "expected_output_mismatch"
                    agent_state["verification"] = "failed"
                    runtime_observation = {"error": "expected_output_mismatch"}
                    print(f"step {index + 1} verification: expected output mismatch")
                    if trace is not None:
                        trace.append(
                            {
                                "step": index + 1,
                                "type": "verification_failure",
                                "reason": "expected_output_mismatch",
                            }
                        )
                if (
                    last_run_succeeded
                    and result.get("verification", {}).get("passed") is False
                ):
                    last_run_succeeded = False
                    agent_state["last_run"] = "hidden_test_mismatch"
                    agent_state["verification"] = "failed"
                    runtime_observation = {"error": "hidden_test_mismatch"}
                    print(f"step {index + 1} verification: hidden test mismatch")
                    if trace is not None:
                        trace.append(
                            {
                                "step": index + 1,
                                "type": "verification_failure",
                                "reason": "hidden_test_mismatch",
                                "case_count": result["verification"].get("case_count"),
                            }
                        )
                elif last_run_succeeded and (
                    expected_stdout is not None
                    or result.get("verification", {}).get("passed") is True
                ):
                    agent_state["last_run"] = "passed"
                    agent_state["verification"] = "passed"
                if not last_run_succeeded:
                    current_script = current_script_text(environment) or ""
                    task = (
                        f"{args.task}\nCURRENT_SCRIPT:"
                        f"{json.dumps(current_script, ensure_ascii=False)}\n"
                        f"SAMPLE_STDIN:{json.dumps(args.stdin, ensure_ascii=False)}"
                    )
            elif action["tool"] == "run_tests":
                last_run_result = result
                last_run_succeeded = result.get("exit_code") == 0
                last_check_kind = "tests" if last_run_succeeded else None
            history.append({"role": "assistant", "content": compact_json(action)})
            history.append(
                {
                    "role": f"tool:{action['tool']}",
                    "content": compact_json(result),
                }
            )
            if runtime_observation is not None:
                history.append(
                    {
                        "role": "tool:runtime",
                        "content": compact_json(runtime_observation),
                    }
                )

    if stopped_reason == "repeated_action":
        print("stopped after repeated model output without a final answer")
    else:
        print(f"stopped after {args.max_steps} decisions without a final answer")
    if trace is not None:
        trace.append({"type": "stopped", "reason": stopped_reason})
    return None


def main() -> None:
    args = build_parser().parse_args()
    if args.max_steps < 1:
        raise SystemExit("--max-steps must be positive")
    if args.temperature < 0:
        raise SystemExit("--temperature must be nonnegative")
    run_agent(args)


if __name__ == "__main__":
    main()
