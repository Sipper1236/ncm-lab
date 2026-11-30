from __future__ import annotations

import hashlib
import json
import os
import resource
import re
import shutil
import subprocess
import tempfile
from difflib import get_close_matches
from pathlib import Path
from typing import Any

from ncm_lab.workspace import Workspace

TOOL_SPEC = "write_script(code),run_script() uses SAMPLE_STDIN"
SCRIPT_TOOL_ARGUMENTS = {
    "write_script": {"code"},
    "run_script": set(),
}
WORKSPACE_TOOL_ARGUMENTS = {
    "list_files": set(),
    "read_file": {"path"},
    "write_file": {"path", "content"},
    "inspect_diff": {"path"},
    "run_tests": set(),
}
TOOL_ARGUMENTS = SCRIPT_TOOL_ARGUMENTS
ACTION_FORMATS = ("json", "lines_v1")
MAX_SCRIPT_BYTES = 4096
MAX_STDIN_BYTES = 4096
MAX_STDOUT_CHARS = 80
MAX_STDERR_CHARS = 100
MAX_VERIFICATION_CASES = 8
MAX_TEST_OUTPUT_BYTES = 160


def compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _truncate_utf8_middle(value: str, max_bytes: int) -> str:
    encoded = value.encode("utf-8")
    if len(encoded) <= max_bytes:
        return value
    if max_bytes <= 0:
        return ""
    marker = b" ... "
    if max_bytes <= len(marker):
        return encoded[:max_bytes].decode("utf-8", errors="ignore")
    available = max_bytes - len(marker)
    head_size = (available + 1) // 2
    tail_size = available - head_size
    head = encoded[:head_size].decode("utf-8", errors="ignore")
    tail = encoded[-tail_size:].decode("utf-8", errors="ignore") if tail_size else ""
    return f"{head}{marker.decode('ascii')}{tail}"


def _compact_workspace_history_event(event: dict[str, str]) -> dict[str, str]:
    role = event["role"]
    content = event["content"]
    if role == "assistant":
        try:
            action = json.loads(content)
        except json.JSONDecodeError:
            return event
        if (
            isinstance(action, dict)
            and action.get("tool") == "write_file"
            and isinstance(action.get("args"), dict)
            and isinstance(action["args"].get("content"), str)
        ):
            original = action["args"]["content"]
            action["args"]["content"] = f"<written content: {len(original.encode('utf-8'))} bytes>"
            return {"role": role, "content": compact_json(action)}
        return event

    if not role.startswith("tool:"):
        return event
    tool_name = role.removeprefix("tool:")
    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        return event
    if not isinstance(result, dict):
        return event

    if tool_name == "run_tests" and isinstance(result.get("output"), str):
        useful_lines = [
            line.strip()
            for line in result["output"].splitlines()
            if any(
                marker in line
                for marker in ("Error:", "Exception:", "FAILED", "OK", "Ran ")
            )
        ]
        summary = " | ".join(useful_lines) or result["output"][-96:]
        result["output"] = summary[-128:]
    elif tool_name == "read_file" and isinstance(result.get("content"), str):
        text = result["content"]
        if len(text.encode("utf-8")) > 80:
            result["content"] = text[:80]
            result["truncated"] = True
    elif tool_name == "inspect_diff" and isinstance(result.get("diff"), str):
        diff = result["diff"]
        if len(diff.encode("utf-8")) > 64:
            result["diff"] = diff[:64]
            result["truncated"] = True
    return {"role": role, "content": compact_json(result)}


def format_agent_prompt(
    task: str,
    history: list[dict[str, str]],
    max_bytes: int,
    action_format: str = "json",
    state: dict[str, str] | None = None,
    workspace_tools: bool = False,
) -> str:
    """Serialize a decision, retaining recent history within the byte budget."""
    if action_format not in ACTION_FORMATS:
        raise ValueError(f"unknown action format: {action_format}")
    task = task.strip()
    events = (
        [_compact_workspace_history_event(event) for event in history]
        if workspace_tools
        else list(history)
    )
    state_text = f"STATE:{compact_json(state)}\n" if state is not None else ""
    tool_spec = (
        "list_files(),read_file(path),write_file(path,content),"
        "inspect_diff(path),run_tests() uses configured command"
        if workspace_tools
        else TOOL_SPEC
    )

    action_spec = (
        'FORMAT:{"tool":"name","args":{...}} or {"final":"text"}'
        if action_format == "json"
        else "FORMAT: output one action. WRITE_SCRIPT, raw Python source, "
        "END_WRITE_SCRIPT; or RUN_SCRIPT, END_ACTION; or FINAL, answer, "
        "END_ACTION. Each item starts on its own line. No JSON."
    )

    def render() -> str:
        history_text = "\n".join(
            f"{event['role']}:{event['content']}" for event in events
        ) or "none"
        return (
            f"TOOLS:{tool_spec}\n"
            f"{action_spec}\n"
            f"{state_text}"
            f"TASK:{task}\nHISTORY:{history_text}\nNEXT:"
        )

    while len(events) > 2 and len(render().encode("utf-8")) > max_bytes:
        del events[:2]

    prompt = render()
    if len(prompt.encode("utf-8")) <= max_bytes:
        return prompt

    if events:
        original_task = task
        task = ""
        task_budget = max_bytes - len(render().encode("utf-8"))
        if task_budget >= 0:
            task = _truncate_utf8_middle(original_task, task_budget)
            prompt = render()
            if len(prompt.encode("utf-8")) <= max_bytes:
                return prompt
        task = original_task
        events = []

    fixed = (
        f"TOOLS:{tool_spec}\n"
        f"{action_spec}\n"
        f"{state_text}"
        "TASK:\nHISTORY:none\nNEXT:"
    )
    task_budget = max(0, max_bytes - len(fixed.encode("utf-8")))
    task = task.encode("utf-8")[:task_budget].decode("utf-8", errors="ignore")
    return (
        f"TOOLS:{tool_spec}\n"
        f"{action_spec}\n"
        f"{state_text}"
        f"TASK:{task}\nHISTORY:none\nNEXT:"
    )


def make_tool_action(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"tool": name, "args": arguments}


def make_final_action(answer: str) -> dict[str, str]:
    return {"final": answer}


def serialize_action(action: dict[str, Any], action_format: str = "json") -> str:
    if action_format == "json":
        return compact_json(action)
    if action_format != "lines_v1":
        raise ValueError(f"unknown action format: {action_format}")
    if isinstance(action.get("final"), str) and len(action) == 1:
        return f"FINAL\n{action['final']}\nEND_ACTION"
    name = action.get("tool")
    arguments = action.get("args")
    if name == "run_script" and arguments == {} and len(action) == 2:
        return "RUN_SCRIPT\nEND_ACTION"
    if (
        name == "write_script"
        and isinstance(arguments, dict)
        and set(arguments) == {"code"}
        and isinstance(arguments["code"], str)
        and len(action) == 2
    ):
        return f"WRITE_SCRIPT\n{arguments['code']}\nEND_WRITE_SCRIPT"
    raise ValueError("cannot serialize invalid action")


def parse_action(
    text: str, action_format: str = "json", workspace_tools: bool = False
) -> dict[str, Any]:
    if action_format == "lines_v1":
        write_start = re.match(r"\AWRITE_SCRIPT\r?\n", text)
        if write_start:
            body_start = write_start.end()
            marker_start = text.find("\nEND_WRITE_SCRIPT", body_start)
            if marker_start >= 0:
                code = text[body_start:marker_start]
                return {"tool": "write_script", "args": {"code": code}}

        run_start = re.match(r"\ARUN_SCRIPT\r?\n", text)
        if run_start and text[run_start.end() :].startswith("END_ACTION"):
            return {"tool": "run_script", "args": {}}

        final_start = re.match(r"\AFINAL\r?\n", text)
        if final_start:
            marker_start = text.find("\nEND_ACTION", final_start.end())
            if marker_start >= 0:
                answer = text[final_start.end() : marker_start]
                return {"final": answer}
        raise ValueError("model output did not contain a valid line-based action")
    if action_format != "json":
        raise ValueError(f"unknown action format: {action_format}")

    decoder = json.JSONDecoder()
    for offset, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[offset:])
        except json.JSONDecodeError:
            continue
        if not isinstance(value, dict):
            continue
        if isinstance(value.get("final"), str):
            return {"final": value["final"]}
        name = value.get("tool")
        arguments = value.get("args")
        allowed_tools = (
            {**SCRIPT_TOOL_ARGUMENTS, **WORKSPACE_TOOL_ARGUMENTS}
            if workspace_tools
            else SCRIPT_TOOL_ARGUMENTS
        )
        if (
            isinstance(name, str)
            and name in allowed_tools
            and isinstance(arguments, dict)
            and set(arguments) == allowed_tools[name]
        ):
            return {"tool": name, "args": arguments}

        # NCM occasionally changes one byte in a short tool name or argument
        # key. Recover only the no-argument run tool when its JSON object is
        # otherwise unambiguous.
        if isinstance(name, str) and len(value) == 2:
            near_name = get_close_matches(name, ["run_script"], n=1, cutoff=0.75)
            other_values = [item for key, item in value.items() if key != "tool"]
            if near_name and other_values == [{}]:
                return {"tool": "run_script", "args": {}}

    # Also tolerate punctuation damage around these two fixed outer keys.
    # A final response is still gated by run_agent's successful-run check.
    near_run = re.match(
        r"\s*\{+\s*[\"']?tool[\"']?[\s:\"']*([A-Za-z_]{6,20})", text
    )
    if near_run:
        name = get_close_matches(
            near_run.group(1), ["run_script"], n=1, cutoff=0.75
        )
        if name:
            return {"tool": "run_script", "args": {}}

    near_final = re.match(r"\s*\{+\s*[\"']?final[\"']?[\s:\"']*", text)
    if near_final:
        return {"final": "Done. The script ran successfully on the sample input."}

    raise ValueError("model output did not contain a valid tool action or final answer")


def _limit_child_resources() -> None:
    resource.setrlimit(resource.RLIMIT_CPU, (2, 3))
    resource.setrlimit(resource.RLIMIT_AS, (384 * 1024 * 1024, 384 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_NOFILE, (32, 32))


def _run_in_sandbox(workdir: Path, stdin: str) -> dict[str, Any]:
    bubblewrap = shutil.which("bwrap")
    if bubblewrap is None:
        return {"error": "sandbox_unavailable"}

    command = [
        bubblewrap,
        "--die-with-parent",
        "--unshare-all",
        "--new-session",
        "--ro-bind",
        "/usr",
        "/usr",
    ]
    for system_path in ("/lib", "/lib64"):
        if Path(system_path).exists():
            command.extend(["--ro-bind", system_path, system_path])
    command.extend(
        [
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--bind",
            str(workdir),
            "/work",
            "--chdir",
            "/work",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin:/bin",
            "--setenv",
            "HOME",
            "/work",
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
            "--",
            "/usr/bin/python3",
            "-I",
            "-S",
            "/work/main.py",
        ]
    )
    try:
        completed = subprocess.run(
            command,
            input=stdin,
            text=True,
            capture_output=True,
            timeout=3,
            check=False,
            preexec_fn=_limit_child_resources,
            env={"PATH": "/usr/bin:/bin"},
        )
    except subprocess.TimeoutExpired:
        return {"error": "execution_timeout"}
    except OSError as error:
        return {"error": "sandbox_failed", "detail": str(error)[:160]}

    stderr_lines = completed.stderr.strip().splitlines()
    short_stderr = stderr_lines[-1] if stderr_lines else ""
    return {
        "exit_code": completed.returncode,
        "stdout": completed.stdout[:MAX_STDOUT_CHARS],
        "stderr": short_stderr[-MAX_STDERR_CHARS:],
    }


def _run_script_snapshot(source: bytes, stdin: str) -> dict[str, Any]:
    """Run an immutable copy so a script cannot change between test inputs."""
    with tempfile.TemporaryDirectory(prefix="ncm-script-run-") as directory:
        workdir = Path(directory)
        (workdir / "main.py").write_bytes(source)
        return _run_in_sandbox(workdir, stdin)


def _run_configured_tests(workdir: Path, command: Any) -> dict[str, Any]:
    if (
        not isinstance(command, list)
        or not command
        or len(command) > 16
        or not all(
            isinstance(argument, str)
            and argument
            and "\x00" not in argument
            and len(argument.encode("utf-8")) <= 256
            for argument in command
        )
        or sum(len(argument.encode("utf-8")) for argument in command) > 1024
    ):
        return {"error": "test_command_not_configured"}
    if Path(command[0]).name.lower() in {
        "bash",
        "cmd",
        "dash",
        "fish",
        "powershell",
        "sh",
        "uv",
        "zsh",
    }:
        return {"error": "test_command_not_allowed"}
    bubblewrap = shutil.which("bwrap")
    if bubblewrap is None:
        return {"error": "sandbox_unavailable"}
    sandbox_command = [
        bubblewrap,
        "--die-with-parent",
        "--unshare-all",
        "--new-session",
        "--ro-bind",
        "/usr",
        "/usr",
    ]
    for system_path in ("/lib", "/lib64"):
        if Path(system_path).exists():
            sandbox_command.extend(["--ro-bind", system_path, system_path])
    sandbox_command.extend(
        [
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--bind",
            str(workdir),
            "/work",
            "--chdir",
            "/work",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin:/bin",
            "--setenv",
            "HOME",
            "/work",
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
            "--",
            *command,
        ]
    )
    with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
        try:
            completed = subprocess.run(
                sandbox_command,
                stdout=stdout_file,
                stderr=stderr_file,
                timeout=10,
                check=False,
                preexec_fn=_limit_child_resources,
                env={"PATH": "/usr/bin:/bin"},
            )
        except subprocess.TimeoutExpired:
            stdout, stdout_truncated = _read_output_tail(stdout_file)
            stderr, stderr_truncated = _read_output_tail(stderr_file)
            return {
                "error": "test_timeout",
                "output": _combine_test_output(stdout, stderr),
                "output_truncated": stdout_truncated or stderr_truncated,
            }
        except OSError as error:
            return {"error": "test_sandbox_failed", "detail": str(error)[:160]}

        stdout, stdout_truncated = _read_output_tail(stdout_file)
        stderr, stderr_truncated = _read_output_tail(stderr_file)
        return {
            "exit_code": completed.returncode,
            "output": _combine_test_output(stdout, stderr),
            "output_truncated": stdout_truncated or stderr_truncated,
        }


def _read_output_tail(stream: Any) -> tuple[str, bool]:
    stream.seek(0, os.SEEK_END)
    size = stream.tell()
    stream.seek(max(0, size - MAX_TEST_OUTPUT_BYTES), os.SEEK_SET)
    value = stream.read(MAX_TEST_OUTPUT_BYTES)
    return value.decode("utf-8", errors="ignore"), size > MAX_TEST_OUTPUT_BYTES


def _combine_test_output(stdout: str, stderr: str) -> str:
    output = "\n".join(part for part in (stdout, stderr) if part)
    return output.encode("utf-8")[-MAX_TEST_OUTPUT_BYTES:].decode(
        "utf-8", errors="ignore"
    )


def _validate_verification_cases(value: Any) -> list[dict[str, str]] | None:
    if not isinstance(value, list) or len(value) > MAX_VERIFICATION_CASES:
        return None
    cases: list[dict[str, str]] = []
    for case in value:
        if (
            not isinstance(case, dict)
            or set(case) != {"stdin", "expected_stdout"}
            or not isinstance(case["stdin"], str)
            or not isinstance(case["expected_stdout"], str)
            or len(case["stdin"].encode("utf-8")) > MAX_STDIN_BYTES
            or len(case["expected_stdout"].encode("utf-8")) > MAX_STDOUT_CHARS
        ):
            return None
        cases.append(case)
    return cases


def execute_tool(
    name: str, arguments: dict[str, Any], environment: dict[str, Any]
) -> dict[str, Any]:
    workspace_tools = environment.get("workspace_tools") is True
    allowed_tools = (
        {**SCRIPT_TOOL_ARGUMENTS, **WORKSPACE_TOOL_ARGUMENTS}
        if workspace_tools
        else SCRIPT_TOOL_ARGUMENTS
    )
    if name not in allowed_tools or set(arguments) != allowed_tools[name]:
        return {"error": "invalid_tool_arguments"}
    workdir = environment.get("workdir")
    if not isinstance(workdir, Path):
        return {"error": "coding_workspace_unavailable"}

    if name in WORKSPACE_TOOL_ARGUMENTS:
        workspace = environment.get("workspace")
        if not isinstance(workspace, Workspace):
            return {"error": "project_workspace_unavailable"}
        if name == "list_files":
            return workspace.list_files()
        if name == "read_file":
            return workspace.read_file(arguments["path"])
        if name == "write_file":
            return workspace.write_file(arguments["path"], arguments["content"])
        if name == "inspect_diff":
            return workspace.inspect_diff(arguments["path"])
        return _run_configured_tests(workdir, environment.get("test_command"))

    script_path = workdir / "main.py"
    if name == "write_script":
        code = arguments["code"]
        if not isinstance(code, str):
            return {"error": "code_must_be_text"}
        encoded = code.encode("utf-8")
        if len(encoded) > MAX_SCRIPT_BYTES:
            return {"error": "script_too_large"}
        workspace = environment.get("workspace")
        if isinstance(workspace, Workspace):
            result = workspace.write_file("main.py", code)
            if result.get("written") is not True:
                return result
        else:
            script_path.write_bytes(encoded)
        return {"written": True, "bytes": len(encoded)}

    stdin = environment.get("stdin", "")
    if not isinstance(stdin, str):
        return {"error": "stdin_must_be_text"}
    if len(stdin.encode("utf-8")) > MAX_STDIN_BYTES:
        return {"error": "stdin_too_large"}
    workspace = environment.get("workspace")
    if isinstance(workspace, Workspace):
        source = workspace.read_bytes("main.py")
        if isinstance(source, dict):
            error = source.get("error")
            if error == "file_not_found":
                return {"error": "script_not_written"}
            if error == "file_too_large":
                return {"error": "script_too_large"}
            return {"error": "script_unreadable"}
    else:
        if not script_path.is_file():
            return {"error": "script_not_written"}
        try:
            source = script_path.read_bytes()
        except OSError:
            return {"error": "script_unreadable"}
    result = _run_script_snapshot(source, stdin)

    verification_cases = environment.get("verification_cases", [])
    if verification_cases:
        cases = _validate_verification_cases(verification_cases)
        if cases is None:
            return {"error": "invalid_verification_cases"}
        expected_stdout = environment.get("expected_stdout")
        sample_matches = (
            expected_stdout is None or result.get("stdout") == expected_stdout
        )
        if result.get("exit_code") == 0 and sample_matches:
            cache = environment.setdefault("verification_cache", {})
            if not isinstance(cache, dict):
                cache = {}
                environment["verification_cache"] = cache
            digest = hashlib.sha256(source).hexdigest()
            verification = cache.get(digest)
            if not isinstance(verification, dict):
                passed = True
                for case in cases:
                    hidden_result = _run_script_snapshot(source, case["stdin"])
                    if (
                        hidden_result.get("exit_code") != 0
                        or hidden_result.get("stdout") != case["expected_stdout"]
                    ):
                        passed = False
                verification = {"passed": passed, "case_count": len(cases)}
                cache[digest] = verification
            result["verification"] = verification
    return result
