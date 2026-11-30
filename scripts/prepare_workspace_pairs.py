from __future__ import annotations

import argparse
import json
import random
import tempfile
from pathlib import Path
from typing import Any

from ncm_lab.agent_tools import (
    compact_json,
    execute_tool,
    format_agent_prompt,
    make_final_action,
    make_tool_action,
)
from ncm_lab.workspace import Workspace

TASKS = {
    "add": {
        "templates": [
            "Fix the add function in app.py so it adds its two arguments. Run the project tests before finishing.",
            "The add function is wrong. Make it return the arithmetic sum and verify the project with its tests.",
            "Repair app.py: add(a, b) should return a + b. Inspect the change and run the tests.",
            "Update the project so add(LEFT, RIGHT) returns TOTAL. Finish only after tests pass.",
            "Make add(a, b) return the total of the two integers. Run all project tests before finishing.",
            "The implementation of add is incorrect: every integer pair must produce a + b. Verify against the project suite.",
            "Ensure addition handles negative operands correctly, then confirm all tests pass.",
            "Fix the bug in app.py; adding the two arguments must yield their arithmetic sum. Run the tests.",
        ],
        "wrong": "def add(a, b):\n    return a - b\n",
        "correct": "def add(a, b):\n    return a + b\n",
    },
    "reverse": {
        "templates": [
            "Fix reverse_text in app.py so it returns the input string backwards. Run the tests before finishing.",
            "Repair the project's reverse_text function and verify it with the configured tests.",
            "Make reverse_text(text) return the reversed text. Inspect the diff and run the tests.",
            "Update app.py so reverse_text(TEXT) equals EXPECTED. Finish only after tests pass.",
            "Make reverse_text(text) return its characters in reverse order, even when spaces are present. Run all tests.",
            "Any input string should come back backwards from reverse_text; fix the implementation and verify the suite.",
            "Correct the reversal behavior for empty and whitespace-containing strings, then run tests.",
            "Update app.py so reversing a string handles its whole content. Check with the project tests.",
        ],
        "wrong": "def reverse_text(text):\n    return text\n",
        "correct": "def reverse_text(text):\n    return text[::-1]\n",
    },
    "uppercase": {
        "templates": [
            "Fix normalize in app.py so it returns uppercase text. Run the project tests before finishing.",
            "Repair normalize(text): it should uppercase the input. Verify the change with the tests.",
            "Update app.py so normalize returns text.upper(). Inspect the diff and run tests.",
            "Make normalize(TEXT) return EXPECTED. Finish only after the configured tests pass.",
            "Return an uppercase version of every string from normalize. Verify the suite including mixed case.",
            "The casing helper should uppercase letters without altering digits or punctuation; repair and test it.",
            "Convert all lowercase letters in normalize's input to uppercase, then run the tests.",
            "Correct normalize's case handling for ordinary strings and confirm the project passes tests.",
        ],
        "wrong": "def normalize(text):\n    return text.lower()\n",
        "correct": "def normalize(text):\n    return text.upper()\n",
    },
    "is_even": {
        "templates": [
            "Fix is_even in app.py so it returns whether the integer is even. Run the project tests.",
            "Repair is_even(number) and verify the result with the configured tests before finishing.",
            "Update app.py so is_even returns True for even integers. Inspect the diff and run tests.",
            "Make is_even(VALUE) return the correct boolean. Finish only after tests pass.",
            "is_even should be True for every multiple of two and False for other integers. Run tests.",
            "Correct the parity implementation for negative as well as positive values, then verify all tests.",
            "Make the even check reflect divisibility by two; test both outcomes.",
            "Repair the integer parity helper and run the project suite before finishing.",
        ],
        "wrong": "def is_even(number):\n    return number % 2 == 1\n",
        "correct": "def is_even(number):\n    return number % 2 == 0\n",
    },
}

TEST_COMMAND = ["python3", "-m", "unittest", "test_app.py"]


def make_case(
    family: str,
    index: int,
    rng: random.Random,
    task_templates: list[str] | None = None,
    include_example_for_generic: bool = False,
) -> tuple[str, str]:
    task = rng.choice(task_templates or TASKS[family]["templates"])
    has_example = {
        "add": all(marker in task for marker in ("LEFT", "RIGHT", "TOTAL")),
        "reverse": all(marker in task for marker in ("TEXT", "EXPECTED")),
        "uppercase": all(marker in task for marker in ("TEXT", "EXPECTED")),
        "is_even": "VALUE" in task,
    }[family]
    if family == "add":
        left = index - 128 if include_example_for_generic else rng.randint(-20, 20)
        right = rng.randint(-20, 20)
        while right == 0:
            right = rng.randint(-20, 20)
        task = task.replace("LEFT", str(left)).replace("RIGHT", str(right))
        task = task.replace("TOTAL", str(left + right))
        if include_example_for_generic and not has_example:
            task += f" Example: add({left}, {right}) returns {left + right}."
        tests = (
            "import unittest\nfrom app import add\n\n"
            "class ProjectTests(unittest.TestCase):\n"
            f"    def test_sample(self): self.assertEqual(add({left}, {right}), {left + right})\n"
            f"    def test_zero(self): self.assertEqual(add({left}, 0), {left})\n"
            "    def test_negative_pair(self): self.assertEqual(add(-13, 7), -6)\n"
            "    def test_mixed_sign_pair(self): self.assertEqual(add(9, -4), 5)\n"
        )
    elif family == "reverse":
        text = f"word{index}_{rng.choice(['red', 'blue', 'green'])}"
        expected = text[::-1]
        task = task.replace("TEXT", repr(text)).replace("EXPECTED", repr(expected))
        if include_example_for_generic and not has_example:
            task += f" Example: reverse_text({text!r}) returns {expected!r}."
        tests = (
            "import unittest\nfrom app import reverse_text\n\n"
            "class ProjectTests(unittest.TestCase):\n"
            f"    def test_sample(self): self.assertEqual(reverse_text({text!r}), {expected!r})\n"
            "    def test_empty(self): self.assertEqual(reverse_text(''), '')\n"
            "    def test_spaces(self): self.assertEqual(reverse_text('a b '), ' b a')\n"
        )
    elif family == "uppercase":
        text = f"item{index}_{rng.choice(['north', 'east', 'west'])}"
        expected = text.upper()
        task = task.replace("TEXT", repr(text)).replace("EXPECTED", repr(expected))
        if include_example_for_generic and not has_example:
            task += f" Example: normalize({text!r}) returns {expected!r}."
        tests = (
            "import unittest\nfrom app import normalize\n\n"
            "class ProjectTests(unittest.TestCase):\n"
            f"    def test_sample(self): self.assertEqual(normalize({text!r}), {expected!r})\n"
            "    def test_digits(self): self.assertEqual(normalize('42'), '42')\n"
            "    def test_mixed_text(self): self.assertEqual(normalize('a Z-2'), 'A Z-2')\n"
        )
    else:
        even_value = (
            2 * index
            if include_example_for_generic
            else rng.randrange(0, 40) * 2
        )
        odd_value = even_value + 1
        task = task.replace("VALUE", str(even_value))
        if include_example_for_generic and not has_example:
            task += (
                f" Example: is_even({even_value}) is True and "
                f"is_even({odd_value}) is False."
            )
        tests = (
            "import unittest\nfrom app import is_even\n\n"
            "class ProjectTests(unittest.TestCase):\n"
            f"    def test_even(self): self.assertTrue(is_even({even_value}))\n"
            f"    def test_odd(self): self.assertFalse(is_even({odd_value}))\n"
            "    def test_zero(self): self.assertTrue(is_even(0))\n"
            "    def test_negative_odd(self): self.assertFalse(is_even(-3))\n"
        )
    return task, tests


def add_episode(
    pairs: list[dict[str, str]],
    metrics: dict[str, int],
    family: str,
    index: int,
    task: str,
    tests: str,
    prefix_bytes: int,
    seq_len: int,
) -> None:
    group = f"workspace:{family}:case{index:03d}"
    history: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="ncm-workspace-data-") as directory:
        root = Path(directory)
        app_path = root / "app.py"
        app_path.write_text(TASKS[family]["wrong"], encoding="utf-8")
        (root / "test_app.py").write_text(tests, encoding="utf-8")
        workspace = Workspace(root)
        environment = {
            "workdir": root,
            "workspace": workspace,
            "workspace_tools": True,
            "test_command": TEST_COMMAND,
        }

        def decide(action: dict[str, Any]) -> dict[str, Any]:
            prompt = format_agent_prompt(
                task, history, prefix_bytes, workspace_tools=True
            )
            completion = compact_json(action)
            if len(prompt.encode("utf-8")) > prefix_bytes:
                raise ValueError(f"prompt exceeds prefix window in {group}")
            if len(completion.encode("utf-8")) + 1 > seq_len:
                raise ValueError(f"action exceeds output window in {group}")
            if history and "\nHISTORY:none\nNEXT:" in prompt:
                metrics["context_dropped_pairs"] += 1
            else:
                pairs.append(
                    {
                        "prompt": prompt,
                        "completion": completion,
                        "group": group,
                        "task_family": family,
                    }
                )

            invalid_completion = (
                completion.replace('"tool"', '"toop"', 1)
                if "tool" in action
                else completion.replace('"final"', '"finol"', 1)
            )
            retry_history = [
                *history,
                {"role": "assistant", "content": invalid_completion[:48]},
                {
                    "role": "tool:runtime",
                    "content": compact_json({"error": "invalid_action"}),
                },
            ]
            retry_prompt = format_agent_prompt(
                task, retry_history, prefix_bytes, workspace_tools=True
            )
            if len(retry_prompt.encode("utf-8")) > prefix_bytes:
                raise ValueError(f"retry prompt exceeds prefix window in {group}")
            if "\nHISTORY:none\nNEXT:" in retry_prompt:
                metrics["context_dropped_pairs"] += 1
            else:
                pairs.append(
                    {
                        "prompt": retry_prompt,
                        "completion": completion,
                        "group": group,
                        "task_family": family,
                        "recovery_type": "invalid_action",
                    }
                )
            if "tool" not in action:
                return {}
            result = execute_tool(action["tool"], action["args"], environment)
            history.extend(
                [
                    {"role": "assistant", "content": completion},
                    {
                        "role": f"tool:{action['tool']}",
                        "content": compact_json(result),
                    },
                ]
            )
            return result

        listed = decide(make_tool_action("list_files", {}))
        if "app.py" not in listed.get("files", []):
            raise RuntimeError(f"could not list project files for {group}")
        read = decide(make_tool_action("read_file", {"path": "app.py"}))
        if "content" not in read:
            raise RuntimeError(f"could not read project file for {group}")
        failed = decide(make_tool_action("run_tests", {}))
        if failed.get("exit_code") == 0:
            raise RuntimeError(f"broken starter project passed tests for {group}")

        written = decide(
            make_tool_action(
                "write_file",
                {"path": "app.py", "content": TASKS[family]["correct"]},
            )
        )
        if written.get("written") is not True:
            raise RuntimeError(f"could not write corrected file for {group}")
        diff = decide(make_tool_action("inspect_diff", {"path": "app.py"}))
        if not diff.get("diff") or diff.get("diff") == "No changes.":
            raise RuntimeError(f"corrected file diff is empty for {group}")
        passed = decide(make_tool_action("run_tests", {}))
        if passed.get("exit_code") != 0:
            raise RuntimeError(f"corrected project failed tests for {group}: {passed}")
        decide(make_final_action("Done. The project tests pass."))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate bounded project-workspace tool trajectories."
    )
    parser.add_argument("--output", default="data/agent_workspace_pairs_v1.jsonl")
    parser.add_argument("--groups-per-family", type=int, default=16)
    parser.add_argument("--prefix-bytes", type=int, default=510)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.groups_per_family < 4 or args.prefix_bytes < 128 or args.seq_len < 64:
        raise SystemExit("Need 4 groups per family, 128 prompt bytes, and 64 output bytes")

    rng = random.Random(args.seed)
    pairs: list[dict[str, str]] = []
    metrics = {"context_dropped_pairs": 0}
    for family in TASKS:
        for index in range(args.groups_per_family):
            task, tests = make_case(
                family, index, rng, include_example_for_generic=True
            )
            add_episode(
                pairs,
                metrics,
                family,
                index,
                task,
                tests,
                args.prefix_bytes,
                args.seq_len,
            )
            if (index + 1) % 16 == 0:
                print(f"generated {family} projects: {index + 1}/{args.groups_per_family}")
    rng.shuffle(pairs)
    prompt_targets: dict[str, str] = {}
    conflicting_prompts = 0
    for row in pairs:
        previous = prompt_targets.setdefault(row["prompt"], row["completion"])
        if previous != row["completion"]:
            conflicting_prompts += 1
    if conflicting_prompts:
        raise RuntimeError(
            f"refusing to write data with {conflicting_prompts} conflicting prompt labels"
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pairs),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "families": len(TASKS),
                "groups": args.groups_per_family * len(TASKS),
                "rows": len(pairs),
                "unique_prompts": len(prompt_targets),
                "conflicting_prompts": conflicting_prompts,
                **metrics,
                "output": str(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
