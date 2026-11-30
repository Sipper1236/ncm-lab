from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from distill_workspace_teacher import (  # noqa: E402
    action_rejection_reason,
    blocked_action_recovery_entries,
    invalid_action_recovery_entries,
    post_write_action_allowed,
    post_write_guard_observation,
)
from ncm_lab.agent_tools import compact_json, format_agent_prompt  # noqa: E402
from prepare_workspace_pairs import make_case  # noqa: E402


class TeacherWriteGuardTests(unittest.TestCase):
    def test_tests_are_always_allowed_after_a_write(self) -> None:
        self.assertTrue(post_write_action_allowed("run_tests", False))
        self.assertTrue(post_write_action_allowed("run_tests", True))

    def test_one_inspection_may_happen_before_tests(self) -> None:
        self.assertTrue(post_write_action_allowed("read_file", False))
        self.assertTrue(post_write_action_allowed("inspect_diff", False))

    def test_second_inspection_or_another_edit_is_blocked(self) -> None:
        self.assertFalse(post_write_action_allowed("read_file", True))
        self.assertFalse(post_write_action_allowed("inspect_diff", True))
        self.assertFalse(post_write_action_allowed("write_file", False))
        self.assertFalse(post_write_action_allowed("final", False))
        self.assertFalse(post_write_action_allowed("list_files", False))

    def test_blocked_action_returns_recovery_instruction(self) -> None:
        observation = post_write_guard_observation("write_file")
        self.assertTrue(observation["blocked"])
        self.assertEqual(observation["attempted_action"], "write_file")
        self.assertEqual(observation["error"], "tests_required_after_write")
        self.assertIn("run_tests", observation["message"])
        self.assertEqual(
            observation["required_action"], {"tool": "run_tests", "args": {}}
        )

    def test_post_write_guard_precedes_repeated_action_check(self) -> None:
        self.assertEqual(
            action_rejection_reason(
                "read_file", "same-read", "same-read", True, True
            ),
            "post_write_guard",
        )
        self.assertEqual(
            action_rejection_reason(
                "run_tests", "same-tests", "same-tests", True, True
            ),
            "repeated_action",
        )

    def test_invalid_teacher_output_is_omitted_and_feedback_is_recorded(self) -> None:
        entries = invalid_action_recovery_entries()
        self.assertEqual(entries[0]["content"], "[invalid action omitted]")
        self.assertEqual(entries[1]["role"], "tool:runtime")
        self.assertIn('"invalid_action"', entries[1]["content"])

    def test_blocked_action_recovery_omits_the_attempted_file_content(self) -> None:
        entries = blocked_action_recovery_entries("write_file")
        self.assertEqual(entries[0]["content"], "[blocked action: write_file]")
        self.assertEqual(entries[1]["role"], "tool:policy_guard")
        self.assertIn("tests_required_after_write", entries[1]["content"])


class AgentPromptPackingTests(unittest.TestCase):
    def test_prompt_keeps_latest_history_by_shortening_task(self) -> None:
        task = (
            "Repair the application using the test output. "
            + ("extra context " * 50)
            + " Finish only after tests pass."
        )
        history = [
            {
                "role": "assistant",
                "content": compact_json({"tool": "run_tests", "args": {}}),
            },
            {
                "role": "tool:run_tests",
                "content": compact_json(
                    {"exit_code": 1, "output": "FAILED (failures=1)"}
                ),
            },
        ]

        prompt = format_agent_prompt(
            task, history, max_bytes=360, workspace_tools=True
        )

        self.assertLessEqual(len(prompt.encode("utf-8")), 360)
        self.assertIn('"tool":"run_tests"', prompt)
        self.assertIn("FAILED (failures=1)", prompt)
        self.assertIn("Finish only after tests pass.", prompt)
        self.assertNotIn("HISTORY:none", prompt)


class WorkspaceTaskExampleTests(unittest.TestCase):
    def test_generic_training_prompts_get_distinct_examples(self) -> None:
        template = "Fix the addition behavior and run the project tests."
        first, _ = make_case(
            "add",
            0,
            random.Random(42),
            task_templates=[template],
            include_example_for_generic=True,
        )
        second, _ = make_case(
            "add",
            1,
            random.Random(42),
            task_templates=[template],
            include_example_for_generic=True,
        )

        self.assertIn("Example:", first)
        self.assertNotEqual(first, second)

    def test_existing_sample_template_does_not_get_a_duplicate_example(self) -> None:
        template = "Set add(LEFT, RIGHT) to TOTAL and run the tests."
        task, _ = make_case(
            "add",
            0,
            random.Random(42),
            task_templates=[template],
            include_example_for_generic=True,
        )

        self.assertNotIn("Example:", task)
        self.assertIn("add(-128, ", task)

    def test_default_keeps_generic_heldout_wording_unchanged(self) -> None:
        template = "Correct the parity check and test both outcomes."
        task, _ = make_case(
            "is_even", 1000, random.Random(42), task_templates=[template]
        )

        self.assertEqual(task, template)


if __name__ == "__main__":
    unittest.main()
