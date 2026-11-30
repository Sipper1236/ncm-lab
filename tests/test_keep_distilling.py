from __future__ import annotations

import json
import logging
import sys
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from keep_distilling import filter_teacher_rows, split_audit, validate_episode  # noqa: E402
from prepare_workspace_pairs import TASKS  # noqa: E402


def add_episode(exit_code: int = 0) -> list[dict[str, str]]:
    test_result = json.dumps(
        {"exit_code": exit_code, "output": "Ran 4 tests", "output_truncated": False}
    )
    return [
        {
            "group": "teacher:add:case0000",
            "task_family": "add",
            "prompt": "TOOLS:read_file\nHISTORY:none\nNEXT:",
            "completion": json.dumps({"tool": "read_file", "args": {"path": "app.py"}}),
        },
        {
            "group": "teacher:add:case0000",
            "task_family": "add",
            "prompt": "TOOLS:write_file\nHISTORY:read\nNEXT:",
            "completion": json.dumps(
                {
                    "tool": "write_file",
                    "args": {
                        "path": "app.py",
                        "content": TASKS["add"]["correct"],
                    },
                }
            ),
        },
        {
            "group": "teacher:add:case0000",
            "task_family": "add",
            "prompt": "TOOLS:run_tests\nHISTORY:write\nNEXT:",
            "completion": json.dumps({"tool": "run_tests", "args": {}}),
        },
        {
            "group": "teacher:add:case0000",
            "task_family": "add",
            "prompt": f"tool:run_tests:{test_result}\nNEXT:",
            "completion": json.dumps({"final": "The tests pass."}),
        },
    ]


class KeepDistillingTests(unittest.TestCase):
    def test_accepts_general_solution_after_passing_tests(self) -> None:
        self.assertEqual(
            validate_episode("add", add_episode(), {"status": "accepted"}),
            (True, "accepted"),
        )

    def test_rejects_final_after_failed_tests(self) -> None:
        accepted, reason = validate_episode(
            "add", add_episode(exit_code=1), {"status": "accepted"}
        )
        self.assertFalse(accepted)
        self.assertEqual(reason, "final does not follow a passing test observation")

    def test_filters_exact_duplicate_prompts(self) -> None:
        rows = add_episode()
        additions = filter_teacher_rows(
            rows,
            {
                "episodes": [
                    {"group": "teacher:add:case0000", "status": "accepted"}
                ]
            },
            [],
            logging.getLogger("test"),
        )
        self.assertEqual(len(additions), len(rows))
        duplicate = [dict(row, group="teacher:add:case0001") for row in rows]
        self.assertEqual(
            filter_teacher_rows(
                duplicate,
                {
                    "episodes": [
                        {"group": "teacher:add:case0001", "status": "accepted"}
                    ]
                },
                rows,
                logging.getLogger("test"),
            ),
            [],
        )

    def test_audit_rejects_conflicting_prompt_targets(self) -> None:
        rows = [
            {"group": "a", "prompt": "same", "completion": "first"},
            {"group": "b", "prompt": "same", "completion": "second"},
        ]
        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            split_audit(rows)


if __name__ == "__main__":
    unittest.main()
