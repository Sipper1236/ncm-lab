from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON in {path} line {line_number}: {error}") from error
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("prompt"), str)
            or not isinstance(row.get("completion"), str)
            or not isinstance(row.get("group"), str)
        ):
            raise ValueError(f"Expected prompt, completion, and group fields in {path} line {line_number}")
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Mix supervised next-action JSONL files while keeping groups intact."
    )
    parser.add_argument("--base", required=True)
    parser.add_argument("--extra", required=True)
    parser.add_argument("--repeat-extra", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.repeat_extra < 1:
        raise SystemExit("--repeat-extra must be positive")
    base_path = Path(args.base)
    extra_path = Path(args.extra)
    output_path = Path(args.output)
    if output_path.resolve() in {base_path.resolve(), extra_path.resolve()}:
        raise SystemExit("--output must differ from both input files")

    base_rows = read_rows(base_path)
    extra_rows = read_rows(extra_path)
    base_groups = {row["group"] for row in base_rows}
    extra_groups = {row["group"] for row in extra_rows}
    collisions = base_groups & extra_groups
    if collisions:
        raise ValueError(f"Input datasets reuse group ids: {sorted(collisions)[:3]}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        for row in base_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        for _ in range(args.repeat_extra):
            for row in extra_rows:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "base_rows": len(base_rows),
                "extra_rows_per_repeat": len(extra_rows),
                "repeat_extra": args.repeat_extra,
                "output_rows": len(base_rows) + len(extra_rows) * args.repeat_extra,
                "base_groups": len(base_groups),
                "extra_groups": len(extra_groups),
                "output": str(output_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
