"""Reproduce the remaining prompt comparisons sequentially with the project env."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent


def write(value: Any) -> None:
    (ROOT / "queue_status.json").write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    pending = ROOT / "full_precision_v2_rootenv" / "manifest.json"
    deadline = time.monotonic() + 1800
    while json.loads(pending.read_text(encoding="utf-8")).get("status") != "complete":
        if time.monotonic() > deadline:
            raise TimeoutError("The first full run has not completed")
        time.sleep(2)
    jobs = [
        ("full_attribution_v2", "names_attribution_v2", False),
        ("full_current_control", None, False),
        ("regression_precision_v2", "names_precision_v2", True),
        ("regression_attribution_v2", "names_attribution_v2", True),
        ("regression_current_control", None, True),
    ]
    statuses: list[dict[str, Any]] = []
    for name, prompt, regression in jobs:
        script = (
            "scripts/run_extraction_regressions.py" if regression
            else "scripts/run_summary_experiment.py"
        )
        command = [
            sys.executable, "-c",
            "from dotenv import load_dotenv; import runpy; "
            f"load_dotenv('.env'); runpy.run_path('{script}', run_name='__main__')",
            "--run-dir", str(ROOT / name), "--chunk-size", "6000",
            "--overlap", "250", "--concurrency", "200",
        ]
        if regression:
            command.extend([
                "--report",
                str(PROJECT.parent / "ideas" / "prompt_revision_20261102" / f"{name}.json"),
            ])
        else:
            command.extend(["--chapters", "30", "--summary-interval", "10"])
        if prompt:
            command.extend([
                "--names-prompt",
                f"tools/preprocess_book/prompts/variants/{prompt}.txt",
            ])
        row: dict[str, Any] = {"run": name, "status": "running", "command": command}
        statuses.append(row)
        write(statuses)
        with (ROOT / f"{name}.console.log").open("w", encoding="utf-8") as stream:
            result = subprocess.run(
                command, cwd=PROJECT, stdout=stream, stderr=subprocess.STDOUT,
                check=False,
            )
        row.update(exit_code=result.returncode, status="complete" if result.returncode == 0 else "failed")
        write(statuses)
        print(json.dumps({"run": name, "exit_code": result.returncode}), flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
