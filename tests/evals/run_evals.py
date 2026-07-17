"""Run the eval suite against the two Copilot agents and write results to CSV.

For every (agent, case) it shells out to the example agent as a subprocess,
captures the machine-readable `[answer]` and `[usage]` lines, grades the answer
against the case's expected patterns, and records the run. Each pair runs
exactly once.

    uv run --group examples python tests/evals/run_evals.py

Options:
    --out PATH    output CSV, default tests/evals/results.csv
    --model NAME  COPILOT_MODEL for both agents, default from env or gpt-5-mini
    --agent NAME  only run these agents (repeatable); default runs all
    --case ID     only run these cases (repeatable); default runs all
    --update      merge into an existing --out CSV, replacing rows with the
                  same (agent, case_id), instead of overwriting the file

Re-running a case that failed transiently, without redoing the whole suite:

    uv run --group examples python tests/evals/run_evals.py \
        --agent pipeline --case ada_liked_course_instructors --update

Both agents run with the SAME model so the only variable is pipeline vs. flat
tools. Requires Copilot auth (see the example docstrings).
"""

import argparse
import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from cases import CASES, grade  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]

# label -> example script, relative to the repo root
AGENTS = {
    "pipeline": "examples/pipeline_agent_copilot.py",
    "tools": "examples/tools_agent_copilot.py",
}

ANSWER_RE = re.compile(r"^\[answer\] (.*)$", re.MULTILINE)
USAGE_RE = re.compile(
    r"\[usage\] (?:mode=\S+ )?tool_calls=(\d+) input_tokens=(\d+) "
    r"output_tokens=(\d+) total_tokens=(\d+)"
)


def run_one(script: str, prompt: str, model: str) -> dict:
    """Invoke an agent subprocess and parse its answer + usage."""
    env = {**os.environ, "PYTHONPATH": "src", "COPILOT_MODEL": model}
    cmd = ["uv", "run", "--group", "examples", "python", script, prompt]

    start = time.monotonic()
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    latency = time.monotonic() - start

    out = proc.stdout
    answers = ANSWER_RE.findall(out)
    answer = answers[-1] if answers else ""
    usage = USAGE_RE.search(out)

    result = {
        "answer": answer,
        "tool_calls": int(usage.group(1)) if usage else 0,
        "input_tokens": int(usage.group(2)) if usage else 0,
        "output_tokens": int(usage.group(3)) if usage else 0,
        "total_tokens": int(usage.group(4)) if usage else 0,
        "latency_s": round(latency, 2),
        "ok": proc.returncode == 0 and usage is not None,
        "stderr": proc.stderr[-500:] if proc.returncode != 0 else "",
    }
    return result


def merge_rows(out_path: Path, new_rows: list[dict]) -> list[dict]:
    """Overlay new_rows onto the CSV at out_path, keyed by (agent, case_id).

    Existing rows keep their position; matching rows are replaced in place and
    genuinely new ones are appended.
    """
    with out_path.open() as fh:
        existing = list(csv.DictReader(fh))

    by_key = {(r["agent"], r["case_id"]): r for r in new_rows}
    merged = []
    for row in existing:
        key = (row["agent"], row["case_id"])
        merged.append(by_key.pop(key, row))
    merged.extend(by_key.values())
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(Path(__file__).parent / "results.csv"))
    parser.add_argument(
        "--model", default=os.getenv("COPILOT_MODEL", "gpt-5-mini")
    )
    parser.add_argument(
        "--agent",
        choices=sorted(AGENTS),
        action="append",
        help="only run these agents (repeatable); default runs all",
    )
    parser.add_argument(
        "--case",
        choices=[c.id for c in CASES],
        action="append",
        help="only run these cases (repeatable); default runs all",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="merge into an existing --out CSV, replacing rows with the same "
        "(agent, case_id) and keeping their original order, instead of "
        "overwriting the whole file",
    )
    args = parser.parse_args()

    agents = {label: AGENTS[label] for label in (args.agent or AGENTS)}
    cases = [c for c in CASES if c.id in args.case] if args.case else CASES

    rows = []
    total = len(agents) * len(cases)
    done = 0
    for agent_label, script in agents.items():
        for case in cases:
            done += 1
            print(f"[{done}/{total}] {agent_label} / {case.id}...", flush=True)
            try:
                res = run_one(script, case.prompt, args.model)
            except subprocess.TimeoutExpired:
                print("    TIMEOUT")
                res = {
                    "answer": "",
                    "tool_calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "latency_s": 300.0,
                    "ok": False,
                    "stderr": "timeout",
                }

            correct = res["ok"] and grade(case, res["answer"])
            if not res["ok"]:
                print(f"    FAILED: {res['stderr'][:200]}")
            else:
                mark = "OK " if correct else "WRONG"
                print(
                    f"    {mark} tool_calls={res['tool_calls']} "
                    f"total_tokens={res['total_tokens']} "
                    f"latency={res['latency_s']}s :: {res['answer'][:80]}"
                )

            rows.append(
                {
                    "agent": agent_label,
                    "model": args.model,
                    "case_id": case.id,
                    "correct": int(correct),
                    "tool_calls": res["tool_calls"],
                    "input_tokens": res["input_tokens"],
                    "output_tokens": res["output_tokens"],
                    "total_tokens": res["total_tokens"],
                    "latency_s": res["latency_s"],
                    "answer": res["answer"],
                }
            )

    out_path = Path(args.out)
    if args.update and out_path.exists():
        rows = merge_rows(out_path, rows)

    with out_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
