"""Plot eval results: pipeline agent vs. flat-tools agent, side by side.

    uv run --with matplotlib python tests/evals/plot_evals.py
    uv run --with matplotlib python tests/evals/plot_evals.py --in results.csv --out results.png

Produces a 3-panel bar chart comparing the two agents on accuracy, mean tool
calls, and mean total tokens (means taken over all runs).

Latency is recorded in the CSV but deliberately not plotted: it is dominated by
decode time, which both agents spend near-equally, so at one run per case the
between-agent difference is well inside run-to-run noise.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
AGENT_ORDER = ["pipeline", "tools"]
COLORS = {"pipeline": "#4C78A8", "tools": "#F58518"}


def load(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def aggregate(rows: list[dict]) -> dict[str, dict]:
    by_agent: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_agent[row["agent"]].append(row)

    stats = {}
    for agent, agent_rows in by_agent.items():
        n = len(agent_rows)
        stats[agent] = {
            "accuracy": 100.0 * mean([int(r["correct"]) for r in agent_rows]),
            "tool_calls": mean([float(r["tool_calls"]) for r in agent_rows]),
            "total_tokens": mean([float(r["total_tokens"]) for r in agent_rows]),
            "latency_s": mean([float(r["latency_s"]) for r in agent_rows]),
            "n": n,
        }
    return stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_path", default=str(HERE / "results.csv"))
    parser.add_argument("--out", default=str(HERE / "results.png"))
    args = parser.parse_args()

    rows = load(Path(args.in_path))
    stats = aggregate(rows)
    agents = [a for a in AGENT_ORDER if a in stats]

    panels = [
        ("accuracy", "Accuracy (%)", "%.0f"),
        ("tool_calls", "Mean tool calls", "%.1f"),
        ("total_tokens", "Mean total tokens", "%.0f"),
    ]

    fig, axes = plt.subplots(1, len(panels), figsize=(11.5, 4.5))
    model = rows[0]["model"] if rows else ""
    n_runs = stats[agents[0]]["n"] if agents else 0
    fig.suptitle(
        f"pipeline vs. flat tools  —  model={model}, {n_runs} runs/agent",
        fontsize=14,
        fontweight="bold",
    )

    labels = [f"{a}\n(n={stats[a]['n']})" for a in agents]
    colors = [COLORS.get(a, "#888888") for a in agents]

    for ax, (key, title, fmt) in zip(axes, panels):
        values = [stats[a][key] for a in agents]
        bars = ax.bar(labels, values, color=colors, width=0.6)
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=0.18)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                fmt % value,
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
            )

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path = Path(args.out)
    fig.savefig(out_path, dpi=130)
    print(f"Wrote {out_path}")

    print("\nSummary:")
    for agent in agents:
        s = stats[agent]
        print(
            f"  {agent:9s} acc={s['accuracy']:5.1f}%  "
            f"tool_calls={s['tool_calls']:4.1f}  "
            f"tokens={s['total_tokens']:8.0f}  "
            f"latency={s['latency_s']:5.1f}s  (n={s['n']})"
        )


if __name__ == "__main__":
    main()
