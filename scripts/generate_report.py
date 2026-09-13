"""Render the plan.md comparison figures from validated real experiment outputs."""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.evaluation_pipeline import classify_results, discover_real_results


def generate_reports(experiments_root: str | Path = "experiments", output_dir: str | Path | None = None) -> list[Path]:
    """Create only plots whose real, provenanced source results are available."""
    import matplotlib.pyplot as plt
    root = Path(experiments_root); destination = Path(output_dir) if output_dir else root / "reports"
    files, _ = discover_real_results(root)
    methods = classify_results(files)
    destination.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    def save(fig: object, name: str) -> None:
        fig.suptitle(f"REAL source data | {timestamp}", fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, .9)); target = destination / name
        fig.savefig(target); plt.close(fig); generated.append(target)

    available = [(name, record) for name, record in methods.items() if record.get("status") != "MISSING"]
    for metric, filename, title, ylabel in (("tps", "tps_comparison.png", "TPS comparison", "TPS"), ("avg_latency_ms", "avg_latency_comparison.png", "Average latency comparison", "ms"), ("p95_latency_ms", "p95_latency_comparison.png", "P95 latency comparison", "ms")):
        points = [(name, value[metric]) for name, value in available if value.get(metric) is not None]
        if points:
            fig, ax = plt.subplots(figsize=(9, 4)); ax.bar([p[0] for p in points], [p[1] for p in points])
            ax.set(title=title, ylabel=ylabel); ax.tick_params(axis="x", rotation=25); save(fig, filename)

    calibration = [(name, value) for name, value in available if name in ("Qwen + RiVER", "Qwen + Naive calibration")]
    backbones = [(name, value) for name, value in available if name in ("Qwen + RiVER", "GLM + RiVER")]
    for pairs, filename, title in ((calibration, "river_vs_naive.png", "RiVER vs Naive calibration"), (backbones, "qwen_vs_glm.png", "Qwen vs GLM")):
        points = [(n, r["reward"]) for n, r in pairs if r.get("reward") is not None]
        if len(points) == 2:
            fig, ax = plt.subplots(); ax.bar([p[0] for p in points], [p[1] for p in points]); ax.set(title=title, ylabel="reward"); ax.tick_params(axis="x", rotation=20); save(fig, filename)

    traces = [(item.path, item.rows) for item in files if "episode" in item.rows[0]]
    for selector, filename, title in ((lambda p, r: "ablation_reward_calibration" in p.as_posix(), "reward_convergence.png", "Reward convergence"), (lambda p, r: "ablation_llm_backbone" in p.as_posix(), "qwen_vs_glm_convergence.png", "Qwen vs GLM convergence"), (lambda p, r: "ablation_workload_shift" in p.as_posix(), "workload_shift_comparison.png", "Workload-shift comparison")):
        selected = [(p, r) for p, r in traces if selector(p, r)]
        if selected:
            fig, ax = plt.subplots()
            for path, rows in selected:
                label = rows[0].get("condition") or path.stem
                ax.plot([float(row["episode"]) for row in rows], [float(row["calibrated_reward"]) for row in rows], label=label)
            ax.set(title=title, xlabel="episode", ylabel="calibrated reward"); ax.legend(); save(fig, filename)
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--experiments-root", default="experiments"); parser.add_argument("--output-dir")
    args = parser.parse_args()
    try:
        generated = generate_reports(args.experiments_root, args.output_dir)
    except ImportError as exc:
        raise SystemExit("Report generation requires the project matplotlib dependency; install the project dependencies first.") from exc
    print("Generated REAL-data figures:", *generated, sep="\n")


if __name__ == "__main__": main()
