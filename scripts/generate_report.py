"""Render comparison and reward-convergence plots from experiment CSV files."""
from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
def main() -> None:
    root=Path("experiments"); results=root/"results.csv"
    if results.exists():
        data=pd.read_csv(results); data.plot.bar(x="setup",y=["avg_latency_ms","tps"],subplots=True,layout=(1,2),legend=False); plt.tight_layout(); plt.savefig(root/"final_comparison.png"); plt.close()
    traces=list(Path("logs").glob("*/reward_trace.csv"))
    if traces:
        for trace in traces:
            data=pd.read_csv(trace); plt.plot(data["episode"],data["raw_reward"],label=f"{trace.parent.name} raw"); plt.plot(data["episode"],data["calibrated_reward"],label=f"{trace.parent.name} calibrated")
        plt.legend(); plt.xlabel("episode"); plt.ylabel("reward"); plt.tight_layout(); plt.savefig(root/"reward_convergence.png"); plt.close()
if __name__=="__main__": main()
