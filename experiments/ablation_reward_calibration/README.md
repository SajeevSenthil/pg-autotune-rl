# Reward-calibration ablation

Question: does RiVER rank calibration differ from naive z-score calibration? Independent variable: calibration; backbone, GRPO, action space, snapshot, workload and seed are fixed. Output columns are `episode,condition,avg_latency_ms,tps,cpu_pct,mem_pct,raw_reward,calibrated_reward`. Example: `python experiments/ablation_reward_calibration/run.py --episodes 4 --dry-run`. Dry-run rows are labeled `_dry_run` and are deterministic infrastructure smoke data, not experimental results.
