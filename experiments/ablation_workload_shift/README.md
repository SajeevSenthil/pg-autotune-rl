# Workload-shift ablation

Question: how does a fixed agent/training setup respond when workload changes? Independent variable: workload condition (`pre_shift` lookup rentals, then `post_shift` overdue payments); all training settings, snapshot, action space and seed are fixed. Output columns are `episode,condition,avg_latency_ms,tps,cpu_pct,mem_pct,raw_reward,calibrated_reward`. Example: `python experiments/ablation_workload_shift/run.py --episodes 4 --dry-run`. `_dry_run` rows are deterministic smoke data, not measurements.
