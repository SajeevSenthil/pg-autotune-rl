# LLM-backbone ablation

Question: does the backbone change outcomes? Independent variable: Qwen versus GLM; GRPO, RiVER calibration, action space, environment, workload, seed and training settings are fixed. Both result directories use `episode,condition,avg_latency_ms,tps,cpu_pct,mem_pct,raw_reward,calibrated_reward`. Example: `python experiments/ablation_llm_backbone/run.py --episodes 4 --dry-run`. Dry-run rows are explicitly labeled and never represent provider output.
