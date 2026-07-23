# pg-autotune-rl

RiVER-DB is a PostgreSQL tuning research environment: it restores a `dvdrental`
snapshot, executes a validated tuning action, benchmarks a real pgbench workload, and
scores the transition with normalized raw and rank-calibrated rewards.

Run `scripts/setup_docker_pg.sh`, then `benchmarks/dvdrental/load_dvdrental.sh` before
using the environment. Training requires either `DASHSCOPE_API_KEY` (Qwen) or
`ZHIPUAI_API_KEY` (GLM). Both APIs are inference adapters; fine-tuning needs a local
trainable policy implementation or a provider training endpoint.
