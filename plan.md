# plan.md — pg-autotune-rl

## Purpose of this document

This file is a build plan meant to be handed to a coding agent (e.g. Claude Code) as the
task specification. Follow the phases in order. Each phase has a goal, concrete files to
create, function/class signatures to implement, and a "Definition of Done" checklist.
Do not skip ahead to later phases before a phase's Definition of Done is satisfied —
each phase depends on the previous one actually working end to end, not just existing
as stub code.

If any instruction here is ambiguous, prefer the simplest implementation that still
satisfies the Definition of Done, and leave a `# TODO(plan): ...` comment explaining
the simplification rather than blocking on it.

---

## 0. Project summary (read first, keep in mind for every phase)

**What we're building:** an LLM-based reinforcement learning agent ("RiVER-DB") that
observes the live state of a PostgreSQL database and proposes tuning actions (create/drop
index, adjust cache size, partition a table, enable/disable parallel execution, create a
materialized view, VACUUM, ANALYZE, or no-op). Each action is actually executed against a
real PostgreSQL instance, a workload is re-run, and the resulting performance change
(latency, throughput, CPU, memory, disk I/O) becomes the reward. Instead of feeding the
raw reward directly into training, we apply RiVER-style rank-induced calibration across a
group of candidate actions sampled for the same state, then train with GRPO (and PPO as a
second optimizer for comparison).

**Database & data:** PostgreSQL, using the Neon "DVD Rental" sample database
(`dvdrental` — tables: customer, film, rental, payment, staff, store, inventory, actor,
category, etc.). This schema does NOT ship a workload generator, so we author our own
SQL queries and replay them with `pgbench -f`.

**Models under comparison:** Qwen and GLM as the LLM policy backbone. Everything in the
codebase must be backbone-agnostic (swap-in via config), with Qwen and GLM as the two
concrete implementations.

**Budget constraint:** ~$300 total compute. This means: small models (prefer instruction-
tuned models in the 7B–14B range, quantized if needed, or hosted API calls billed per
token — pick whichever is cheaper and note the choice in `README.md`), small GRPO group
sizes (start at k=3–4 candidates per state, not 8+), a modest number of training episodes,
and the `dvdrental` DB kept small (do not run `inflate_data.sql` beyond ~20x by default).

**Core research question the code must be able to answer, at the end:**
Does RiVER's rank-induced reward calibration (validated originally on stateless coding
tasks) improve training stability/final performance when applied to this stateful,
side-effecting database-tuning environment, compared to raw execution-score reward —
and is that effect consistent across both the Qwen and GLM backbones?

Every phase below exists to make that question answerable with real numbers, not to
build unrelated infrastructure. If you find yourself building something that doesn't
serve this question, stop and reconsider.

---

## 1. Repository scaffold

Create the full directory structure below as empty files with a one-line docstring/comment
describing their purpose (do not implement logic yet — this phase is scaffolding only).

```
pg-autotune-rl/
├── README.md
├── LICENSE
├── requirements.txt
├── pyproject.toml
├── configs/
│   ├── env.yaml
│   ├── reward_weights.yaml
│   ├── train_ppo.yaml
│   ├── train_grpo.yaml
│   └── models/
│       ├── qwen.yaml
│       └── glm.yaml
├── envs/
│   ├── __init__.py
│   ├── postgres_env.py
│   ├── state_builder.py
│   ├── action_space.py
│   └── db_snapshot.py
├── benchmarks/
│   └── dvdrental/
│       ├── load_dvdrental.sh
│       ├── inflate_data.sql
│       ├── existing_indexes.md
│       └── workload/
│           ├── lookup_customer_rentals.sql
│           ├── revenue_by_store.sql
│           ├── overdue_payments.sql
│           ├── top_rented_films.sql
│           └── run_pgbench.sh
├── reward/
│   ├── raw_score.py
│   └── river_calibration.py
├── agent/
│   ├── policies/
│   │   ├── base_policy.py
│   │   ├── qwen_policy.py
│   │   └── glm_policy.py
│   ├── ppo_trainer.py
│   ├── grpo_trainer.py
│   └── rollout_buffer.py
├── baselines/
│   ├── default_postgres.py
│   ├── rule_based.py
│   └── ottertune_style.py
├── data/
│   └── schemas/
├── experiments/
│   ├── ablation_reward_calibration/
│   ├── ablation_llm_backbone/
│   │   ├── qwen_results/
│   │   └── glm_results/
│   └── ablation_workload_shift/
├── scripts/
│   ├── setup_docker_pg.sh
│   ├── run_training.py
│   ├── evaluate.py
│   └── generate_report.py
├── notebooks/
│   └── analysis.ipynb
├── logs/
│   ├── qwen/
│   └── glm/
├── checkpoints/
│   ├── qwen/
│   └── glm/
├── docs/
│   ├── literature_review.md
│   ├── problem_formulation.md
│   ├── rl_formulation.md
│   └── architecture_diagram.png
└── tests/
    ├── test_env.py
    ├── test_reward.py
    ├── test_actions.py
    └── test_policies.py
```

**Definition of Done (Phase 1):** `tree pg-autotune-rl` matches the structure above;
`pip install -e .` (or `pip install -r requirements.txt`) succeeds with no missing
package errors for: `gymnasium`, `psycopg2-binary`, `pyyaml`, `numpy`, `pandas`,
`matplotlib`, plus whatever SDK/client library Qwen and GLM require for inference.

---

## 2. Phase 0 — Database environment (must work standalone before any RL code)

**Goal:** a Dockerized PostgreSQL instance loaded with `dvdrental`, restorable to a clean
snapshot on demand, with `hypopg` installed for cheap hypothetical-index cost estimation.

1. `scripts/setup_docker_pg.sh`: pulls a `postgres:16` image, starts a container, installs
   the `hypopg` extension, exposes port 5432.
2. `benchmarks/dvdrental/load_dvdrental.sh`: downloads/restores the Neon dvdrental dump
   into the running container; takes a `pg_dump` snapshot immediately after loading and
   saves it to `benchmarks/dvdrental/dvdrental_clean.dump` — this is the file
   `envs/db_snapshot.py` will restore from on every `env.reset()`.
3. `benchmarks/dvdrental/existing_indexes.md`: run `\d` on every table, record every
   existing index in a markdown table (table, column(s), index name). This file is
   read by `envs/action_space.py` at runtime to prevent the policy from "creating" an
   index that already exists (which would be a wasted/no-op action and pollute reward
   signal).
4. `benchmarks/dvdrental/inflate_data.sql`: a parameterized script (default multiplier
   ×10) that duplicates rows in `rental` and `payment` via `generate_series` to reach a
   scale where index/cache decisions produce measurable (not noise-level) latency
   differences. Document the chosen multiplier and why in a comment at the top of the file.
5. `benchmarks/dvdrental/workload/*.sql`: implement the four queries already drafted
   (customer rental lookup, revenue by store, overdue payments, top rented films) as
   parameterized pgbench scripts using `:customer_id` style placeholders with a
   companion CSV/array of realistic sample values (drawn from actual data in the table,
   not hardcoded IDs that may not exist).
6. `benchmarks/dvdrental/workload/run_pgbench.sh`: wraps
   `pgbench -f <script> -c <clients> -T <seconds> -r dvdrental`, parses pgbench's
   output (latency, tps) into a small JSON blob, e.g.
   `{"tps": 412.3, "avg_latency_ms": 24.1, "p95_latency_ms": 61.0}`.

**Definition of Done (Phase 0):** Running `setup_docker_pg.sh` then `load_dvdrental.sh`
then `workload/run_pgbench.sh lookup_customer_rentals.sql` produces a real JSON result
with non-zero tps, on an unmodified `dvdrental` DB. Running it twice in a row with a
snapshot restore in between produces results within normal run-to-run variance (no drift
from state not being properly reset).

---

## 3. Phase 1 — RL environment (state, action, transition)

**Goal:** implement the MDP mechanics as a Gymnasium-style environment, independent of any
LLM or training code. This phase should be fully testable by having a human/script pick
actions manually.

### `envs/action_space.py`
Define the action space as a list of parameterized action templates:
```python
ACTIONS = [
    {"type": "create_index", "params": ["table", "column"]},
    {"type": "drop_index", "params": ["index_name"]},
    {"type": "partition_table", "params": ["table", "key_column"]},
    {"type": "set_cache_size", "params": ["delta_mb"]},
    {"type": "toggle_parallel_execution", "params": ["enabled"]},
    {"type": "create_materialized_view", "params": ["name", "query"]},
    {"type": "vacuum", "params": ["table"]},
    {"type": "analyze", "params": ["table"]},
    {"type": "no_op", "params": []},
]
```
Implement `get_valid_actions(state) -> list[dict]` that filters out invalid actions
(e.g. `create_index` on a column that already has one, per `existing_indexes.md`) and
`execute_action(conn, action: dict) -> None` that runs the actual SQL/`ALTER SYSTEM`
command against the live connection. Use `hypopg_create_index()` for a cheap "what-if"
mode used during GRPO group scoring (Phase 3), and only physically apply the winning
action with a real `CREATE INDEX`.

### `envs/state_builder.py`
Implement `build_state(conn) -> dict` returning: current indexes (from `pg_indexes`),
table row-count estimates (from `pg_stat_user_tables`), recent query frequency (from
`pg_stat_statements`, ordered by calls), cache hit ratio (from `pg_statio_user_tables`),
and the last k `run_pgbench.sh` result JSONs. Also implement `state_to_prompt(state) -> str`
that serializes this dict into a compact natural-language description for the LLM policy
(this is the actual text the LLM will see — keep it short, prefer bullet points over raw
JSON dumps, and cap it at roughly 500–800 tokens so it stays cheap across both models).

### `envs/db_snapshot.py`
`reset_to_snapshot(container_name, dump_path)` — restores the clean dvdrental dump,
ensuring every episode starts from identical state.

### `envs/postgres_env.py`
A Gymnasium-style class:
```python
class PostgresEnv(gym.Env):
    def reset(self) -> dict: ...          # restores snapshot, returns initial state
    def step(self, action: dict) -> tuple[dict, float, bool, dict]:
        # execute_action -> run_pgbench workload -> raw_score.compute(...) -> return
        ...
```
`step` must return the *raw* reward here (Phase 2 handles calibration separately, at the
GRPO group level, not inside the environment).

**Definition of Done (Phase 1):** a short manual script
(`python -c "from envs.postgres_env import PostgresEnv; ..."`) that resets the env,
manually executes a `create_index` action on a column confirmed missing an index in
`existing_indexes.md`, and prints a state/reward pair showing a real latency change.

---

## 4. Phase 2 — Reward: raw score + RiVER calibration

### `reward/raw_score.py`
```python
def raw_score(before_metrics: dict, after_metrics: dict, weights: dict) -> float:
    # r_raw = w1*d_throughput - w2*d_latency - w3*d_cpu - w4*d_memory - w5*d_diskio
    ...
```
Weights loaded from `configs/reward_weights.yaml`. Normalize each delta (e.g. percent
change rather than absolute units) before weighting, so the weights themselves are
interpretable and not fighting unit-scale differences — note this is a *different* step
from RiVER calibration; this is just making the raw formula sane before calibration
sees it.

### `reward/river_calibration.py`
```python
def calibrate_group(raw_scores: list[float]) -> list[float]:
    # Input: raw_score() outputs for k candidate actions sampled for the SAME state.
    # Output: rank-induced, calibrated rewards for that same group, correcting for
    # scale dominance (don't let one instance's raw magnitude dominate) and frequency
    # dominance (don't let repeated near-duplicate mediocre actions suppress signal
    # from a rare high-quality action).
    # Implement per the RiVER paper's calibration procedure (arXiv:2606.27369):
    # 1. rank the k raw scores within the group
    # 2. map rank -> a bounded, monotonic reward value (not raw z-score normalization)
    # 3. return calibrated rewards in the same order as the input
    ...
```
Also implement `calibrate_naive(raw_scores) -> list[float]` doing plain mean/std
normalization (`(r_i - mean) / std`) — this is the "raw reward" condition used in the
reward-calibration ablation (Phase 6), so both must exist side by side, not just RiVER's
version.

**Definition of Done (Phase 2):** `tests/test_reward.py` passes, covering: (a) raw_score
correctly weights a synthetic before/after metrics dict, (b) calibrate_group produces
different output than calibrate_naive on a deliberately skewed synthetic group (one huge
outlier score + several near-identical small scores), demonstrating the scale/frequency
correction actually does something measurable.

---

## 5. Phase 3 — Policy backbones (Qwen and GLM)

### `agent/policies/base_policy.py`
```python
class BasePolicy:
    def propose_actions(self, state_prompt: str, k: int) -> list[dict]:
        """Return k candidate actions (for GRPO group sampling) as parsed action dicts
        matching envs/action_space.py's ACTIONS schema. Must validate/repair malformed
        LLM output before returning (retry once, then fall back to no_op)."""
        raise NotImplementedError

    def update(self, batch): ...  # applied by the trainer, not called directly here
```

### `agent/policies/qwen_policy.py` and `agent/policies/glm_policy.py`
Each implements `BasePolicy` using that model's inference API/local weights. Both must:
- Use a shared prompt template (defined once, in `agent/policies/base_policy.py`, not
  duplicated per model) that includes: the state description, the list of valid actions
  from `get_valid_actions`, and an explicit instruction to output one action in a fixed
  JSON schema.
- Parse the model's raw text output into the `action_space.py` schema; log any parse
  failures to `logs/<model>/parse_failures.jsonl` for later debugging — do not silently
  drop them.
- Read model-specific settings (endpoint/weights path, temperature, max tokens) from
  `configs/models/qwen.yaml` / `glm.yaml` respectively, not hardcoded in the policy file.

**Definition of Done (Phase 3):** `tests/test_policies.py` passes for both models:
given a fixed sample state prompt, each policy returns `k` syntactically valid actions
that pass `action_space.py`'s validity check, without executing anything against the DB
(mock/stub the DB call in this test).

---

## 6. Phase 4 — Trainers (GRPO primary, PPO for comparison)

### `agent/rollout_buffer.py`
Stores `(state, action, raw_reward, calibrated_reward, log_prob)` tuples grouped by
episode and by GRPO group.

### `agent/grpo_trainer.py`
For each state in a training batch:
1. Sample `k` candidate actions from the policy (`propose_actions`).
2. Use `hypopg` where possible to cheaply estimate outcomes for all `k` candidates
   without physically applying most of them (see Phase 0/1's hypopg note) — only the
   action actually selected for the trajectory gets a real `env.step()` execution.
3. Compute `raw_score` for each candidate, then `river_calibration.calibrate_group`
   across the group of `k`.
4. Compute advantage `A_i = r_calibrated_i - mean(r_calibrated group)`.
5. Apply the clipped policy-gradient update:
   `L(θ) = E[min(ratio_i * A_i, clip(ratio_i, 1-ε, 1+ε) * A_i)]`.

Read `k`, `ε`, learning rate, and episode count from `configs/train_grpo.yaml`.

### `agent/ppo_trainer.py`
Standard single-trajectory PPO with a learned value/critic head, used only as the
second optimizer in the "does the optimizer matter, independent of calibration" check —
keep this simpler than the GRPO trainer; it does not need group sampling.

**Definition of Done (Phase 4):** a 5–10 episode smoke-training run
(`python scripts/run_training.py --model qwen --trainer grpo --episodes 5 --dry-run`)
completes without crashing, produces a non-empty `logs/qwen/reward_trace.csv` with a
row per episode, and the calibrated reward column differs from the raw reward column
(sanity check that calibration is actually being applied, not bypassed).

---

## 7. Phase 5 — Baselines

- `baselines/default_postgres.py`: no-op agent; just runs the workload against the
  untouched snapshot and records metrics.
- `baselines/rule_based.py`: hardcoded heuristic, e.g. "if a column appears in a WHERE
  clause in `pg_stat_statements` more than N times and has no index, create one" — keep
  this genuinely simple; it exists as a weak baseline, not a competitor.
- `baselines/ottertune_style.py`: a minimal similarity-based recommender — maintain a
  small repository of (workload fingerprint → good known configuration) pairs and pick
  the nearest match by cosine similarity on query-frequency vectors. This does not need
  to reimplement OtterTune's full Bayesian-optimization pipeline — a defensible
  simplified version is fine, but note the simplification explicitly in a docstring.

**Definition of Done (Phase 5):** `scripts/evaluate.py --baseline default_postgres`,
`--baseline rule_based`, and `--baseline ottertune_style` each run to completion and
write a result row to `experiments/` in the same schema the trained agent's results use,
so they can be joined into one comparison table later.

---

## 8. Phase 6 — Experiments / ablations

Each subfolder in `experiments/` gets a `run.py` and a `README.md` stating exactly what
is held fixed and what varies (per `docs/rl_formulation.md`'s ablation descriptions):

- `ablation_reward_calibration/`: same policy (pick one backbone), same action space;
  train once with `calibrate_group` (RiVER) and once with `calibrate_naive` (raw/z-score).
  This is the central result — do not let this slip in priority behind the others.
- `ablation_llm_backbone/`: same trainer/reward setup, Qwen vs. GLM; results land in
  `qwen_results/` and `glm_results/` respectively as identically-shaped CSVs so they can
  be diffed directly.
- `ablation_workload_shift/`: same policy/reward, but the pgbench workload mix changes
  partway through training (e.g. switch which of the four `.sql` scripts dominates the
  replay mix at episode N/2) to test adaptation.

**Definition of Done (Phase 6):** each ablation's `run.py` executes end to end on a small
episode count and produces a CSV with columns: `episode, condition, avg_latency_ms, tps,
cpu_pct, mem_pct, raw_reward, calibrated_reward`.

---

## 9. Phase 7 — Evaluation, reporting, tests

- `scripts/evaluate.py`: loads results from all baselines + both trained agents (Qwen,
  GLM) and produces one final comparison table (the one to show the professor):
  `setup | avg_latency_ms | tps | cpu | mem`, plus the calibration-ablation numbers as a
  second table.
- `scripts/generate_report.py`: renders `notebooks/analysis.ipynb`-style plots to PNGs
  in `experiments/` — at minimum: (1) bar chart of final latency/throughput across all
  setups, (2) reward-vs-episode convergence curves for RiVER-calibrated vs. raw reward,
  (3) same convergence curves split by Qwen vs. GLM.
- `tests/test_env.py`, `test_reward.py`, `test_actions.py`, `test_policies.py`: keep
  these passing throughout — do not treat tests as a final cleanup step; run them after
  each phase.

**Definition of Done (Phase 7, and of the whole plan):** running `scripts/evaluate.py`
followed by `scripts/generate_report.py` from a clean checkout, after Phases 0–6 have
each been run at least once, produces the final comparison table and all three plots
described above without manual intervention.

---

## 10. Explicit non-goals (do not build these unless asked)

- No multi-DBMS support (PostgreSQL only).
- No production deployment/serving path for the trained policy.
- No custom UI/dashboard beyond the static plots in `experiments/`.
- No attempt to reproduce OtterTune's full Bayesian-optimization pipeline exactly —
  the simplified baseline in Phase 5 is sufficient and should be labeled as such.
- Do not scale `dvdrental` past a size that makes local iteration slow; the point is a
  fast, cheap RL loop within the ~$300 budget, not a large-scale benchmark.
