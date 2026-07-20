#!/usr/bin/env bash
# Runs one Phase 0 pgbench SQL script and prints only the requested metrics JSON to stdout.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CONTAINER_NAME="${PG_CONTAINER_NAME:-pg-autotune-rl}"
SCRIPT_NAME="${1:?Usage: run_pgbench.sh <workload.sql> [clients] [seconds]}"
CLIENTS="${2:-4}"
SECONDS="${3:-30}"
WORKLOAD_DIR="$ROOT/benchmarks/dvdrental/workload"
SCRIPT_PATH="$WORKLOAD_DIR/$SCRIPT_NAME"
SAMPLES="$WORKLOAD_DIR/sample_values.csv"

[[ "$SCRIPT_NAME" != */* && -f "$SCRIPT_PATH" ]] || { echo "Unknown workload: $SCRIPT_NAME" >&2; exit 2; }
[[ -f "$SAMPLES" ]] || { echo "Missing sample_values.csv; run load_dvdrental.sh first." >&2; exit 2; }
docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1 || { echo "Run setup_docker_pg.sh first." >&2; exit 2; }

ROW="$(tail -n +2 "$SAMPLES" | awk 'BEGIN{srand()} {a[++n]=$0} END{if(n) print a[1+int(rand()*n)]}')"
IFS=, read -r CUSTOMER_ID STORE_ID OVERDUE_DAYS DAYS_BACK RESULT_LIMIT <<< "$ROW"
RUN_ID="phase0_$(date +%s)_$RANDOM"
(
  cd "$WORKLOAD_DIR"
  docker cp "$SCRIPT_NAME" "$CONTAINER_NAME:/tmp/$SCRIPT_NAME"
)
OUTPUT="$(docker exec "$CONTAINER_NAME" bash -ceu "rm -f /tmp/$RUN_ID*; pgbench -n -r -l -U postgres -d dvdrental -f /tmp/$SCRIPT_NAME -c $CLIENTS -T $SECONDS -D customer_id=$CUSTOMER_ID -D store_id=$STORE_ID -D overdue_days=$OVERDUE_DAYS -D days_back=$DAYS_BACK -D result_limit=$RESULT_LIMIT --log-prefix=/tmp/$RUN_ID" 2>&1)"
TPS="$(printf '%s\n' "$OUTPUT" | sed -nE 's/^tps = ([0-9.]+).*$/\1/p' | tail -1)"
AVG="$(printf '%s\n' "$OUTPUT" | sed -nE 's/^latency average = ([0-9.]+) ms$/\1/p' | tail -1)"
P95="$(docker exec "$CONTAINER_NAME" sh -c "awk 'NR > 0 { print \$3 }' /tmp/$RUN_ID* | sort -n | awk '{ a[NR] = \$1 } END { if (NR) { i = int((NR - 1) * 0.95) + 1; printf \"%.3f\", a[i] / 1000 } }'")"
docker exec "$CONTAINER_NAME" bash -c "rm -f /tmp/$RUN_ID* /tmp/$SCRIPT_NAME" >/dev/null
[[ -n "$TPS" && -n "$AVG" && -n "$P95" ]] || { echo "Unable to parse pgbench output:" >&2; echo "$OUTPUT" >&2; exit 1; }
printf '{"tps": %s, "avg_latency_ms": %s, "p95_latency_ms": %s}\n' "$TPS" "$AVG" "$P95"
