#!/usr/bin/env bash
# Placeholder for future dvdrental loading.
#!/usr/bin/env bash
# Loads Neon's official DVD Rental archive, creates Phase 0 extensions, and writes a clean snapshot.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONTAINER_NAME="${PG_CONTAINER_NAME:-pg-autotune-rl}"
ARCHIVE_URL="https://neon.com/postgresqltutorial/dvdrental.zip"
WORK_DIR="${TMPDIR:-/tmp}/pg-autotune-dvdrental"
ARCHIVE="$WORK_DIR/dvdrental.zip"
DUMP_PATH="$ROOT/benchmarks/dvdrental/dvdrental_clean.dump"

command -v docker >/dev/null || { echo "Docker Desktop is required." >&2; exit 1; }
command -v curl >/dev/null || { echo "curl is required (included with modern Windows/Git Bash)." >&2; exit 1; }
command -v unzip >/dev/null || { echo "unzip is required; Git Bash includes it." >&2; exit 1; }
docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1 || { echo "Run scripts/setup_docker_pg.sh first." >&2; exit 1; }

rm -rf "$WORK_DIR"
mkdir -p "$WORK_DIR"
trap 'rm -rf "$WORK_DIR"' EXIT

curl --fail --location --retry 3 --output "$ARCHIVE" "$ARCHIVE_URL"
unzip -q "$ARCHIVE" -d "$WORK_DIR"

TAR_FILE="$(find "$WORK_DIR" -maxdepth 2 -type f -name 'dvdrental.tar' -print -quit)"
[ -n "$TAR_FILE" ] || { echo "The Neon archive did not contain dvdrental.tar." >&2; exit 1; }

docker exec "$CONTAINER_NAME" dropdb -U postgres --if-exists dvdrental
docker exec "$CONTAINER_NAME" createdb -U postgres dvdrental
docker cp "$TAR_FILE" "$CONTAINER_NAME:/tmp/dvdrental.tar"
docker exec "$CONTAINER_NAME" sh -c 'pg_restore -v -U postgres -d dvdrental /tmp/dvdrental.tar'
docker exec "$CONTAINER_NAME" rm -f /tmp/dvdrental.tar
docker exec "$CONTAINER_NAME" psql -v ON_ERROR_STOP=1 -U postgres -d dvdrental -c 'CREATE EXTENSION IF NOT EXISTS pg_stat_statements; CREATE EXTENSION IF NOT EXISTS hypopg;' >/dev/null

# Snapshot immediately after the restore/extensions, before any optional data inflation.
docker exec "$CONTAINER_NAME" pg_dump -U postgres -Fc -d dvdrental -f /tmp/dvdrental_clean.dump
docker cp "$CONTAINER_NAME:/tmp/dvdrental_clean.dump" "$DUMP_PATH"
docker exec "$CONTAINER_NAME" rm -f /tmp/dvdrental_clean.dump

# Values are sampled from the loaded database; the runner selects one afresh for each pgbench invocation.
{
  echo 'customer_id,store_id,overdue_days,days_back,result_limit'
  docker exec "$CONTAINER_NAME" psql -U postgres -d dvdrental -At -F ',' -c "SELECT customer_id, ((customer_id - 1) % 2) + 1, 7 + ((customer_id - 1) % 21), 30 + ((customer_id - 1) % 61), 5 + ((customer_id - 1) % 16) FROM customer ORDER BY customer_id;"
} > "$ROOT/benchmarks/dvdrental/workload/sample_values.csv"

bash "$ROOT/benchmarks/dvdrental/generate_existing_indexes.sh"
echo "Loaded Neon DVD Rental and wrote $DUMP_PATH"