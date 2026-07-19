#!/usr/bin/env bash
# Generates existing_indexes.md from the live dvdrental catalog; never hand-maintain that file.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONTAINER_NAME="${PG_CONTAINER_NAME:-pg-autotune-rl}"
OUT="$ROOT/benchmarks/dvdrental/existing_indexes.md"

{
  echo '# Existing DVD Rental indexes'
  echo
  echo 'Generated from `pg_indexes` by `generate_existing_indexes.sh`. Regenerate after any schema change.'
  echo
  echo '| Table | Index name | Column(s) | Definition |'
  echo '| --- | --- | --- | --- |'
  docker exec "$CONTAINER_NAME" psql -U postgres -d dvdrental -At -F '|' -c "SELECT tablename, indexname, regexp_replace(indexdef, '^.* USING [^ ]+ \\((.*)\\)( WHERE .*)?$', '\\1'), replace(indexdef, '|', '\\|') FROM pg_indexes WHERE schemaname = 'public' ORDER BY tablename, indexname;"
} > "$OUT"
