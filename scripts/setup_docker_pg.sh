#!/usr/bin/env bash
# Creates the PostgreSQL 16 container used by Phase 0.
# Prerequisites (Windows): Docker Desktop running, and Git Bash or WSL available from PowerShell.
set -euo pipefail

CONTAINER_NAME="${PG_CONTAINER_NAME:-pg-autotune-rl}"
PG_IMAGE="${PG_IMAGE:-postgres:16}"
PG_PASSWORD="${POSTGRES_PASSWORD:-postgres}"

if ! command -v docker >/dev/null 2>&1; then
  echo "Docker CLI is required. Install Docker Desktop and ensure it is running." >&2
  exit 1
fi

if docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  EXISTING_IMAGE="$(docker inspect -f '{{.Config.Image}}' "$CONTAINER_NAME")"
  if [ "$EXISTING_IMAGE" != "$PG_IMAGE" ]; then
    echo "Existing $CONTAINER_NAME uses $EXISTING_IMAGE, not required image $PG_IMAGE." >&2
    echo "Choose a different PG_CONTAINER_NAME or remove that named container." >&2
    exit 1
  fi
  if [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME")" != "true" ]; then
    docker start "$CONTAINER_NAME" >/dev/null
  fi
else
  docker pull "$PG_IMAGE"
  docker run -d --name "$CONTAINER_NAME" \
    -e POSTGRES_USER=postgres \
    -e POSTGRES_PASSWORD="$PG_PASSWORD" \
    -e POSTGRES_DB=postgres \
    -p 5432:5432 \
    "$PG_IMAGE" -c shared_preload_libraries=pg_stat_statements >/dev/null
fi

echo "Waiting for PostgreSQL 16..."
until docker exec "$CONTAINER_NAME" pg_isready -U postgres -d postgres >/dev/null 2>&1; do sleep 1; done

# The official postgres image is Debian based. hypopg for PostgreSQL 16 is supplied by PGDG.
docker exec -u root "$CONTAINER_NAME" bash -ceu '
  export DEBIAN_FRONTEND=noninteractive
  apt-get update
  apt-get install -y --no-install-recommends ca-certificates curl gnupg
  if ! test -f /etc/apt/sources.list.d/pgdg.list; then
    install -d -m 0755 /etc/apt/keyrings
    curl -fsSL https://www.postgresql.org/media/keys/ACCC4CF8.asc | gpg --dearmor -o /etc/apt/keyrings/postgresql.gpg
    echo "deb [signed-by=/etc/apt/keyrings/postgresql.gpg] http://apt.postgresql.org/pub/repos/apt $(. /etc/os-release && echo $VERSION_CODENAME)-pgdg main" > /etc/apt/sources.list.d/pgdg.list
    apt-get update
  fi
  apt-get install -y --no-install-recommends postgresql-16-hypopg
  rm -rf /var/lib/apt/lists/*
'

# pg_stat_statements must be preloaded at server start. The run command above supplies it.
PRELOAD="$(docker exec "$CONTAINER_NAME" psql -U postgres -d postgres -Atqc 'SHOW shared_preload_libraries')"
if [[ ",$PRELOAD," != *",pg_stat_statements,"* ]]; then
  echo "Container $CONTAINER_NAME was created without pg_stat_statements preloaded." >&2
  echo "Remove that named container and rerun this script: docker rm -f $CONTAINER_NAME" >&2
  exit 1
fi

docker exec "$CONTAINER_NAME" psql -v ON_ERROR_STOP=1 -U postgres -d postgres -c 'CREATE EXTENSION IF NOT EXISTS pg_stat_statements;' >/dev/null
docker exec "$CONTAINER_NAME" psql -v ON_ERROR_STOP=1 -U postgres -d postgres -c 'CREATE EXTENSION IF NOT EXISTS hypopg;' >/dev/null
echo "Ready: $CONTAINER_NAME on localhost:5432 (user/password: postgres/postgres)."
