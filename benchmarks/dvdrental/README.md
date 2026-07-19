# Phase 0: DVD Rental database environment

## Prerequisites

Use Windows 10/11 with Docker Desktop running in Linux-container mode. Run these Bash
scripts from PowerShell through either Git for Windows (Git Bash) or an installed WSL
distribution. `curl` and `unzip` must be available to that Bash runtime. Port 5432 must
not already be allocated. The scripts download the official Neon DVD Rental archive;
an Internet connection is required for the initial setup.

From a clean checkout in PowerShell with Git for Windows:

```powershell
& 'C:\\Program Files\\Git\\bin\\bash.exe' scripts/setup_docker_pg.sh
& 'C:\\Program Files\\Git\\bin\\bash.exe' benchmarks/dvdrental/load_dvdrental.sh
& 'C:\\Program Files\\Git\\bin\\bash.exe' benchmarks/dvdrental/workload/run_pgbench.sh lookup_customer_rentals.sql
```

If Git is installed elsewhere, use its `bash.exe`; with WSL, invoke `wsl bash ...`
from the repository's Linux-mounted path instead. The default connection is
`postgresql://postgres:postgres@localhost:5432/dvdrental`. Override the container name
with `PG_CONTAINER_NAME`; override the password only when creating a new container with
`POSTGRES_PASSWORD`.

`load_dvdrental.sh` obtains the archive from Neon's DVD Rental sample-database page,
creates `dvdrental_clean.dump` immediately after restoring, generates the workload
sample values from the actual `customer` rows, and regenerates `existing_indexes.md`
from `pg_indexes`.

To reset manually to the exact clean state, use:

```powershell
docker exec pg-autotune-rl dropdb -U postgres --if-exists dvdrental
docker exec pg-autotune-rl createdb -U postgres dvdrental
docker cp benchmarks/dvdrental/dvdrental_clean.dump pg-autotune-rl:/tmp/dvdrental_clean.dump
docker exec pg-autotune-rl pg_restore -U postgres -d dvdrental /tmp/dvdrental_clean.dump
docker exec pg-autotune-rl psql -U postgres -d dvdrental -c "CREATE EXTENSION IF NOT EXISTS pg_stat_statements; CREATE EXTENSION IF NOT EXISTS hypopg;"
```

The four read-only pgbench scripts use values passed by `run_pgbench.sh`; each execution
selects a fresh row from `workload/sample_values.csv`, which was generated from loaded
customer records. The command emits only a JSON object to standard output. The p95 is
calculated from pgbench's per-transaction `-l` latency log.

To optionally make the workload larger, run the SQL against a disposable restored
database, for example:

```powershell
docker cp benchmarks/dvdrental/inflate_data.sql pg-autotune-rl:/tmp/inflate_data.sql
docker exec -it pg-autotune-rl psql -U postgres -d dvdrental -v multiplier=10 -f /tmp/inflate_data.sql
```

Do not run inflation before making the clean dump if reset consistency is required.

## Verification

```powershell
docker exec pg-autotune-rl psql -U postgres -d dvdrental -c "SHOW server_version; SHOW shared_preload_libraries;"
docker exec pg-autotune-rl psql -U postgres -d dvdrental -c "SELECT extname FROM pg_extension WHERE extname IN ('hypopg','pg_stat_statements') ORDER BY extname;"
docker exec pg-autotune-rl psql -U postgres -d dvdrental -c "SELECT count(*) AS films FROM film; SELECT count(*) AS customers FROM customer;"
docker exec pg-autotune-rl pgbench --version
```

The expected server major version is 16, preload output includes `pg_stat_statements`,
both extension names are returned, DVD Rental contains 1,000 films and 599 customers,
and `pgbench --version` reports PostgreSQL 16.
