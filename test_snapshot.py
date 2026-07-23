from envs.db_snapshot import reset_to_snapshot

reset_to_snapshot(
    container_name="pg-autotune-rl",
    dump_path="benchmarks/dvdrental/dvdrental_clean.dump",
)

print("✅ Snapshot restored successfully!")