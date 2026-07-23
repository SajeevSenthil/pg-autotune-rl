"""Manual state-builder smoke check (not a test collected by pytest)."""
if __name__ == "__main__":
    from envs.postgres_env import PostgresEnv
    env=PostgresEnv(); print(env.reset()); env.close()
