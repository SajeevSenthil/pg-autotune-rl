"""Manual action-space smoke check (not a test collected by pytest)."""
if __name__ == "__main__":
    from envs.postgres_env import PostgresEnv
    env=PostgresEnv(); state=env.reset(); print(env.step({"type":"analyze"})); env.close()
