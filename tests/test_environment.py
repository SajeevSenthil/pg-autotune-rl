"""Live integration tests are enabled only after Docker/database setup."""
import os
import unittest
from envs.postgres_env import PostgresEnv
from envs.types import EnvironmentConfig
@unittest.skipUnless(os.getenv("PG_AUTOTUNE_INTEGRATION") == "1", "requires configured Docker PostgreSQL")
class TestPostgresEnvironment(unittest.TestCase):
    def test_reset_and_step(self):
        env=PostgresEnv(EnvironmentConfig(benchmark_seconds=2))
        try:
            state=env.reset(); next_state,reward,done,info=env.step({"type":"no_op"})
            self.assertIn("indexes",state); self.assertIn("metrics",info); self.assertIsInstance(reward,float); self.assertIsInstance(done,bool); self.assertIn("indexes",next_state)
        finally: env.close()
