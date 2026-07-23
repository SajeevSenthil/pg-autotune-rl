"""Shared, serialisable types used by the PostgreSQL environment."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class EnvironmentConfig:
    """Connection and episode settings for :class:`PostgresEnv`."""

    host: str = "127.0.0.1"
    port: int = 5432
    database: str = "dvdrental"
    user: str = "postgres"
    password: str = "postgres"
    container_name: str = "pg-autotune-rl"
    snapshot_path: Path = Path("benchmarks/dvdrental/dvdrental_clean.dump")
    workload: str = "lookup_customer_rentals.sql"
    benchmark_clients: int = 4
    benchmark_seconds: int = 30
    max_steps: int = 10
    restore_on_reset: bool = True


@dataclass(frozen=True)
class Action:
    """Validated database action represented in the public action schema."""

    type: str
    parameters: dict[str, object] = field(default_factory=dict)

    @classmethod
    def from_mapping(cls, value: dict[str, object]) -> "Action":
        parameters = {key: item for key, item in value.items() if key != "type"}
        return cls(type=str(value.get("type", "")), parameters=parameters)

    def as_dict(self) -> dict[str, object]:
        return {"type": self.type, **self.parameters}
