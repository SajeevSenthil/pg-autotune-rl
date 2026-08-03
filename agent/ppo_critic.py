"""Small learned value network for PPO over PostgreSQL observations."""
from __future__ import annotations

from typing import Any, Mapping


def state_features(state: Mapping[str, Any]) -> list[float]:
    """Convert the bounded environment observation into stable critic features."""
    cache = state.get("cache_statistics", {})
    tables = state.get("table_statistics", [])
    benchmarks = state.get("recent_benchmarks", [])
    recent = benchmarks[-1] if benchmarks else {}
    return [
        float(len(state.get("indexes", []))),
        float(len(tables)),
        float(sum(float(item.get("live_rows", 0) or 0) for item in tables)),
        float(len(state.get("query_statistics", []))),
        float(cache.get("cache_hit_ratio", 0.0) or 0.0),
        float(recent.get("tps", 0.0) or 0.0),
        float(recent.get("latency_avg", recent.get("avg_latency_ms", 0.0)) or 0.0),
    ]


class StateValueCritic:
    """A compact MLP value estimator with lazy PyTorch dependency loading."""
    def __init__(self, *, device: Any) -> None:
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("Install the training extras with `pip install -e .[train]`.") from exc
        self.torch = torch
        self.network = torch.nn.Sequential(
            torch.nn.Linear(7, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)
        ).to(device)

    def predict(self, states: list[Mapping[str, Any]]) -> Any:
        values = self.torch.tensor([state_features(state) for state in states], dtype=self.torch.float32,
                                   device=next(self.network.parameters()).device)
        return self.network(values).squeeze(-1)

    def train(self) -> None:
        self.network.train()

    def eval(self) -> None:
        self.network.eval()

    def state_dict(self) -> Mapping[str, Any]:
        return self.network.state_dict()

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.network.load_state_dict(state)

    def parameters(self) -> Any:
        return self.network.parameters()
