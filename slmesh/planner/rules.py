"""Rule-based planner: the confidence cascade. The default in v0.1."""
from __future__ import annotations

from ..bus import Context


class RulesPlanner:
    """Always picks the cascade route. Thresholds live on the mesh
    (`cascade.small_conf`, `cascade.sec_conf`) so they can be swept in experiments."""

    name = "rules:cascade"

    def choose(self, ctx: Context) -> str:
        return "cascade"

    def update(self, ctx: Context, route: str, reward: float) -> None:
        pass
