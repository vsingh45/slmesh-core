"""CASCADE for any nodes: ask them in order, cheapest first, and stop at the first answer whose confidence reaches the threshold.
The last node's answer is taken as it is. Nodes without a measured confidence report 0, so put them last."""
from __future__ import annotations

from ..bus import Context

CHAIN_ROUTE = "chain:"  # "chain:cheap>strong"


class ChainPlanner:
    def __init__(self, nodes: list[str], threshold: float):
        if len(nodes) < 2 or any(">" in n for n in nodes):
            raise ValueError("planner cascade needs `nodes: [cheap, ..., strong]`, at least two")
        self.nodes, self.threshold = list(nodes), float(threshold)
        self.name = "chain:" + ">".join(self.nodes)

    def choose(self, ctx: Context) -> str:
        ctx.meta["threshold"] = self.threshold
        return CHAIN_ROUTE + ">".join(self.nodes)

    def update(self, ctx: Context, route: str, reward: float) -> None:
        pass
