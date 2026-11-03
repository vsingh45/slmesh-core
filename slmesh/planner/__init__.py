from .base import ROUTES, FixedPlanner, Planner
from .learned import LinUCBPlanner
from .rules import RulesPlanner


def make_planner(spec: str | dict, seed: int = 0) -> Planner:
    """'rules' | 'fixed:<route>' | 'learned' | {'type': 'learned', 'alpha': .., 'load': path}"""
    if isinstance(spec, str):
        spec = {"type": spec}
    t = spec.get("type", "rules")
    if t == "rules":
        return RulesPlanner()
    if t.startswith("fixed:"):
        return FixedPlanner(t.split(":", 1)[1])
    if t == "learned":
        if spec.get("load"):
            return LinUCBPlanner.load(spec["load"], learn_online=spec.get("online", False))
        return LinUCBPlanner(spec.get("routes"), spec.get("alpha", 0.6),
                             spec.get("online", True), seed)
    raise ValueError(f"unknown planner {spec}")


__all__ = ["ROUTES", "Planner", "FixedPlanner", "RulesPlanner", "LinUCBPlanner", "make_planner"]
