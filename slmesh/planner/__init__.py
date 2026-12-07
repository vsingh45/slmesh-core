from .cascade import ChainPlanner
from .base import ROUTES, FixedPlanner, Planner
from .learned import LinUCBPlanner
from .post import POST_ROUTE, PostClassPlanner
from .rules import RulesPlanner
from .topic import TopicPlanner


def make_planner(spec: str | dict, seed: int = 0) -> Planner:
    """'rules' | 'fixed:<route>' | 'learned' | 'learned-post' | {'type': 'learned', 'alpha': .., 'load': path}"""
    if isinstance(spec, str):
        spec = {"type": spec}
    t = spec.get("type", "rules")
    if t == "cascade":
        return ChainPlanner(spec.get("nodes") or [], spec.get("threshold", 0.7))
    if t == "rules":
        return RulesPlanner()
    if t.startswith("fixed:"):
        return FixedPlanner(t.split(":", 1)[1])
    if t == "learned":
        if spec.get("load"):
            return LinUCBPlanner.load(spec["load"], learn_online=spec.get("online", False))
        return LinUCBPlanner(spec.get("routes"), spec.get("alpha", 0.6),
                             spec.get("online", True), seed)
    if t == "topic":
        return TopicPlanner(spec["model"], spec.get("threshold", 0.5), spec.get("hit", "sec"), spec.get("miss", "small"))
    if t == "learned-post":
        if spec.get("load"):
            return PostClassPlanner.load(spec["load"], learn_online=spec.get("online", False))
        return PostClassPlanner(spec.get("alpha", 0.6), spec.get("online", True), seed)
    raise ValueError(f"unknown planner {spec}")


__all__ = ["ROUTES", "Planner", "FixedPlanner", "RulesPlanner", "LinUCBPlanner", "PostClassPlanner", "TopicPlanner", "POST_ROUTE", "make_planner"]
