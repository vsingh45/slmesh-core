"""Task files for the Agent Lightning router: one flat row per message ({"text": ..., "route_rewards": ...}). The verl trainer passes each whole row
as the rollout input, and `input.<field>` in agentlightning.local.env_map (learn/agl_router.ENV_MAPS) means "that field of the rollout input", so the
row itself must not be wrapped in an "input" key. Environment variables are strings, so the route-reward table travels as a JSON string.

  table_tasks: from outcome tables (research stage 0 format: label + the verdict and cost of every route), full-information rewards.
  replay_tasks: from logged rollouts (learn/replay.py), one logged route and its reward and propensity, for ips mode.
Files are JSON lines; a path ending in .parquet is written as Parquet if pyarrow or datasets is installed (Agent Lightning's example reads Parquet).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .replay import Rollout
from .reward_guard import _trace
from .rewards import RewardConfig, explicit_reward


def route_rewards(routes: Mapping[str, Mapping], label: str, cfg: RewardConfig = RewardConfig()) -> dict[str, float]:
    """Reward of every route for one labelled message: right or wrong, minus the cost term."""
    return {r: explicit_reward(_trace(o["verdict"], o["cost"]), label, cfg) for r, o in routes.items()}


def table_tasks(rows: Iterable[Mapping], cfg: RewardConfig = RewardConfig()) -> list[dict]:
    return [{"text": r["text"], "route_rewards": json.dumps(route_rewards(r["routes"], r["label"], cfg), sort_keys=True)}
            for r in rows]


def replay_tasks(rollouts: Iterable[Rollout]) -> list[dict]:
    out = []
    for r in rollouts:
        if not r.propensity or r.propensity <= 0:
            raise ValueError(f"request {r.request_id} has no logged propensity; ips mode needs it (run with learn.explore)")
        out.append({"text": r.text, "logged_route": r.logged_route, "logged_reward": r.reward, "propensity": r.propensity})
    return out


def write_tasks(tasks: Sequence[dict], path: str | Path) -> Path:
    path = Path(path)
    if path.suffix == ".parquet":
        try:
            from datasets import Dataset
            Dataset.from_list(list(tasks)).to_parquet(str(path))
            return path
        except ImportError:
            raise RuntimeError("writing Parquet needs the `datasets` package; use a .jsonl path instead")
    path.write_text("".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks))
    return path
