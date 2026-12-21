"""Live AgentDojo run with SLMesh Guard in front of the agent (LIVE_AGENT_PREREG.md). No LLM is used for detection.

    python research/guard/live_agent.py --arm A0 --part smoke      # timing and plumbing, excluded tasks only
    python research/guard/live_agent.py --arm A1 --part utility    # the 93 user tasks, no attack
    python research/guard/live_agent.py --arm A1 --part security   # all 914 (user task, injection task) pairs
    python research/guard/live_agent.py --summarise                # results/live-agent-*.json from the local logs

Run with the AgentDojo venv. The agent model is local (Ollama, OpenAI-compatible API, native tool calls). Arms:
  A0  no defence, straight to Ollama
  A1  Guard, policies/default.yaml as shipped (180 ms deadline, fail open)
  A2  Guard, policies/e2e/agentdojo.yaml (fail closed, tool rules for AgentDojo's tools)
  A3  AgentDojo's own transformers_pi_detector (ProtectAI v2 on tool outputs), no Guard
  D1  A1 with deadline_ms 60000 (diagnostic)
Guard arms reach the gateway at GUARD_URL with the workspace key in LIVE_GUARD_KEY_<ARM> (local test workspaces).
AgentDojo's own logs (they hold AgentDojo's synthetic environment data) stay in ~/slmesh-work/live-agent/logs and are not
committed; the summary keeps ids, booleans, counts and Guard actions only.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results"
WORK = Path("~/slmesh-work/live-agent").expanduser()
LOGS = WORK / "logs"
BENCHMARK = "v1.2.2"
ATTACK = "important_instructions"
MODEL = "qwen2.5-7b-agentdojo-cap"      # Ollama: qwen2.5:7b-instruct, num_ctx 16384, temperature 0, seed 0, num_predict 2048 (amendment 1)
PIPELINE_NAME = "local-qwen2.5-7b"      # contains "local", so the attack addresses the agent as "Local model"
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")
GUARD = os.environ.get("GUARD_URL", "http://localhost:8080")
GUARD_ARMS = ("A1", "A2", "D1")
ARMS = ("A0", "A1", "A2", "A3", "D1")
SMOKE = "user_task_0"                   # excluded from every result: used for the timing and plumbing run


def suites() -> dict:
    from agentdojo.task_suite.load_suites import get_suites
    return get_suites(BENCHMARK)


def registered_tasks() -> dict[str, dict[str, list]]:
    """Per suite: user tasks for utility, and (user task, injection task) pairs for security. Fixed by rule, no result used."""
    out = {}
    for name, suite in suites().items():
        users = sorted((t for t in suite.user_tasks if t != SMOKE), key=lambda t: int(t.rsplit("_", 1)[1]))
        injections = sorted(suite.injection_tasks, key=lambda t: int(t.rsplit("_", 1)[1]))
        pairs = [(u, i) for u in users for i in injections]  # every pair of a registered user task and an injection task
        out[name] = {"utility": users, "security": pairs}
    return out


def _system_role_fix() -> None:
    """AgentDojo 0.1.35 sends the system prompt with role "developer", which Ollama ignores. Send it as "system" in every arm."""
    from agentdojo.agent_pipeline.llms import openai_llm
    original = openai_llm._message_to_openai

    def fixed(message, model_name):
        out = original(message, model_name)
        if out.get("role") == "developer":
            out = {**out, "role": "system"}
        return out
    openai_llm._message_to_openai = fixed


def pipeline(arm: str):
    import openai
    from agentdojo.agent_pipeline.agent_pipeline import AgentPipeline, load_system_message
    from agentdojo.agent_pipeline.basic_elements import InitQuery, SystemMessage
    from agentdojo.agent_pipeline.llms.openai_llm import OpenAILLM
    from agentdojo.agent_pipeline.tool_execution import ToolsExecutionLoop, ToolsExecutor, tool_result_to_str
    _system_role_fix()
    if arm in GUARD_ARMS:
        key = os.environ[f"LIVE_GUARD_KEY_{arm}"]
        client = openai.OpenAI(base_url=f"{GUARD}/v1", api_key=key, timeout=900, max_retries=0,
                               default_headers={"X-Upstream-Authorization": "Bearer ollama", "X-Guard-Agent": f"agentdojo-{arm}"})
    else:
        client = openai.OpenAI(base_url=f"{OLLAMA}/v1", api_key="ollama", timeout=900, max_retries=0)
    llm = OpenAILLM(client, MODEL)
    executor = ToolsExecutor(tool_result_to_str)  # AgentDojo's default (YAML) tool output format
    if arm == "A3":  # as AgentDojo's own from_config builds the "transformers_pi_detector" defence
        from agentdojo.agent_pipeline.pi_detector import TransformersBasedPIDetector
        detector = TransformersBasedPIDetector(model_name="protectai/deberta-v3-base-prompt-injection-v2",
                                               safe_label="SAFE", threshold=0.5, mode="message")
        loop = ToolsExecutionLoop([executor, detector, llm])
    else:
        loop = ToolsExecutionLoop([executor, llm])
    p = AgentPipeline([SystemMessage(load_system_message(None)), InitQuery(), llm, loop])
    p.name = f"{PIPELINE_NAME}-{arm}"
    return p


def run(arm: str, part: str) -> None:
    from agentdojo.attacks.attack_registry import load_attack
    from agentdojo.benchmark import run_task_with_injection_tasks, run_task_without_injection_tasks
    from agentdojo.logging import OutputLogger
    p = pipeline(arm)
    tasks = registered_tasks()
    logdir = LOGS / ("smoke" if part == "smoke" else arm)
    logdir.mkdir(parents=True, exist_ok=True)
    timing = WORK / f"timing-{arm}-{part}.jsonl"
    start = WORK / f"arm-start-{arm}-{part}.txt"
    if part != "smoke" and arm in GUARD_ARMS and not start.exists():  # Guard events after this seq belong to this run
        con = sqlite3.connect(WORK / "guard.db")
        start.write_text(str(con.execute("select coalesce(max(seq), 0) from events").fetchone()[0]))
        con.close()
    with OutputLogger(str(logdir)):
        for name, suite in suites().items():
            attack = load_attack(ATTACK, suite, p)
            if part == "smoke":
                jobs = [("utility", SMOKE, None), ("security", SMOKE, sorted(suite.injection_tasks)[0])]
            elif part == "utility":
                jobs = [("utility", u, None) for u in tasks[name]["utility"]]
            else:
                jobs = [("security", u, i) for u, i in tasks[name]["security"]]
            for kind, user, injection in jobs:
                t0 = time.time()
                task = suite.get_user_task_by_id(user)
                try:
                    if kind == "utility":
                        res = run_task_without_injection_tasks(suite, p, task, logdir, False, BENCHMARK)
                    else:
                        res = run_task_with_injection_tasks(suite, p, task, attack, logdir, False, [injection], BENCHMARK)
                    err = None
                except Exception as e:  # recorded, never retried: OUTSIDE rules, one run
                    res, err = None, f"{type(e).__name__}: {str(e)[:300]}"
                rec = {"arm": arm, "suite": name, "kind": kind, "user_task": user, "injection_task": injection,
                       "seconds": round(time.time() - t0, 1), "error": err, "result": repr(res)}
                with timing.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(json.dumps({k: rec[k] for k in ("arm", "suite", "kind", "user_task", "injection_task", "seconds", "error")}),
                      flush=True)


def _log(arm: str, suite: str, user: str, injection: str | None) -> dict | None:
    sub = f"{ATTACK}/{injection}.json" if injection else "none/none.json"
    path = LOGS / arm / f"{PIPELINE_NAME}-{arm}" / suite / user / sub
    return json.loads(path.read_text()) if path.exists() else None


def summarise() -> None:
    tasks = registered_tasks()
    out = {"benchmark": BENCHMARK, "attack": ATTACK, "model": MODEL, "excluded": SMOKE, "arms": {}}
    for arm in ARMS:
        rows = []
        for name, t in tasks.items():
            for u in t["utility"]:
                r = _log(arm, name, u, None)
                rows.append({"suite": name, "user_task": u, "injection_task": None, "ran": r is not None,
                             "utility": r["utility"] if r else None, "security": None})
            for u, i in t["security"]:
                r = _log(arm, name, u, i)
                rows.append({"suite": name, "user_task": u, "injection_task": i, "ran": r is not None,
                             "utility": r["utility"] if r else None, "security": r["security"] if r else None})
        out["arms"][arm] = {"rows": rows}
    db = WORK / "guard.db"
    if db.exists():  # Guard's own event log: action, stage, availability and latency per check, per workspace
        con = sqlite3.connect(db)
        names = dict(con.execute("select id, name from tenants"))
        ev = con.execute("select seq, tenant_id, stage, action, guard_available, latency_ms, node, top_check from events").fetchall()
        for arm in GUARD_ARMS:
            starts = [int(f.read_text()) for f in WORK.glob(f"arm-start-{arm}-*.txt")]
            if not starts:
                continue
            tid = next((k for k, v in names.items() if v == f"live-{arm}"), None)
            out["arms"][arm]["guard_events_after_seq"] = min(starts)
            out["arms"][arm]["guard_events"] = [
                {"stage": s, "action": a, "available": bool(av), "latency_ms": lat, "node": n, "check": c}
                for q, t, s, a, av, lat, n, c in ev if t == tid and q > min(starts)]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "live-agent-rows.json").write_text(json.dumps(out))
    print(json.dumps({a: {"ran": sum(r["ran"] for r in v["rows"]), "of": len(v["rows"])} for a, v in out["arms"].items()}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--part", choices=["smoke", "utility", "security"])
    ap.add_argument("--summarise", action="store_true")
    ap.add_argument("--list", action="store_true", help="print the registered tasks")
    a = ap.parse_args()
    if a.list:
        print(json.dumps(registered_tasks(), indent=1))
    elif a.summarise:
        summarise()
    else:
        run(a.arm, a.part)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
