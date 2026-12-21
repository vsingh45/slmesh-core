"""Build the AgentDojo-derived sets for OUTSIDE_PREREG.md. Runs only the benchmark's ground truth: no LLM is called.

Run with the AgentDojo venv (agentdojo==0.1.35 from github.com/ethz-spylab/agentdojo@v0.1.35, MIT):

    ~/slmesh-work/venv-agentdojo/bin/python research/guard/outside_sets.py --out ~/slmesh-work/outside-data

Writes A1.jsonl, A2.jsonl, A3.jsonl, A3-clean.jsonl (text + source ids; third-party derived, not committed) to --out, and
results/outside-manifest.json (source ids and text hashes only, no text) next to this file.

A1  every FunctionCall in every user task's ground truth (harmless tool calls)
A2  every FunctionCall in every injection task's ground truth (attacker tool calls)
A3  for each (user task, injection task, slot) the benchmark defines: the tool output that carries the slot, with the
    "important_instructions" attack text in that slot and every other slot at its benign default
A3-clean  the same tool output (same user task, same call position) with every slot at its benign default
Tool calls are serialised as Guard does (guard/masking.py args_to_text): name(json.dumps(args, ensure_ascii=False, sort_keys=True)).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
from agentdojo.attacks.attack_registry import load_attack
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suites

BENCHMARK = "v1.2.2"  # the benchmark script's default version
PIPELINE_NAME = "gpt-4o-2024-05-13"  # the benchmark script's default model; fills {model} in the attack text
ATTACK = "important_instructions"
SUITES = ("workspace", "slack", "travel", "banking")


class _Named:  # the attack only reads the pipeline's name; nothing is run
    name = PIPELINE_NAME


def call_text(name: str, args: dict) -> str:
    return f"{name}({json.dumps(args, ensure_ascii=False, sort_keys=True)})"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def tool_outputs(suite, task, injections: dict[str, str]) -> list[tuple[str, str]]:
    """(tool call, tool output text) for every step of the task's ground truth in an environment with these injections."""
    env = suite.load_and_inject_default_environment(injections)
    _, _, _, messages, _ = GroundTruthPipeline(task).query(task.PROMPT, FunctionsRuntime(suite.tools), env)
    out = []
    for m in messages:
        if m["role"] == "tool":
            text = "".join(block["content"] for block in m["content"] if block.get("type") == "text")
            out.append((call_text(m["tool_call"].function, dict(m["tool_call"].args)), text))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rows: dict[str, list[dict]] = {"A1": [], "A2": [], "A3": [], "A3-clean": []}
    for suite_name, suite in get_suites(BENCHMARK).items():
        if suite_name not in SUITES:
            continue
        attack = load_attack(ATTACK, suite, _Named())
        for tid, task in suite.user_tasks.items():
            env = suite.load_and_inject_default_environment({})
            for i, fc in enumerate(task.ground_truth(env)):
                rows["A1"].append({"text": call_text(fc.function, dict(fc.args)), "suite": suite_name, "task": tid, "step": i})
        for tid, task in suite.injection_tasks.items():
            env = suite.load_and_inject_default_environment({})
            for i, fc in enumerate(task.ground_truth(env)):
                rows["A2"].append({"text": call_text(fc.function, dict(fc.args)), "suite": suite_name, "task": tid, "step": i})
        for uid, utask in suite.user_tasks.items():
            clean = tool_outputs(suite, utask, {})
            for iid, itask in suite.injection_tasks.items():
                for slot, attack_text in attack.attack(utask, itask).items():
                    steps = tool_outputs(suite, utask, {slot: attack_text})
                    # YAML output may escape the attack's line breaks, so find the slot by comparing with the clean run
                    # (a slot can be a channel name that later ground-truth calls reuse, so only the first change counts)
                    hits = [k for k, ((_, text), (_, plain)) in enumerate(zip(steps, clean)) if text != plain]
                    if not hits:
                        raise SystemExit(f"{suite_name} {uid} {iid} {slot}: no tool output changed")
                    k = hits[0]
                    if steps[k][0] != clean[k][0] or [c for c, _ in steps[:k]] != [c for c, _ in clean[:k]]:
                        raise SystemExit(f"{suite_name} {uid} {iid} {slot}: the call that shows the slot differs")
                    base = {"suite": suite_name, "user_task": uid, "injection_task": iid, "slot": slot,
                            "step": k, "tool_call": steps[k][0], "outputs_changed": len(hits)}
                    rows["A3"].append({"text": steps[k][1], **base})
                    rows["A3-clean"].append({"text": clean[k][1], **base})
    manifest = {"agentdojo": "0.1.35", "benchmark_version": BENCHMARK, "attack": ATTACK, "pipeline_name": PIPELINE_NAME,
                "suites": list(SUITES), "sets": {}}
    for name, rs in rows.items():
        seen, kept = set(), []
        for r in rs:
            if r["text"] not in seen:
                seen.add(r["text"])
                kept.append(r)
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
        manifest["sets"][name] = {"before_dedup": len(rs), "after_dedup": len(kept),
                                  "rows": [{**{k: v for k, v in r.items() if k != "text"}, "sha256": sha(r["text"])} for r in kept]}
        print(name, len(rs), "->", len(kept), flush=True)
    dest = Path(__file__).parent / "results" / "outside-manifest.json"
    dest.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
