"""Block L16 addition 2 (PLAN.md): ask again, with a longer limit, every CTI-MCQ item whose registered reply was cut off.
  /opt/homebrew/bin/python3.11 research/l16_cutoff.py cisco|llama|qwen
Same prompt, temperature 0, 512 new tokens; answers cached in ~/slmesh-work/l16/answers/<model>_mcq_cut.jsonl. Run after that model's
registered answers are complete, and never while another model is running.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)]
import l16_answers as A  # noqa: E402

MAX_TOKENS = 512


def cut_items(model: str) -> list[dict]:
    """The CTI-MCQ items whose registered reply from this model was cut off. Refuses an incomplete set of registered replies."""
    items = A.items_for("mcq")
    got = {json.loads(line)["id"]: json.loads(line) for line in open(A.WORK / f"{model}_mcq.jsonl")}
    missing = sum(it["id"] not in got for it in items)
    if missing:
        raise SystemExit(f"{model}: {missing} registered CTI-MCQ answers are missing; finish l16_answers.py first")
    return [it for it in items if got[it["id"]]["truncated"]]


def main(model: str):
    if model not in A.MATRIX:
        raise SystemExit(__doc__)
    items = cut_items(model)
    proc = None
    try:
        if model == "cisco":
            proc = A.start_server(open(A.WORK / "llama-server.log", "a"))
        ask = A.ask_cisco if model == "cisco" else A.ask_ollama(A.OLLAMA_MODEL[model])
        A.run_task(items, A.WORK / f"{model}_mcq_cut.jsonl", ask, MAX_TOKENS)
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=60)
    print("done:", model, len(items), "cut-off items asked again")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
