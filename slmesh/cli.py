"""slmesh command line.

  slmesh up mesh.yaml [--port 8700]      serve an OpenAI-compatible endpoint
  slmesh run mesh.yaml "message text"    run once and print the trace
  slmesh cards                           list known model cards
  slmesh lock mesh.yaml                  write slmesh.lock next to the config
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import list_cards, load_mesh, make_lock


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="slmesh")
    sub = ap.add_subparsers(dest="cmd", required=True)

    up = sub.add_parser("up", help="serve a mesh")
    up.add_argument("config")
    up.add_argument("--host", default="127.0.0.1")
    up.add_argument("--port", type=int, default=8700)

    run = sub.add_parser("run", help="run one message")
    run.add_argument("config")
    run.add_argument("text")

    sub.add_parser("cards", help="list model cards")

    lk = sub.add_parser("lock", help="write slmesh.lock")
    lk.add_argument("config")

    a = ap.parse_args(argv)
    if a.cmd == "up":
        from .server import serve
        serve(load_mesh(a.config), a.host, a.port)
    elif a.cmd == "run":
        trace, _ = load_mesh(a.config).run(a.text)
        print(json.dumps(trace.to_dict(), indent=2))
    elif a.cmd == "cards":
        for c in list_cards():
            print(f"{c.id:30} {c.vendor:22} {c.params:6} {','.join(c.capabilities)}")
    elif a.cmd == "lock":
        out = Path(a.config).parent / "slmesh.lock"
        out.write_text(json.dumps(make_lock(a.config), indent=2) + "\n")
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
