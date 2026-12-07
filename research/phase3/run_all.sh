#!/bin/bash
# The registered Phase 3 runs, in a fixed order. Safe to start again after a stop: finished work is read from disk.
# Usage: caffeinate -i bash research/phase3/run_all.sh     Log: ~/slmesh-work/phase3/run/log.txt
set -e
cd "$(dirname "$0")"
PY=$HOME/slmesh-work/venv-peft/bin/python
RUN=$HOME/slmesh-work/phase3/run
GGUF=$HOME/slmesh-models/foundation-sec-1.1-8b-instruct-q4_k_m.gguf
mkdir -p "$RUN"
unset P3_DRY
[ -s REGISTRATION.txt ] || { echo "Not registered yet: put the OSF link and date in research/phase3/REGISTRATION.txt"; exit 1; }
SERVER=
cisco_on() {
  for m in $(ollama ps | awk 'NR>1 {print $1}'); do ollama stop "$m"; done
  llama-server -m "$GGUF" --jinja --host 127.0.0.1 --port 8081 -c 4096 -np 1 --cache-ram 0 >> "$RUN/llama.log" 2>&1 &
  SERVER=$!
  for i in $(seq 1 180); do curl -s -m 2 http://127.0.0.1:8081/health | grep -q ok && return; sleep 1; done
  echo "llama-server did not start"; exit 1
}
cisco_off() { [ -n "$SERVER" ] && kill $SERVER && wait $SERVER 2>/dev/null; SERVER=; }
trap cisco_off EXIT
say() { echo "=== $(date '+%F %T') $*"; }

say "P3-1 local";  $PY p31.py local
say "P3-1 ollama"; $PY p31.py ollama
say "P3-1 cisco";  cisco_on; $PY p31.py cisco; cisco_off
say "P3-1 score";  $PY p31.py score
say "learning curve"; $PY curve.py
say "S4";          $PY s45.py s4
say "S2 S3";       $PY s23.py
say "S5 finance";  $PY s45.py s5 finance
say "S1 finance primary"; $PY s1.py finance primary
cisco_on
say "S5 security"; $PY s45.py s5 security
say "S1 security primary"; $PY s1.py security primary
say "P3-3";        $PY p33.py
cisco_off
say "P3-6";        cisco_on; bash p36.sh; cisco_off
say "S1 finance rest";  $PY s1.py finance rest
say "S1 security rest"; cisco_on; $PY s1.py security rest; cisco_off
say "all done"
