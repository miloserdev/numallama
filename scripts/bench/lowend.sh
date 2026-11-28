#!/bin/bash
# Low-end smoke test: constrain CPUs and the RAM budget, omit -c, and let the engine choose
# auto -T, auto context and RAM-aware -J. This simulates a small board on a large host.
# usage: lowend.sh <model> <tokenizer> <cpus> <budget_mb> [port]
set -u
model=$1 tok=$2 cpus=$3 budget=$4 port=${5:-5108}
log=/tmp/lowend_${cpus}_${budget}.log
body=/tmp/lowend_${cpus}_${budget}.json
resp=/tmp/lowend_${cpus}_${budget}.resp
python3 - "$body" <<'EOF'
import json, sys
json.dump({"model": "bench", "messages": [{"role": "user", "content": "Explain CPU caches in one paragraph."}],
           "max_tokens": 32, "temperature": 0}, open(sys.argv[1], "w"))
EOF
cd "$(dirname "$0")/../.." || exit 1
RUNQ_MEM_AVAILABLE_MB="$budget" RUNQ_PIN=1 taskset -c "$cpus" ./runq "$model" -z "$tok" \
  -m server -P "$port" -T 0 -J 4 -W none -t 0 >"$log" 2>&1 &
pid=$!
ready=0
for _ in $(seq 1 180); do
  if curl -fsS -m 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then ready=1; break; fi
  if ! kill -0 "$pid" 2>/dev/null; then break; fi
  sleep 1
done
if [ "$ready" != 1 ]; then
  echo "cpus=$cpus budget=$budget FAILED"; tail -8 "$log"; kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null; exit 1
fi
t0=$(date +%s.%N)
curl -fsS -m 600 -H 'Content-Type: application/json' --data-binary @"$body" \
  "http://127.0.0.1:$port/v1/chat/completions" -o "$resp"
t1=$(date +%s.%N)
threads=$(grep -oE '\[threads: [0-9]+' "$log" | tail -1 | grep -oE '[0-9]+')
context=$(grep -oE 'context [0-9]+' "$log" | tail -1 | grep -oE '[0-9]+')
jclamp=$(grep -oE '\-J [0-9]+ exceeds RAM budget: using [0-9]+' "$log" | tail -1)
wall=$(python3 -c "print(f'{$t1-$t0:.2f}')")
echo "cpus=$cpus budget=${budget}MB threads=$threads context=$context ${jclamp:-J=4} wall=${wall}s"
kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
