#!/bin/bash
# Launch NUMA-local server replicas with disjoint CPU sets for throughput.
# usage: serve_replicas.sh <model> <tokenizer> [replicas=8] [threads=16] [J=16] [base_port=19000] [ctx=8192]
# Each replica owns a NUMA node slice (no cross-node CCIX traffic), its own weights/KV and queue.
set -euo pipefail
model=${1:?model}
tok=${2:?tokenizer}
R=${3:-8}
T=${4:-16}
J=${5:-16}
base=${6:-19000}
ctx=${7:-8192}
cd "$(dirname "$0")/.."

nodes=$(numactl --hardware 2>/dev/null | awk '/^available:/{print $2}')
[ -n "${nodes:-}" ] && [ "$nodes" -gt 0 ] || nodes=1
logdir=${NUMALLAMA_REPLICA_LOG:-/tmp/numallama_replicas}
mkdir -p "$logdir"
pidfile="$logdir/pids"
: > "$pidfile"

# Assign each replica a disjoint T-CPU slice inside its node. This keeps all threads and weights
# local (no CCIX) and prevents two replicas from choosing the same idle CPUs.
if ! mapfile -t alloc < <(python3 - "$R" "$T" "$nodes" <<'PY'
import sys
R, T, nodes = map(int, sys.argv[1:4])
cpus = []
for n in range(nodes):
    try:
        txt = open(f"/sys/devices/system/node/node{n}/cpulist").read().strip()
    except OSError:
        cpus.append([])
        continue
    out = []
    for part in txt.split(','):
        if not part:
            continue
        if '-' in part:
            a, b = map(int, part.split('-'))
            out.extend(range(a, b + 1))
        else:
            out.append(int(part))
    cpus.append(out)
counts = [len([i for i in range(R) if i % nodes == n]) for n in range(nodes)]
for n in range(nodes):
    if counts[n] * T > len(cpus[n]):
        print(f"node {n}: {counts[n]} replicas x T={T} needs {counts[n] * T} CPUs, has {len(cpus[n])}",
              file=sys.stderr)
        sys.exit(2)
seen = [0] * nodes
for i in range(R):
    n = i % nodes
    j = seen[n]
    seen[n] += 1
    chunk = cpus[n][j * T:(j + 1) * T]
    print(n, ",".join(map(str, chunk)))
PY
); then
  echo "[replicas] cannot assign $R x $T CPUs across $nodes nodes" >&2
  exit 2
fi

pids=()
cleanup() {
  trap - EXIT INT TERM HUP
  for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null || true; done
  sleep 1
  for p in "${pids[@]:-}"; do kill -9 "$p" 2>/dev/null || true; done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM HUP

echo "[replicas] $R replicas, T=$T J=$J ctx=$ctx, $nodes NUMA node(s), ports $base..$((base+R-1))"
for ((i=0; i<R; i++)); do
  read -r node cpus <<< "${alloc[$i]}"
  port=$((base+i))
  numactl --physcpubind="$cpus" --membind="$node" \
    ./runq "$model" -z "$tok" -m server -P "$port" -c "$ctx" -T "$T" -J "$J" -K i8 -W none -t 0 \
    >"$logdir/replica-$i.log" 2>&1 &
  p=$!
  pids+=("$p")
  echo "$p $port $node $cpus" >> "$pidfile"
  echo "[replicas] $i -> :$port node $node cpus $cpus"
done

for ((i=0; i<R; i++)); do
  port=$((base+i))
  ok=0
  for _ in $(seq 1 900); do
    if curl -fsS -m 1 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then ok=1; break; fi
    sleep 1
  done
  if [ "$ok" != 1 ]; then
    echo "[replicas] replica $i on :$port failed; see $logdir/replica-$i.log" >&2
    exit 1
  fi
done

echo "[replicas] ready:"
for ((i=0; i<R; i++)); do
  read -r node cpus <<< "${alloc[$i]}"
  echo "  127.0.0.1:$((base+i))  node $node  cpus $cpus"
done
echo "[replicas] logs: $logdir; one shared endpoint: scripts/replica_router.py 8080 127.0.0.1:$base ..."
wait
