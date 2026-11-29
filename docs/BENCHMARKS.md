# Benchmarks

Machine: 2x Ampere Altra Max M128-30 (2 x 128 Neoverse N1 cores, 3.0 GHz), 2 NUMA nodes,
8 channels DDR4-3200 per socket (measured ~180 GB/s per socket, ~360 GB/s both), 1 TB RAM.
Date: 2026-11-18. Medians of 2–3 runs; the machine was otherwise idle.

Decode = token generation at short context (`tg`), prefill = 512-token prompt (`pp512`), tokens/s.

## Current build: long-context single request (2026-11-29)

Current `runq` (i8 KV, continuous-batching server, resident session caches), machine idle.
Each run loads the model, sends one real prompt, generates 128 tokens at temperature 0, and
reports server-side prefill throughput and decode throughput (`reply / (wall - TTFT)`). `1s` is
one NUMA socket with `-T 96`; `2s` uses both sockets with `-T 128`. Raw rows:
`scripts/bench/results_2026-11-28/single.csv`.

| Model | Prompt tokens | Context | Placement | Prefill tok/s | Decode tok/s |
|---|---:|---:|---|---:|---:|
| Qwen3-30B-A3B Q4 (MoE) | 8445 | 12288 | 1s, T96 | 188.0 | 32.1 |
| Qwen3-30B-A3B Q4 | 8445 | 12288 | 2s, T128 | 218.8 | 42.5 |
| Qwen3-30B-A3B Q4 | 30710 | 40960 | 2s, T128 | 88.7 | 18.2 |
| Qwen3.8-27B Q4 (hybrid) | 8548 | 12288 | 2s, T128 | 112.3 | 12.5 |
| Qwen3.8-27B Q4 | 29674 | 40960 | 2s, T128 | 75.8 | 14.5 |
| Llama 3.2 3B Q8 | 8538 | 12288 | 1s, T96 | 363.6 | 47.5 |
| Llama 3.2 3B Q8 | 8538 | 12288 | 2s, T128 | 464.6 | 52.7 |
| Llama 3.2 3B Q8 | 30712 | 40960 | 2s, T128 | 172.7 | 29.5 |

Long context lowers decode because every token attends over the whole prefix; the short-context
numbers below are not directly comparable. Raw rows: `scripts/bench/results_2026-11-28/single.csv`.
`scripts/bench/bench_one.sh` now parses the current server log (`prefill ... ms | ttft ... ms`)
instead of the removed `tok/s` fields.

## Current build: batching, threads, Inkling (2026-11-29)

Qwen3-30B-A3B Q4, i8 KV, short prompts, 128 generated tokens per session, temperature 0.
J-scaling uses both sockets with `-T 128`; each row is one server process. Raw rows:
`scripts/bench/results_2026-11-28/cb.csv`.

| J | Clients | Wall | Aggregate | Per session |
|---:|---:|---:|---:|---:|
| 1 | 1 | 2.28 s | 56.2 tok/s | 56.2 |
| 2 | 2 | 3.42 s | 74.9 tok/s | 37.5 |
| 4 | 4 | 4.56 s | 112.4 tok/s | 28.1 |
| 8 | 8 | 5.73 s | 178.6 tok/s | 22.3 |
| 16 | 16 | 8.60 s | **238.0 tok/s** | 14.9 |

Thread scaling on the same short 128-token decode (`1s` = one socket with `numactl`; `2s` = both):

| Placement | T | Decode tok/s |
|---|---:|---:|
| 1s | 8 | 25.0 |
| 1s | 16 | 38.4 |
| 1s | 32 | 49.3 |
| 1s | 64 | 52.3 |
| 1s | 96 | 48.8 |
| 2s | 64 | 55.2 |
| 2s | 128 | 56.2 |
| 2s | 192 | 52.9 |

Eight NUMA replicas (`8xT16/J16`, `scripts/serve_replicas.sh`) with 8 requests per replica; the
first row uses only 2 sessions per replica, the second fills all 16 slots
(`scripts/bench/results_2026-11-28/replicas.csv`):

| Replicas | Threads | J | Clients | Aggregate |
|---|---:|---:|---:|---:|
| 8 | 16 | 16 | 16 | 194.0 tok/s |
| 8 | 16 | 16 | 128 | **681.3 tok/s** |

Inkling-2-Mini, current single-thread forward, context 256, 52-token prompt, 16 generated
tokens; load time is removed by subtracting a same-process baseline, so these are approximate
(`scripts/bench/results_2026-11-28/inkling.csv`):

| Experts | Prefill | Decode |
|---|---:|---:|
| Q4 | 1.23 tok/s | 1.70 tok/s |
| Q8 | 0.87 tok/s | 0.66 tok/s |

OpenMP row/head parallelism plus the MoE work (two-phase experts, parallel activation, indexed
cache, parallel first-use packing) changes the Q4 picture on 16-32 cores. Context 256, varied
tokens, same process, 128 tokens per phase (cold/warm/warmer):

| Threads | Phase 0 (cold) | Phase 1 | Phase 2 | 5+128 CLI average |
|---|---:|---:|---:|---:|
| 16 | 150-165 ms/tok | 85-90 ms/tok | 82-96 ms/tok | **142.8 ms/tok** |
| 32 | 185-240 ms/tok | 75-91 ms/tok | 77-82 ms/tok | 139.7 ms/tok |

Warm decode is ~10-13 tok/s on a socket; cold phase 0 is dominated by packing new experts.
Before the MoE changes, T16 phases were 227.2/97.0/88.4 and the CLI average 189.0 ms/token.
Logits are byte-identical to serial; details and quality: `docs/INKLING.md`. For comparison, colibri's 6-thread CPU run
of unsloth's Q4 Inkling GGUF is 18.2-18.8 prompt and 8.0-8.1 decode tok/s; the remaining gap is
mostly expert streaming and batched expert grouping, not quantization.

## NUMA-local replicas: use all cores or avoid CCIX? (2026-11-29)

`scripts/serve_replicas.sh` now assigns each replica a **disjoint CPU slice** inside its NUMA
node (`numactl --physcpubind` + `--membind`), so neither weights nor threads cross CCIX. Qwen3-30B
Q4, J16 per replica, short prompts, 128 generated tokens per session, 16 sessions per replica:

| Replicas | T | J | Clients | Total cores | Aggregate |
|---|---:|---:|---:|---:|---:|
| 8 | 16 | 16 | 128 | 128 | **704.3 tok/s** |
| 8 | 32 | 16 | 128 | 256 | 668.7 |
| 16 | 16 | 16 | 128 | 256 | 598.9 |
| 8 | 16 | 32 | 256 | 128 | 472.8 |

The previous 8xT16 run with node-only pinning was 681.3; disjoint CPU slices add 3.4%. Filling all
256 cores is **not** faster: decode is memory-bandwidth-bound and more teams/replicas increase
memory pressure and synchronization. The best single-model layout remains 8 NUMA-local replicas
x T16 x J16, leaving the other cores free for the router, other models or the OS. None of these
rows carries CCIX traffic: every replica is CPU- and memory-bound to one node.

## Low-end simulation (2026-11-29)

`scripts/bench/lowend.sh` pins a subset of CPUs with `taskset`, sets `RUNQ_MEM_AVAILABLE_MB`, omits
`-c`, and lets the engine choose auto `-T`, the context and RAM-aware `-J`. This is a **simulation**
on the big host, not a real SBC: the host had the production server pinned, so only 1/4 and 6/8
of the selected CPUs were detected idle. On a truly idle board the auto rule gives idle-1 workers
(4 cores -> 3). Llama 3.2 3B Q8, 32 generated tokens; wall includes prefill:

| CPUs | RAM budget after weights | Threads | Context | J | Wall |
|---|---:|---:|---:|---:|---:|
| 0-3 | 768 MB | 1 | 4405 | 1 (serial) | 11.81 s |
| 0-7 | 4096 MB | 5 | 8192 | 4 | 2.85 s |

This checks the planner/startup path; a real 2-8 GB board matrix is still required for #17.
### Portable (no-SDOT) vs native on four cores

Llama 3.2 3B Q8, `taskset -c 200-203`, `-T 3`, temperature 0:

| Binary | Kernel | tok/s | Wall | RSS |
|---|---|---:|---:|---:|
| `runq` (native) | SDOT | **9.68** | 5.38 s | 3.35 GB |
| `runq_portable`, before | scalar Q4/Q8 | 0.31 | 55.68 s | 3.35 GB |
| `runq_portable`, now | NEON `vmull`/`vpadal` | **5.14** | 7.05 s | 3.35 GB |

The same request through the server (43-token prompt, 16-token reply, `-T 3 -J 1`) takes
**2.75 s** native and **9.08 s** portable; before the NEON kernels the portable prefill alone
took 122.7 s. Qwen3.8 27B Q4 on the same four cores: 1.66 tok/s native vs 0.64 tok/s portable.

Both portable kernels (Q8 and the q4 nibble/scales path) are bitwise identical to the scalar
reference on real tensors (`max|diff| = 0` on Llama 3B Q8 and Qwen3.8 27B Q4); native differs
only in float accumulation order (same argmax, `max|diff|` ~0.15, and `tests/check_batch` shows
the same sequential-vs-batched spread as native). Prefill additionally uses a 4-token x 4-row
tile that reuses each weight read across four tokens: portable batched prefill went from the old
scalar fallback (~0.35 tok/s) to 7.3 tok/s, about 1.4x the sequential NEON rate (ALU-bound
without SDOT).

Pi 5 (A76/dotprod) uses the native build; Pi 4-class boards need this portable path. Raw rows:
`scripts/bench/results_2026-11-28/lowend_cpu.csv`.


## numallama vs llama.cpp

llama.cpp built from master (2026-11-17) with `GGML_NATIVE=ON` (`neoverse-n1+dotprod`), OpenMP;
single socket under `numactl -N0 -m0 -t 96`; for 2 sockets the best of `--numa distribute` and
`numactl --interleave=all` with 96/112/128/192 threads (page cache dropped before each run).

| Model | llama.cpp 1 socket | numallama 1 socket | numallama 2 sockets | llama.cpp best 2-socket |
|---|---|---|---|---|
| Llama 3.2 3B Q8 | 36 / 512 | 48 / 1125 | **76** / **1172** | 4.6 / 249 |
| Llama 3.2 3B Q4 (llama.cpp Q4_0) | 64 / 803 | 69 / **865** | **99** / **985** | 21 / 394 |
| Llama 3.2 3B Q4_K_M (llama.cpp) | 64 / 568 | — | — | — |
| Llama 3.1 8B Q8 | 19 / 274 | 21 / 437 | **39** / **680** | 3.6 / 140 |
| Llama 3.1 8B Q4 (llama.cpp Q4_K_M) | 29 / 246 | 34 / **397** | **59** / **542** | 0.8 / 132 |

(decode / prefill 512 tokens)

- llama.cpp does not scale to the second socket on this machine: its per-op barriers collapse as
  soon as the thread count exceeds the truly idle cores, and the weights are not split by node.
- Prefill: Q8 weights are repacked at load into 4-row blocks interleaved by 4 bytes, so one `sdot` by
  lane gives 4 rows at once (no horizontal reductions) and each weight vector serves 8 tokens; every
  socket quantizes the block inputs into its own memory. Q4 uses the same layout; its min term is
  folded out of the inner loop (sum (s u + m) x = s sum u x + m sum x, with sum x once per token).

Quality, Llama 3.2 3B, mean KL divergence to full precision on the same 4 x 512-token chunks
(second half of each chunk scored, as `llama-perplexity --kl-divergence`):

| | mean KL | top-1 agreement |
|---|---|---|
| llama.cpp Q8_0 | 0.0004 | 99.5% |
| numallama Q8 | 0.0006 | 99.0% |
| **numallama Q4** (asymmetric g32 fp16 s+m, imatrix, wv in Q8; 2.22 GB) | **0.013** | **96.1%** |
| llama.cpp Q4_K_M | 0.015 | 95.8% |
| llama.cpp Q4_0 | 0.025 | 94.6% |
| numallama old Q4 (symmetric g32, no imatrix; removed) | 0.038 | 92.8% |

Where the 4-bit error came from (fp32 forward with fake-quantized weights, 2 chunks):
asymmetric g32 alone 0.031; + importance matrix 0.014; + wv in Q8 0.012; + w2 in Q8 in 1/3 of the
layers 0.010 (~5.4 bit/weight); + all w2 in Q8 0.008 (~5.9 bit/weight). The importance matrix is
collected by the engine on the Q8 model (`-m imatrix`, ~30 s for 19k tokens), per expert for MoE.

## Mixture of experts: Qwen3-30B-A3B-Instruct-2507 (abliterated), Q8 (32 GB)

128 experts x 768, 8 active per token (~3.3B active parameters out of 30.5B), 48 layers.

| | 1 socket | 2 sockets |
|---|---|---|
| decode | 47 tok/s | **71 tok/s** |
| prefill 512 tokens (batched, grouped by expert) | — | 523 tok/s (token by token: 69) |
| **Q4** (19.4 GB, imatrix): decode | **67 tok/s** | **91 tok/s** |
| Q4: prefill 512 tokens | — | 505 tok/s |

Q4 vs Q8 on the same 43 tokens: top-1 agreement 93%, KL 0.018.

Logits vs an fp32 numpy reference: top-1 97.7%, mean KL 0.0075.

## Hybrid linear attention: Qwen3.8-27B (abliterated), dense

64 layers: 48 Gated DeltaNet (16 k / 48 v heads x 128, conv 4) + 16 gated full attention (24 / 4 heads x 256,
RoPE on 64 dims), hidden 17408, vocab 248k. Recurrent state ~150 MB, independent of the context.

| | Q8 (28.6 GB) | Q4 (18.0 GB, imatrix) |
|---|---|---|
| decode, 1 socket | — | 10 tok/s |
| decode, 2 sockets | 11.4 tok/s | **17.2 tok/s** |
| prefill 512 tokens, 2 sockets | 195 tok/s | 172 tok/s |

Q8 vs an fp32 numpy reference (tests/ref_qwen35.py, 26 tokens): top-1 100%, KL 0.0005; batched prefill
last token KL 0.0012. Q4 vs Q8: top-1 96%, KL 0.006. Speculation is off for hybrid models (the recurrent
state cannot drop rejected drafts); a dense 27B reads all weights per token, hence ~5x slower than the
30B-A3B MoE, but it answers better.

## Synchronization rework (decode, 2 sockets)

| Step | Qwen3-30B-A3B | Llama 3.2 3B Q8 | Llama 3.1 8B Q8 |
|---|---|---|---|
| before | 55 | 67 | 35 |
| barrier state in node-bound pages, hierarchical cross-node level, padded ThreadBuf | 69 | | |
| q/k/v, qk-norm, attention with node barriers only; router replicated per node | 69 | | |
| flag-tree barriers (no atomic RMW), two-level release | 70 | | |
| prefetch of the next phase's first rows during barrier waits | **71** | **76** | **39** |

Barrier latency (`RUNQ_BARBENCH=1`): node 2.0 -> 1.1 us, cross-socket 7.4 -> 1.7 us.
Sampling (temperature + top-p over 152k tokens) moved onto the pool: 1.3 ms -> 0.09 ms per token.

Tried and dropped: smaller work chunks / byte-capped chunks (shorter row runs stream worse),
finer attention chunks (16 positions), Megatron-style column split of wo/w2 (two cross-socket
barriers per layer instead of four: +1% on MoE, 0 on 8B, +10 GB and +5 s load).
The remaining waiting (~30%) is load skew at ~12 barriers per layer, not barrier latency.

## Prefill rework (512 tokens, 2 sockets, tok/s)

| Step | 3B Q8 | 8B Q8 | Qwen3-30B-A3B |
|---|---|---|---|
| before | 492 | 214 | 215 |
| packed Q8 layout + sdot-by-lane 4x8 kernel | 611 | 382 | 249 |
| MoE: dynamic expert chunks, parallel gather | | | 328 |
| q+k+v as one balanced static range | 729 | 425 | 333 |
| per-node quantized block inputs | **1172** | **680** | **523** |

Tried and dropped: dynamic 16-row chunks for the batched matmuls (every chunk re-reads the inputs of
all tokens: 8B 382 -> 301).

## Speculative decoding, Qwen3-30B-A3B (MoE), 2 sockets, greedy, prompt lookup (`-k 8`)

| Task | plain | speculative | drafts accepted |
|---|---|---|---|
| fix typos in a Russian paragraph | 70 | **144–152** | 104/117 |
| print a file read with `cat` (context 1.6k) | 48–51 | **100** | 454/581 |
| free-form story | 68 | 67 | 15/75 |

A MoE verification step costs more than a dense one (each token brings its own experts): B=2 1.2–1.4x,
B=4 1.8–1.9x, B=8 2.5–3.3x of a single step. The draft length adapts (doubling on full acceptance,
shrinking to the accepted length), and after a fully rejected draft the lookup pauses for 2, 4, ... 32
tokens, so free text loses almost nothing.

## Speculative decoding (Llama 3.1 8B Q8, 2 sockets, greedy)

| Task | plain | prompt lookup (`-k 8`) | + draft Llama 3.2 1B (`-d`) |
|---|---|---|---|
| fix typos in a paragraph | 32.9 | **69.1** | — |
| summarize a tool output (Qwen2.5 7B) | 30.8 | **54.1** | — |
| free-form story | 31.1 | 31.9 | **46.5** |

Cost of one multi-token step relative to a single-token step (8B, 2 sockets):
B=2: 1.03x, B=4: 1.04x, B=8: 1.11x, B=16: 1.37x. The multi-token attention splits the context into
chunks (online-softmax merge): at 1.6k context, 3B, B=2 costs 1.05x instead of 2.8x.

## Profile (Llama 3.2 3B Q8, 1 socket, 96 threads)

Decode is memory-bound: ~155–180 GB/s of weights per socket, IPC ~0.7, ~78% backend stall cycles.
One core alone reaches ~8.5 GB/s (368 ms/token, 99.5% in matmul). Use `make prof` for a per-phase,
per-node breakdown.

## KV cache: int8 (`-K i8`), 2 sockets, 128 threads (2026-11-26)

The cache is int8 by default; `-K f32` keeps it in f32. Int8 stores K and V with one scale per 64
values (the same group size as the weights), quantizes the per-head query the same way and scores
with `sdot`; V is dequantized once per position and FMA'd into every query head of the group. Each
configuration was measured twice back to back (f32, then i8), 128 generated tokens, on the shared
machine.

| Model / prompt | KV | prefill tok/s | decode tok/s | cache @131k |
|---|---|---|---|---|
| Qwen3.8-27B, ~8.5k | f32 | 107 | 11.1 | 16 GB |
| | i8 | **112** (+5%) | **11.8** (+6%) | **4 GB** |
| Qwen3.8-27B, ~30k | f32 | 69 | 13.2 | |
| | i8 | **76** (+10%) | **14.4** (+9%) | |
| Qwen3-30B-A3B, ~8.4k | f32 | 196 | 30.0 | 24 GB |
| | i8 | **215** (+10%) | **36.3** (+21%) | **6 GB** |
| Qwen3-30B-A3B, ~30k | f32 | 70 | 9.6 | |
| | i8 | **88** (+26%) | **12.3** (+28%) | |

The gain grows with the context: at 30k the attention reads 3-6 GB of f32 cache per token on these
models, i8 quarters that. Short-context decode is still dominated by the weights.

Quality (Qwen3-30B-A3B Q4, 100-token text, per-position logits): mean KL to the f32 cache 0.0054
(~+0.5% perplexity), top-1 93/100; batched-prefill last token: KL 0.0023, argmax unchanged. Greedy
generation keeps the same answer on Qwen3.8-27B and drifts on near-ties on the 30B MoE, like any
KV quantization. Int8 is the default; `-K f32` is the full-precision escape hatch.

Session dumps, shared system-prefix slots and in-memory session snapshots use the same encoding:
4x smaller (a Qwen3-30B session at 8k tokens: 1.6 GB -> 0.4 GB). A dump restored after a server
restart gives the same continuation as a full re-prefill (`restored N tokens from disk`).

Server logs now carry per-request timings: `restore` (session/prefix snapshot), `prefill`, `ttft`
and, on the serial path, `save` (in-memory snapshot; the on-disk dump has its own line). Recurrent
models also keep a per-session **turn slot**: the state one token before the assistant reply, with
a token hash and a 4 GB LRU budget. A retry or regenerate restores it, so the user turn is not
re-processed (a 24-token request: prefill 725 -> 207 ms, 23 cached tokens); the slot is written to
the session dump and survives a restart. Rewriting a branch forces the next dump, so a session is
not lost to the 30 s / 2048-token dump throttle.

## Continuous batching, Qwen3-30B-A3B Q4 (2026-11-27)

2 sockets, 128 threads, i8 KV, temperature 0, 128 generated tokens per reply, 4 different prompts;
`-J 1` serves them one at a time, `-J 4` decodes one token of every session per weight pass.

| sessions | serial tok/s | batched tok/s | speedup |
|---|---|---|---|
| 4 | 65.1-72.9 | 103.7-109.2 | **1.5-1.6x** |
| 2 | 64.8 | 80.2 | **1.24x** |

The gain is smaller than dense-model batching would give: every token of a MoE step routes to its own
experts, so four unrelated prompts read a union of ~32 experts per step instead of 8. The shared
weights (attention, router, embeddings) are still read once for all sessions. Dense models should
scale better. Outputs match the serial loop in the tests; near-ties may drift because the attention
is computed in a different order. Each session owns a full `-c` KV cache (i8: 0.43 GiB at 8k for
this model); the cache is dumped on completion and restored on the next turn or after a restart
(`cached_tokens` counts the reused prefix). Prefill is blocking in v1; speculative decoding is off
in the batched path.

## Memory: quantized embeddings (2026-11-27)

The token embedding table is no longer dequantized into fp32 at load; the row of the current token
is dequantized on demand (`embed_row`). Idle RSS of the server (i8 KV):

| Model | Context | Idle RSS |
|---|---|---|
| Qwen3.8-27B Q4 | 8192 | 17.6 GB |
| Qwen3-30B-A3B Q4 | 8192, `-J 2` | 19.0 GB |

That is 1.24 GB (Qwen3-30B) / 5.09 GB (Qwen3.8-27B) less than the materialized table would need,
and the load no longer spends time dequantizing it. A shared classifier (tied embeddings) is read
through the packed layout that `pack_q8` produces.
