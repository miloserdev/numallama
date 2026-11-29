# Inkling-2-Mini in numallama

Text-only port of [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
(source revision `c9d028302cd0f035fdf8e7e91f089a4ce94d2195`, Apache-2.0). This document records
provenance, the `INK2JSON` container, measured quality, run commands and the known limitations of
the port. No model weights are stored in the numallama repository.

## Model

| | |
|---|---|
| Parameters | 26.4B total, 3.4B active (5.4B effective with 3 loop passes) |
| Text backbone | 24 physical layers, hidden 2304, 24/8 heads, head_dim 128 |
| Loop core | layers 6..17, three passes with separate KV/conv slots (48 slots total) |
| Attention | sliding window 1024 on 20 layers, full attention on 5/11/17/23; relative bias 16x1024, per-head sink, 4-tap short conv, log-scaled positions, q/k L2 clips |
| MoE | 128 experts, top-8 sigmoid routing, gate/up softcaps 4/25, route scale 8 |
| Vocab | 201024 padded / 200058 unpadded, 60 special tokens, special_start 199998 |
| Quantized source | layers 0-19 experts NVFP4, 20-23 MXFP8; matrices BF16/F32 |

Out of scope for this port: vision tower, MTP head, the 594B model.

## Container (`INK2JSON`)

`scripts/export_inkling.py` reads the source safetensors, dequantizes NVFP4/MXFP8 experts to
dense, and writes a mmap-friendly container: magic `INK2JSON`, a JSON manifest padded to 1 MiB,
then tensor blobs at absolute offsets. Names are the source names without `model.llm.`; Q8
matrices carry f32 scales per 64 values, Q4 experts are packed nibbles plus fp16 (scale, min) per
32 values, one self-contained block per expert. The loader repacks matrices and experts into the
engine's 4-row SDOT layout without touching any existing `.bin` format.

| Artifact | Experts | Size | Notes |
|---|---|---|---|
| `inkling_mini_q4.ink2` | Q4 | 17.00 GB | default; source dequant -> Q4 |
| `inkling_mini_q8.ink2` | Q8 | 27.71 GB | source dequant -> Q8 (`--experts q8`) |
| `inkling2_tokenizer.bin` | — | 3.7 MB | 201024 entries, BPE matches `llama-tokenize` |

Published for download at
[`miloserdev/Inkling-2-Mini-numallama`](https://huggingface.co/miloserdev/Inkling-2-Mini-numallama)
together with the model card, tokenizer, exporter scripts, checksums and validation logits.

The official IQ4_NL GGUF remains useful as a runtime oracle: upstream llama.cpp with
`inkling2_loop` support wrote `logits_oracle.bin` for "The capital of France is".

## Quality

Oracle: official IQ4_NL GGUF, top-1 ` Paris` id 152717, logit 27.307991. Candidate logits are
produced by `tests/check_inkling`; `scripts/compare_inkling_logits.py` prints the table.

| Variant | Top-1 | Logit | KL(oracle) | Top-10 overlap | Correlation | Max logit diff |
|---|---|---|---|---|---|---|
| Q4 experts | 152717 | 27.4018 | 0.0608 | 10/10 | 0.97851 | 5.18 |
| Q8 experts | 152717 | 27.4013 | 0.0588 | 10/10 | 0.98045 | 5.01 |

Q4 vs Q8: KL 0.0061, correlation 0.99835, max diff 1.28, top-10 10/10. Most of the remaining
gap to the IQ4_NL oracle is therefore not expert quantization (the oracle is itself 4-bit and the
forward/quantization recipes differ). Greedy 24-token continuations from Q4 and Q8 agree up to
` Paris.` and the following A/B/C-style choices, then diverge in the tail; the IQ4_NL oracle takes
a different continuation after ` Paris.`. This is expected greedy divergence under different
quantization, not a top-1 failure.

## Reproduce

```bash
# export (source safetensors + config in the same directory)
python3 scripts/export_inkling.py model-00001-of-00001.safetensors inkling_mini_q4.ink2
python3 scripts/export_inkling.py model-00001-of-00001.safetensors inkling_mini_q8.ink2 --experts q8

# full forward, oracle prompt, writes logits_ours.bin
tests/check_inkling inkling_mini_q4.ink2
python3 scripts/compare_inkling_logits.py logits_oracle.bin logits_ours.bin

# raw generation / chat / OpenAI server
./runq inkling_mini_q4.ink2 -z inkling2_tokenizer.bin -m generate -i "The capital of France is" -n 24 -t 0
./runq inkling_mini_q4.ink2 -z inkling2_tokenizer.bin -m chat -i "What is the capital of France?" -n 128 -t 0
./runq inkling_mini_q4.ink2 -z inkling2_tokenizer.bin -m server -P 8080 -c 8192
```

## CPU profile

`INKLING_PROFILE=1` prints per-phase timings from the single-thread forward. Q4 container, context
256, single thread (2026-11-29):

| Workload | ms/token | embed | prelude 0..5 | loop 6..17 x3 | post 18..23 | out mix/norm | LM head |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5 prompt + 8 generated | 1015.6 | 0.0 | 164.7 | **630.5** | 151.1 | 0.0 | 69.2 |
| 52-token prefill | 563.0 | 0.0 | 80.5 | **361.4** | 73.2 | 0.0 | 47.9 |

The loop core is the first parallelization target; prelude/post and the LM head follow. This also
explains the gap to colibri's 6-thread CPU result while the single-thread arithmetic matches the
oracle.

OpenMP row-parallel matmuls (`-T`/`INKLING_THREADS`, default min(32, cores) after the active-wait re-exec; `make OPENMP=` builds
without OpenMP) now parallelize large Inkling matrices while keeping one row per thread and the
same accumulation order. Q4, same prompt, 8 generated tokens:

| Workload | T1 | T16 | Speedup |
|---|---:|---:|---:|
| decode, 8 tokens | 866.2 ms/token | **563.0 ms/token** | 1.54x |
| 52-token prefill | 563.0 ms/token | **289.4 ms/token** | 1.95x |

On start-up an Inkling process re-execs once with `OMP_WAIT_POLICY=active`,
`OMP_PROC_BIND=close`, `OMP_PLACES=cores` and `GOMP_SPINCOUNT=200000` (libgomp reads these before
main; `INKLING_OMP_TUNED=1` skips the re-exec, explicit `OMP_*` values win). The LM head is
8.7 ms/token; attention heads are parallel over heads with a scores buffer per head (ctx 1024:
791.8 -> 644.6 ms/token before the re-exec tuning). The loop core is still the largest phase
(317.1 ms); the next step is a coarser per-layer parallel region plus batched prefill, not more
threads. `tests/check_inkling` passes with `INKLING_THREADS=16`; the default is 32 because
T4/8/12/16/24/32 measured 723/618/584/565/556/538 ms/token and T48/64/96 were 556/560/638.

### MoE and expert warm-up (2026-11-29)

On a Q4 container the router feeds 8 of 128 experts per layer, and expert weights are packed into
the SDOT layout on first use. MoE is therefore ~80% of decode: an instrumented steady-state
T16 run attributed 68.4 ms/token to `w13`, 39.5 to the gated activation/quantization, 18.7 to
`w2` and 1.5 to the router, out of 187 ms. Three changes target that path:

- All 8 routed `w13` matrices run before the activation pass, then the activations are computed
  in one OpenMP loop over the 8 experts, then all `w2` matrices run; the final expert sum keeps
  the original expert order.
- The packed-expert cache is indexed directly by `[layer][w13|w2][expert]` instead of scanning
  names, and misses are packed in parallel when a layer first routes to them.
- Scratch buffers in the MoE path are reused across experts.

Q4, context 256, varied tokens (so routing actually changes), same process, 128 tokens per phase:

| Phase (position) | T16 before | T16 now | T32 now |
|---|---:|---:|---:|
| 0 (0..127, cold experts) | 227.2 ms/token | **150-165 ms/token** | 185-240 ms/token |
| 1 (128..255) | 97.0 ms/token | **85-90 ms/token** | 75-91 ms/token |
| 2 (256..383) | 88.4 ms/token | **82-96 ms/token** | 77-82 ms/token |

Ranges are run-to-run spreads on a shared machine. T32 is slightly faster once warm but slower
cold because a layer packs only 8 experts, so extra threads mostly add contention. The CLI run
with 5 prompt + 128 generated tokens averages **189.0 -> 142.8 ms/token at T16** (139.7 at T32);
the average includes the cold phase. A fully warmed process therefore runs ~10-13 tok/s on one
socket, and the first tokens are dominated by packing experts.

All of this is byte-identical to the serial forward: row/head parallelism and the MoE
restructuring keep the same accumulation order, and the activation loop lives in a `noinline`
helper so the OpenMP outlining does not reassociate `a * b * w` (T1 and T16 oracle logits match
with `max|diff| 0.0`). Current quality against the oracle: Q4 KL **0.0608**, top-10 10/10; Q8
KL **0.0588**, top-10 10/10; Q4-vs-Q8 KL 0.0061. The packed expert cache can grow to roughly one
extra model copy (Q4: +16 GB) once every expert has been used, which matters on small-RAM boards.

`INKLING_EXPERT_CACHE_MB=<n>` bounds that cache with LRU eviction: when the budget is full the
least recently used expert is freed and a later use repacks it into a small transient buffer that
is released after the layer. Packed data is unchanged, so logits stay byte-identical (verified
with a 64 MB cap and under ASan with 8 MB). Q4, context 256, 5+64 tokens, T16:

| Cache | Decode | RSS |
|---|---:|---:|
| unlimited (default) | **186.9 ms/token** | 21.8 GB |
| 256 MB | 223.1 ms/token | 12.4 GB |
| 64 MB | 219.2 ms/token | 12.2 GB |
| 1024 MB | 260.4 ms/token | 13.5 GB |

64-256 MB is the useful low-RAM range: about 9.4 GB less RSS for ~17-19% slower decode. A very
large cap is counterproductive here because cached experts are re-read from DRAM, while transient
ones are packed into a reused hot buffer; the cap bounds memory, it is not a speed knob.

## K/V precision

`INKLING_KV=i8` keeps K/V rows in the i8 slot cache with per-64 scales instead of the f32 mirror
(the default remains f32 for exact reproducibility). At ctx 256 the next-token logit is 27.4025
vs 27.4018 f32, top-1 still ` Paris`; decode speed is unchanged. The win is memory and bandwidth at
long contexts: the f32 K/V mirror is not allocated or touched in i8 mode. The f32 path is
unchanged, so existing text results remain comparable.

## Server

`/v1/chat/completions` supports streaming and non-streaming replies, separate
`reasoning_content`, the Inkling chat template (system, effort, user, assistant, tool messages),
stop strings, `min_p`, presence/frequency penalties, seeds, `include_usage` and
`reasoning_effort` (string or 0..0.99; default 0.0 keeps thinking opt-in). One multi-turn session
is cached in memory (prompt tokens + 48-slot state + last logits); a client that resends the
previous assistant turn reuses it. `/metrics` exposes requests/tokens/cache hits/errors and
SIGINT/SIGTERM stop the server gracefully.

Client-side tools are supported: the request's `tools` array is rendered as the template's
`tool_declare` block, assistant `tool_calls` and `tool` results in the history are rendered in the
same canonical (sorted, compact) JSON form, and a generated
`<|message_model|>name<|content_invoke_tool_json|>...` turn is returned as an OpenAI
`tool_calls` message with `finish_reason: "tool_calls"`. Streaming sends the complete call in one
SSE chunk before `[DONE]`. One tool call per assistant turn is supported; server-side tool
execution (`-f tools.json`) remains a dense/MoE-server feature. Generation continues across
`<|end_message|>` segment boundaries (thinking, then content, then tool calls) and ends on
`<|content_model_end_sampling|>`, which fixed empty `content` replies that previously stopped
after the thinking segment.

## Limitations

- The forward is token-by-token (no batched prefill yet): with OpenMP it is ~0.09 s/token warm
  and ~0.15 s/token while experts are still being packed on the reference machine. The server
  handles one request at a time; run replicas behind
  `scripts/replica_router.py` for concurrency. `-J` does not apply; `-T` sets the Inkling OpenMP thread count.
- Long prompts are rejected with a clear 400 above `INKLING_MAX_PROMPT` (default 4096) rather
  than blocking for hours; set it to 0 to disable the guard. Tool declarations are also rejected
  with 400 when they do not fit the context, and every history append is capped so large tool
  results cannot overrun the prompt array.
- Client-side tools are implemented (one call per turn, complete-call streaming chunk);
  server-side `-f tools.json` execution is not. Vision, audio and MTP are not included.
- The Q4/Q8 container is a numallama format, not a GGUF; the export script is the source of
  truth for reproducibility.

## Attribution

The weights and architecture are by Thinking Machines (Inkling-2-Mini, Apache-2.0). The
numallama port, INK2 exporter, Q4/Q8 containers and this document are derivative work; when
publishing the containers, include the upstream license, model card link and the source revision
above. The official GGUF by Thinking Machines is a separate artifact and is not redistributed
here.
