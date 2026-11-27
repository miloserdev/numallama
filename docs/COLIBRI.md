# colibri: what numallama can learn

Reviewed [JustVugg/colibri](https://github.com/JustVugg/colibri) at `e479104`
(2026-11-22), Apache-2.0. It is a separate, much larger CPU/GPU inference project (13 model
families, ~1 MB of C per family); this note records what is relevant to numallama's niche: a
lean CPU engine, fast dense/MoE decode, and eventually models much larger than RAM.

## What colibri does

For a MoE model, the dense part (attention, shared experts, embeddings) is resident in RAM or
VRAM. The routed experts are the majority of the parameters and only a few fire per token, so
they are read from disk on demand through a cache:

- **Per-layer expert cache** with LRU eviction and a pinned hot set learned from the user's
  actual routing (`.coli_usage`, `PIN=auto`). `RAM_GB`, `--cap` and the planner size the cache;
  `--repin` adapts it at turn boundaries with hysteresis.
- **One expert, one read.** An expert's gate/up/down matrices and scales are laid out
  contiguously (GGUF copy mode aligns them per 4 KiB) and loaded with one coalesced `pread`.
  A pool of loader threads overlaps reads with the compute of resident experts; io_uring and
  `O_DIRECT` are optional; `POSIX_FADV_RANDOM` avoids useless readahead for expert slices.
- **Read each expert once per batch.** A prompt or speculative verify groups positions by
  expert, so one weight read serves all rows. This is why their prompt throughput is several
  times decode throughput.
- **Prefetch.** A router-lookahead thread can start the next layer's experts early (GLM-5.2's
  next-layer routing was 71.6% predictable in their measurement); `PILOT=1` is opt-in.
- **Several drives.** `COLI_MODEL_MIRROR` adds read-only replicas; reads are striped by
  bandwidth, with fallback to the primary. A partial mirror can be staged from learned usage.
- **Placement never changes tokens.** Dense/RAM/disk/VRAM placement only changes speed; the
  router and the arithmetic are the same, and tests compare greedy output across placements.
- **GGUF in place.** Both link and copy modes read published ggml block types without
  conversion; CPU layouts interleave 16 rows for prompt/verify kernels. This is how it runs
  unsloth's Inkling-2-Mini files directly.
- **Huge-model examples** (from its README): GLM-5.2 744B on 16 GB RAM/disk (0.05-0.1 tok/s cold)
  or 128 GB RAM (1.83 tok/s); Kimi K3 2.8T with 32/64 GB and 1.56 TB of weights (about 9.4 s per
  token). These are disk-bound but runnable; smaller MoE models fit in RAM and run much faster.

## The most important comparison for us

colibri's Inkling-2-Mini CPU numbers (docs/inkling.md, machine D: i5-13500, **6 threads**, 62 GB):

| Container | Prompt (~570 tok) | Decode |
|---|---|---|
| unsloth UD-Q4_K_XL, 17.6 GB | 18.2-18.8 tok/s | 8.0-8.1 tok/s |
| unsloth UD-IQ2_XXS, 8.5 GB | 16.3-16.4 tok/s | 8.4 tok/s |
| int4-g64, 18 GB | 14.6-14.7 tok/s | 6.1-6.2 tok/s |

numallama's Inkling-2-Mini is currently **single-threaded and token-by-token**: about 0.79 s per
token (~1.27 tok/s) at ctx 128. The colibri result is roughly 6x on 6 threads, i.e. the expected
linear speedup from parallel row-parallel kernels, not a different model. Its prompt advantage
comes from batching positions and grouping them by expert, plus 16-row-interleaved CPU weights.

The Q4 containers are comparable in size (numallama 17.0 GB, unsloth 17.6 GB), so this is a
software gap we can close.

## Adoption plan for numallama

### P0: make the Inkling forward use the machine

1. Parallelize `src/model_inkling.h` with the existing pool: row ranges per matmul, the same
   tree barriers/NUMA placement as the Qwen path. The model's matrices are large enough to
   split; keep a deterministic per-row accumulation order.
2. Batch prompt positions (`S > 1`) and group MoE slots by expert, as `moe_batch` already does
   for Qwen; read each expert's weights once per block.
3. Switch the Inkling KV path from the f32 mirror to the existing i8 cache (the state already
   allocates `kq/vq/ks/vs`); this cuts KV bandwidth and memory.
4. Keep the server single-request but add `-T`/pool sizing for this path.

Expected: several times the current decode on 6-16 cores; validate against the oracle logits
(`tests/check_inkling`, top-1/KL/top-10) after each step.

### P1: run models larger than RAM

1. Export a **per-expert container**: dense tensors resident, routed experts as self-contained
   blocks with an offset table; optional mirror metadata. Preserve existing `.bin`/`.ink2`
   compatibility; add a new format/flag rather than changing old files.
2. A small shared expert store (colibri's `c/expert_store.h` is a useful interface model):
   per-layer LRU, pinned hot set, reader pool, `pread`, then optional `O_DIRECT`/io_uring;
   one read per expert; batch positions per expert.
3. Prefetch: start with a simple next-layer/previous-token hint, then learned usage (`expert`
   counters per layer) and a router-lookahead experiment.
4. Multi-disk mirrors/striping and a RAM planner (`dense + KV + expert cache`) that refuses
   impossible configurations early and auto-sizes `-c`/cache/`-T`.
5. Keep placement transparent: a test must show identical logits/tokens resident vs streamed.

This is a multi-week feature, not a patch. It is only worth it when the model does not fit in
RAM; for Qwen3-30B and Inkling-2-Mini, P0 (parallelism/batching) is the better first investment.

### P2: ecosystem and quality

- A **GGUF converter** (or a later link-mode reader) would let us use published Qwen/Inkling
  quants, including NVFP4/MXFP8 experts without a second quantization. Colibri's `gguf.md`
  documents the block types and the 16-row CPU layouts. Start with a converter for the models
  we run; a full GGUF runtime is a separate project.
- Inkling: colibri's unsloth UD-Q4_K_XL keeps the release's NVFP4 experts byte-for-byte for
  layers 0-19; our exporter dequantizes and re-quantizes. Q8 is slightly closer to the IQ4_NL
  oracle than Q4 (KL 0.0535 vs 0.0594), but a native NVFP4/MXFP8 path would remove that loss.
- Colibri's MTP/adaptive-draft code and router-lookahead are useful references for the
  deferred speculation items, but their own measurements show MTP is not a win on CPU for
  Inkling-2-Mini (verify cost ≈ n decode steps).

## Do not copy wholesale

Colibri is optimized for breadth (13 engines, OpenMP, CUDA/Vulkan/Metal, GGUF, cluster mode) and
carries ~1 MB per model family. numallama's value is the compact single translation unit with a
custom NUMA pool. Reuse the **ideas and interfaces** (expert store, planner, placement tests),
not the model engines. Apache-2.0 is compatible with our MIT tree, but any copied code needs
the Apache NOTICE/attribution.

## Local experiment notes

The official Thinking Machines IQ4_NL GGUF is rejected by colibri's `inkling2_loop` reader
because `attn.attn_sink_proj.weight` is not stored as a float tensor there; unsloth's
UD-Q4_K_XL is the supported file. A local colibri build of `c/inkling` succeeds on this
aarch64 host; a direct benchmark with unsloth's file was not completed because the HF download
was rate-limited (~1.5 MB/s). The published colibri numbers above are the current comparison.

## References

- colibri: `c/expert_store.h`, `c/expert_ffn.h`, `c/inkling.c`, `c/inkling2.h`, `c/colibri.c`
  (expert slabs, `pread`/O_DIRECT/io_uring, LRU/pin).
- `docs/tuning.md`, `docs/multidisk.md`, `docs/gguf.md`, `docs/inkling.md` in colibri.
- numallama: `docs/INKLING.md`, `tests/check_inkling.c`, `src/serve_batch.h`.
