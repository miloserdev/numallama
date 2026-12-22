<img width="100%" alt="numallama.gif" src="https://raw.githubusercontent.com/miloserdev/numallama/refs/heads/master/docs/numallama.gif" />

# numallama — 面向 Llama 3.x、Qwen2.5、Qwen3 / Qwen3-MoE、Qwen3.5 / 3.8 与 Inkling-2-Mini 的 NUMA 感知 CPU 推理引擎

[English](/docs/README_EN.md) | **简体中文**

numallama 是一个用 C 编写的轻量级大语言模型推理引擎，无外部依赖，整个引擎是一个翻译单元（`src/runq.c` 按依赖顺序包含若干主题头文件）。它针对多路 NUMA Arm 服务器（Ampere Altra / Neoverse N1、NEON + dotprod）调优，也能在 x86-64 及 ARMv8.0 开发板上通过可移植路径运行。支持 Llama 3.x、Qwen2.5、Qwen3 / Qwen3-MoE、混合线性注意力的 Qwen3.5 / Qwen3.8 稠密模型、GLM-5.3-Flash 以及 Inkling-2-Mini（`.ink2` 容器）。项目源自 [llama3.c](https://github.com/jameswdelancey/llama3.c)，后者又源自 Karpathy 的 [llama2.c](https://github.com/karpathy/llama2.c)；二进制名称仍沿用 `runq`。更多测量数据见 [BENCHMARKS.md](BENCHMARKS.md)。

## 功能

- **混合线性注意力（Qwen3.5 / Qwen3.8 稠密模型，如 Qwen3.8-27B）**：Gated DeltaNet 层使用固定大小的循环状态（没有 KV 缓存，任意上下文约 150 MB），每 4 层为带门控的全注意力并使用部分 RoPE；状态切片常驻各核心的 L2。仅支持文本（不含视觉，暂未使用 MTP 头）。
- **混合专家（Qwen3-MoE，如 Qwen3-30B-A3B；GLM-5.3-Flash；Inkling-2-Mini）**：int8 路由器、top-k 路由，专家在 NUMA 节点间均分；批量预填充按专家对 token 分组，使每个专家每块只读取一次。GLM 支持 KDA 线性注意力 + MLA（含 DSA indexer）及 mHC 超连接；Inkling-2-Mini 支持 128 专家、带循环核心的 48 槽状态、Q8/Q4 容器。
- **int8（Q8）与 4-bit（Q4）权重**：加载时重排为 4 行块，配合 NEON `sdot` 的单 token 与 4x8 批量内核。Q4 采用非对称量化（32 组，fp16 scale + min），并用引擎自身采集的重要性矩阵量化：在 Llama 3.2 3B 上相对全精度的 KL 为 0.013（llama.cpp Q4_K_M 为 0.015）。
- **默认 int8 KV 缓存（`-K f32` 切回全精度）**：K/V 与每头 query 均为 int8，按每 64 个值一组存 scale，使用 int8 `sdot` 计算分数；V 每个位置反量化一次并 FMA 到该组 query 头。缓存缩小 4 倍（Qwen3.8-27B 在 131k 上下文下 16 GB -> 4 GB），8k-30k 提示下解码提升 6-28%、预填充提升 5-26%，logits 相对 f32 缓存变化约 0.005 KL。会话转储与共享系统前缀槽同样受益。
- **量化词嵌入**：token 嵌入表不整体反量化，只按需反量化当前 token 的行；使常驻内存减少 1.2 GB（Qwen3-30B）到 5.1 GB（Qwen3.8-27B），并缩短加载时间。
- **多路 NUMA**：每个权重矩阵和 KV 缓存通过 `mbind` 在 socket 间切分，每个 socket 的线程只计算自己的行，节点级工作计数器和节点级激活缓冲区尽量减少跨 socket 流量；注意力和 MoE 路由器只在节点内同步。双 socket 带来 50-85% 的解码提升。
- **常驻线程池与无锁同步**：节点本地内存中的 flag-tree 屏障（节点内约 1 us，跨节点约 2-7 us），动态行分配，等待期间预取下一阶段的行，空闲时 futex 休眠，自动选择每个 NUMA 节点的空闲 CPU；采样也在线程池上并行执行。
- **批量提示预填充（矩阵乘矩阵）与多 token 解码步**，以及**精确的推测解码**（输出分布不变）：提示查找（n-gram）和可选的 `-d` 小型草稿模型。
- **OpenAI 兼容服务器（`-m server`）**：`/v1/chat/completions` 支持流式 SSE、工具调用、`reasoning_content`、`reasoning_effort`、请求间共享前缀的 KV 缓存复用、会话持久化与会话快照、连续批处理（`-J`，适用于稠密与 MoE 模型）、`/metrics`、`/health`、`/v1/models`、`/v1/sessions` 及优雅关闭。兼容 OpenAI 官方客户端及基于其构建的工具。
- **CLI 聊天与工具调用**：支持原生对话模板（Llama 3、ChatML）、上下文裁剪、工具调用（`config/tools.json`：`ls`/`cat`/`grep`/`find` 及文件/shell 辅助工具通过 fork/execvp 在 `"root"` 目录沙箱内执行）。
- **Tokenizer 与量化工具**：正确的 tiktoken 风格 BPE 分词器（Llama 3 / Qwen2 预分词正则 + 字节级 BPE）；支持 Qwen 的 SmoothQuant（导出时将激活离群值折入权重）；`-m imatrix` 采集 Q4 重要性统计。
- **Inkling-2-Mini 专用路径**：支持 `INK2JSON` 容器（mmap + JSON manifest）、Q8/Q4 打包、48 槽状态、循环核心与独立 OpenAI 服务器，详见 [INKLING.md](INKLING.md)。
- **可移植构建**：`make portable` 生成不使用 SDOT 的 ARMv8.0 版本（Cortex-A53/A72、部分开发板），使用 NEON Q8/Q4 GEMV 内核（含标量回退）和 4-token 批量预填充 tile；x86-64 也可构建。
- **多副本部署**：`scripts/serve_replicas.sh` 启动绑定到不相交 CPU 切片和本地 NUMA 节点的服务器副本，`scripts/replica_router.py` 负责按 `session_id` 粘性路由。

## 构建

需要 Linux（pthreads、NUMA 系统调用、futex）、gcc 或 clang；仅在转换模型时需要 Python 3 和 numpy；运行模型时需要足够容纳模型文件及数 GB 额外内存的 RAM。支持 dotprod 的 AArch64 CPU（Ampere Altra / Neoverse N1）使用 NEON 内核，其他 CPU 使用可移植 C 回退路径（正确但未调优，也未定期测试）。

```bash
make              # 生成 ./runq（-Ofast -mcpu=native -pthread -fopenmp -Wall）
make portable     # 生成 ./runq_portable（-march=armv8-a，无 SDOT；x86-64 同样可用）
make prof         # 生成 ./runq_prof（退出时输出分阶段耗时）
make tests        # 编译 tests/* 测试程序
make OPENMP=      # 关闭 OpenMP 构建
```

`make` 保持 `-mcpu=native` 并启用 SDOT 内核；`make portable` 适合 ARMv8.0 老设备，内核正确但速度较慢。构建应保持无警告。

### 项目结构

| 路径 | 内容 |
|---|---|
| `src/runq.c` + `src/*.h` | 单翻译单元引擎：模型加载、NUMA 放置、线程池、内核、前向传播、聊天与服务器（头文件依赖顺序见 `AGENTS.md`） |
| `src/tools.h` | 工具调用：极简 JSON 解析器、`tools.json` 加载、沙箱命令执行 |
| `src/server.h`、`src/serve_batch.h`、`src/inkling_server.h` | OpenAI 兼容 HTTP 服务器（串行、连续批处理、Inkling） |
| `scripts/export_hf_q8.py` | Hugging Face safetensors -> `.bin`（Q8 / Q4，可选 SmoothQuant，仅依赖 numpy） |
| `scripts/export_tokenizer.py` | `tokenizer.json` -> `tokenizer.bin` |
| `scripts/export_glm5next.py` | GLM-5.3-Flash 流式导出到 `.bin` 格式 |
| `scripts/export_inkling.py` | Inkling-2-Mini safetensors -> `INK2JSON`（默认 Q4，`--experts q8`） |
| `scripts/compare_inkling_logits.py` | oracle/候选 logits 对比：top-1、KL、top-10、相关性 |
| `scripts/calibrate.py` | fp32 numpy 激活统计（`--smooth` 所需的最大 \|x\|） |
| `scripts/serve_replicas.sh`、`scripts/replica_router.py` | NUMA 本地服务器副本与粘性路由器 |
| `data/calibration.txt` | `-m imatrix` 校准文本（英文、俄文、中文、代码） |
| `config/tools.json` | 聊天模式提供给模型的工具 |
| `data/tokenizer.bin` | Llama 3 tokenizer |
| `tests/` | fp32 numpy 参考、tokenizer 参考、引擎一致性检查 |
| `legacy/` | 上游原始 fp32 运行时与 PyTorch 导出脚本，仅供参照 |

## 用法

### 快速开始

要求：Linux、gcc 或 clang、Python 3 与 numpy（仅转换模型时），以及容纳模型文件和数 GB 额外内存的 RAM。

```bash
make                                   # -> ./runq
pip install huggingface_hub
hf download miloserdev/Qwen3-30B-A3B-Instruct-2507-numallama --local-dir models/qwen3-30b
./runq models/qwen3-30b/qwen3-30b-a3b-instruct-2507-q4.bin -z models/qwen3-30b/tokenizer.bin -m chat
./runq models/qwen3-30b/qwen3-30b-a3b-instruct-2507-q4.bin -z models/qwen3-30b/tokenizer.bin -m server -P 8080
```

聊天启动时会询问可选系统提示（回车跳过）。每次回复后会打印提示/生成速度以及上下文窗口使用量。工具只能访问 `config/tools.json` 中 `"root"` 指定的目录（默认为仓库目录）；命令执行不经过隐式 shell。

### 预转换模型

转换后的模型发布在 Hugging Face，可跳过转换步骤。每个仓库包含 Q4 和/或 Q8 文件、`tokenizer.bin`、原模型许可证，以及带精确命令和实测速度的模型卡。

| 仓库（`huggingface.co/miloserdev/...`） | 文件 | 许可证 |
|---|---|---|
| [Qwen3-30B-A3B-Instruct-2507-numallama](https://huggingface.co/miloserdev/Qwen3-30B-A3B-Instruct-2507-numallama) | Q4 19 GB, Q8 32 GB | Apache 2.0 |
| [Qwen3.8-27B-numallama](https://huggingface.co/miloserdev/Qwen3.8-27B-numallama) | Q4 18 GB, Q8 29 GB | Apache 2.0 |
| [Qwen2.5-7B-Instruct-numallama](https://huggingface.co/miloserdev/Qwen2.5-7B-Instruct-numallama) | Q8 8 GB | Apache 2.0 |
| [Qwen2.5-3B-Instruct-numallama](https://huggingface.co/miloserdev/Qwen2.5-3B-Instruct-numallama) | Q4 2.1 GB, Q8 3.3 GB | Qwen Research（非商用） |
| [Llama-3.1-8B-Instruct-numallama](https://huggingface.co/miloserdev/Llama-3.1-8B-Instruct-numallama) | Q4 5.5 GB, Q8 8.5 GB | Llama 3.1 Community License |
| [Llama-3.2-3B-Instruct-numallama](https://huggingface.co/miloserdev/Llama-3.2-3B-Instruct-numallama) | Q4 2.2 GB, Q8 3.4 GB | Llama 3.2 Community License |
| [Llama-3.2-1B-Instruct-numallama](https://huggingface.co/miloserdev/Llama-3.2-1B-Instruct-numallama) | Q8 1.3 GB | Llama 3.2 Community License |

去审查版本（由作者移除拒答，许可证与原版相同）：
[Qwen3-30B-A3B-Instruct-2507](https://huggingface.co/miloserdev/Qwen3-30B-A3B-Instruct-2507-abliterated-numallama)、
[Qwen3.8-27B](https://huggingface.co/miloserdev/Qwen3.8-27B-abliterated-numallama)、
[Qwen2.5-7B-Instruct](https://huggingface.co/miloserdev/Qwen2.5-7B-Instruct-abliterated-numallama)、
[Llama-3.1-8B-Instruct](https://huggingface.co/miloserdev/Llama-3.1-8B-Instruct-abliterated-numallama)、
[Llama-3.2-3B-Instruct](https://huggingface.co/miloserdev/Llama-3.2-3B-Instruct-abliterated-numallama)。

Llama 模型：Built with Llama。其使用受 Llama 3.1 / 3.2 Community License 及 Meta Acceptable Use Policy 约束（包含在每个仓库中或链接自模型卡）。

这些文件是 numallama 自有格式，不是 GGUF，不能用于 llama.cpp、Ollama 或 transformers。

### 自行转换模型

```bash
# 1. 构建
make

# 2. 下载 Hugging Face 模型（safetensors）并转换一次
pip install numpy huggingface_hub
hf download Qwen/Qwen3-30B-A3B-Instruct-2507 --local-dir hf/qwen3-30b
python3 scripts/export_hf_q8.py   hf/qwen3-30b qwen3_30b_q80.bin       # int8 权重（约 32 GB）
python3 scripts/export_tokenizer.py hf/qwen3-30b qwen3_tokenizer.bin    # Llama 3 无需（已内置）

# 3. 可选：4-bit。先用 Q8 模型采集重要性统计，再导出 Q4（约 19 GB，更快）
./runq qwen3_30b_q80.bin -z qwen3_tokenizer.bin -m imatrix -i data/calibration.txt -o qwen3_30b.imx
python3 scripts/export_hf_q8.py hf/qwen3-30b qwen3_30b_q4.bin --q4 --imatrix qwen3_30b.imx

# 4. 聊天（输入消息，`exit` 退出）；-f 为模型启用工具
./runq qwen3_30b_q4.bin -z qwen3_tokenizer.bin -m chat -f config/tools.json -t 0.6
```

`scripts/export_hf_q8.py` 支持 Llama 3.x、Qwen2.5、Qwen3、Qwen3-MoE、Qwen3.5 / 3.8。

```bash
# Llama 3.x：权重 + 内置 tokenizer
python3 scripts/export_hf_q8.py /path/to/Llama-3.1-8B-Instruct llama31_8b_q80.bin
# 4-bit：用 Q8 模型采集重要性矩阵再导出（wv 默认保持 Q8）
./runq llama31_8b_q80.bin -m imatrix -i data/calibration.txt -o llama31_8b.imx
python3 scripts/export_hf_q8.py /path/to/Llama-3.1-8B-Instruct llama31_8b_q4.bin --q4 --imatrix llama31_8b.imx
python3 scripts/export_hf_q8.py /path/to/model model_q4.bin --q4 wq,wk,wo,w1,w3   # 显式指定类别（w2 最敏感）

# Qwen3-MoE（如 Qwen3-30B-A3B-Instruct-2507）：Q8 约 32 GB
python3 scripts/export_hf_q8.py /path/to/Qwen3-30B-A3B-Instruct-2507 qwen3_30b_a3b_q80.bin
python3 scripts/export_tokenizer.py /path/to/Qwen3-30B-A3B-Instruct-2507 qwen3_tokenizer.bin
# ... Q4 约 17 GB（逐专家重要性；EXPORT_PROCS 限制量化进程数）
./runq qwen3_30b_a3b_q80.bin -z qwen3_tokenizer.bin -m imatrix -i data/calibration.txt -o qwen3_30b.imx
EXPORT_PROCS=24 python3 scripts/export_hf_q8.py /path/to/Qwen3-30B-A3B-Instruct-2507 qwen3_30b_a3b_q4.bin --q4 --imatrix qwen3_30b.imx

# Qwen3.8 稠密（混合线性注意力），如 Qwen3.8-27B：Q8 约 29 GB，Q4 约 17 GB
python3 scripts/export_hf_q8.py /path/to/Qwen3.8-27B qwen38_27b_q80.bin
python3 scripts/export_tokenizer.py /path/to/Qwen3.8-27B qwen38_tokenizer.bin
./runq qwen38_27b_q80.bin -z qwen38_tokenizer.bin -m imatrix -i data/calibration.txt -o qwen38_27b.imx
python3 scripts/export_hf_q8.py /path/to/Qwen3.8-27B qwen38_27b_q4.bin --q4 --imatrix qwen38_27b.imx

# Qwen2.5：校准、用 SmoothQuant 导出、导出其 tokenizer
python3 scripts/calibrate.py /path/to/Qwen2.5-7B-Instruct calib.txt qwen7b.npz
python3 scripts/export_hf_q8.py /path/to/Qwen2.5-7B-Instruct qwen7b_q80.bin --imatrix qwen7b.npz --smooth 0.5
python3 scripts/export_tokenizer.py /path/to/Qwen2.5-7B-Instruct qwen7b_tokenizer.bin
```

**校准文本。** `-m imatrix` 只测量每层哪些输入通道信号最强，Q4 舍入随后在这些通道上保持较小误差。它不会训练模型，也不会改变模型回答所用的语言。`data/calibration.txt`（约 23k token）约三分之一英文、三分之一俄文，其余为中文和代码（C、Python、shell），因此 Q4 模型在三种语言中都能保持质量。如主要使用其他语言或领域，可追加自己的文本（每种语言几千 token 即足够）或通过 `-i` 指定其他文件。请在未使用 `--smooth` 导出的模型上采集 `-m imatrix` 统计。旧版对称 Q4 文件会被拒绝，需要重新导出。

**Inkling-2-Mini 与 GLM。** Inkling-2-Mini 使用独立的 `INK2JSON` 容器（仅文本主干；详见 [INKLING.md](INKLING.md)）：

```bash
python3 scripts/export_inkling.py model-00001-of-00001.safetensors inkling_mini_q4.ink2
python3 scripts/export_inkling.py model-00001-of-00001.safetensors inkling_mini_q8.ink2 --experts q8
```

GLM-5.3-Flash 使用 `scripts/export_glm5next.py`（约 330 GB FP8/BF16 检查点的流式、可恢复导出）：

```bash
python3 scripts/export_glm5next.py plan  /path/to/glm-5.3-flash glm53_flash.bin [--q4 kinds]
python3 scripts/export_glm5next.py shard glm53_flash.bin shard.safetensors
python3 scripts/export_glm5next.py check glm53_flash.bin
```

### 运行

```bash
# 聊天（默认使用 Llama 3 tokenizer: data/tokenizer.bin）
./runq llama31_8b_q80.bin -m chat -t 0.7

# 带工具的聊天（Qwen tokenizer）
./runq qwen7b_q80.bin -z qwen7b_tokenizer.bin -m chat -f config/tools.json -t 0.6

# 使用草稿模型的推测解码（相同 tokenizer，较小的模型）
./runq llama31_8b_q80.bin -m chat -d llama32_1b_q80.bin

# 普通生成
./runq llama31_8b_q80.bin -t 0 -n 256 -i "Once upon a time"

# OpenAI 兼容服务器
./runq qwen3_30b_q4.bin -z qwen3_tokenizer.bin -m server -P 8080 -c 32768 -t 0.7

# 采集 Q4 重要性矩阵
./runq model.bin -z tokenizer.bin -m imatrix -i data/calibration.txt -o model.imx
```

Inkling-2-Mini 使用独立的 `INK2JSON` 容器（仅文本主干；详见 [INKLING.md](INKLING.md)），`runq` 会在普通生成、聊天和 HTTP 服务器中自动识别：

```bash
./runq inkling_mini_q4.ink2 -z inkling2_tokenizer.bin -m generate -i "The capital of France is" -n 16 -t 0
./runq inkling_mini_q4.ink2 -z inkling2_tokenizer.bin -m chat -i "What is the capital of France?" -n 128 -t 0
./runq inkling_mini_q4.ink2 -z inkling2_tokenizer.bin -m server -P 8080 -c 8192
```

`scripts/export_inkling.py` 默认导出 Q4 专家（容器 17.0 GB）；`--experts q8` 将反量化后的 NVFP4/MXFP8 源保持在 8-bit（27.7 GB）。在固定提示 "The capital of France is" 上，两种容器都保持 top-1 为 Paris 且 top-10 重合 10/10；相对 IQ4_NL oracle，Q4 的 KL 为 0.0608，Q8 为 0.0588，Q4 与 Q8 之间 KL 为 0.0061。

模型选择（2 x Altra Max、双 socket 解码速度）：

| 模型 | 文件 | 速度 | 说明 |
|---|---|---|---|
| Llama 3.2 3B Instruct, Q8 | 3.4 GB | 76 tok/s | 小而快，内置 tokenizer |
| Qwen3-30B-A3B-Instruct-2507, Q4 | 19 GB | 91 tok/s | 混合专家：快且好，推荐聊天使用 |
| Qwen3.8-27B, Q4 | 18 GB | 17 tok/s | 稠密，回答最强；`-r 1` 启用推理 |
| Llama 3.1 8B Instruct, Q8 / Q4 | 8.5 / 5.5 GB | 39 / 59 tok/s | |

以上速度为 2026-11-18 的短上下文基线。最新长上下文、连续批处理、线程扩展、多副本与 Inkling 数据见 [BENCHMARKS.md](BENCHMARKS.md)。

仅用单个 socket：`-N 1`（或在 `numactl` 下运行）。减少线程：`-T <n>`。更长上下文：`-c <tokens>`。小模型处理俄语（及其他非英语文本）时，温度建议保持在 0.6-0.7 左右。

### 命令行选项

| 选项 | 说明 |
|---|---|
| `-T <n>` | 线程数（默认 0 = 自动使用所选 NUMA 节点的空闲 CPU，每节点最多 96） |
| `-N <n>` | 使用的 NUMA 节点数（默认 0 = 全部），权重在节点间切分 |
| `-c <n>` | 上下文窗口（KV 缓存大小），默认 8192 |
| `-K i8\|f32` | KV 缓存格式：`i8`（默认，每 64 组 scale + int8 点积）或 `f32`（全精度，约 4 倍内存） |
| `-k <n>` | 提示查找推测解码的最大草稿长度，默认 8，`0` = 关闭（MoE 自适应；混合模型关闭） |
| `-m server` | OpenAI 兼容 API 服务器 |
| `-H <addr>` | 服务器监听地址，默认 `127.0.0.1`（`0.0.0.0` 对外暴露） |
| `-P <port>` | 服务器端口，默认 8080 |
| `-A <key>` | 服务器 API 密钥（要求 `Authorization: Bearer <key>`） |
| `-W <dir>` | 会话目录（journal + 状态转储，默认 `workspace/sessions`，`none` 禁用） |
| `-J <n>` | 服务器并发解码会话数（稠密/MoE 连续批处理），默认 4（`1` = 串行） |
| `-r <0\|1>` | Qwen3.5 / 3.8：`1` = 显示思考过程，默认 `0` = 直接回答 |
| `-o <file>` | `-m imatrix` 的输出（`--q4 --imatrix` 所需的重要性统计） |
| `-d <file>` | 推测解码用的草稿模型 |
| `-f <file>` | 工具配置文件，在聊天模式启用工具调用 |
| `-t`, `-p`, `-s` | 温度、top-p、随机种子 |
| `-y`, `-i` | 系统提示、首条用户消息（聊天）/ 提示文本（生成） |
| `-n <n>` | 生成步数，默认 4096，`0` = 最大序列长度 |
| `-z <tokenizer>` | 自定义 tokenizer 路径（Llama 3 默认内置 `data/tokenizer.bin`） |

每次回复后聊天模式向 stderr 输出
`[prompt N tok X tok/s | reply M tok Y tok/s | context a/b | draft accepted c/d]`。

环境变量：`RUNQ_PIN=1` 保持线程绑定、`RUNQ_PIN=0` 禁用手动放置；`RUNQ_BARBENCH=1` 启动时打印节点与跨节点屏障延迟；`RUNQ_KV_RESIDENT_MB` 与 `RUNQ_DUMP_SECS` 设置连续批处理服务器的常驻会话 KV 预算与转储间隔；`RUNQ_MEM_AVAILABLE_MB` 覆盖自动上下文/`-J` 规划使用的可用内存（便于在大主机上模拟低内存预算）。

Inkling 环境变量：`INKLING_THREADS` 或 `-T` 设置 OpenMP 线程数（默认 min(32, cores)）；进程启动时会自动 re-exec 一次以设置活跃等待与线程绑定（`INKLING_OMP_TUNED=1` 跳过，显式 `OMP_*` 优先）；`make OPENMP=` 关闭 OpenMP 构建；`INKLING_KV=i8` 启用 int8 K/V 缓存（默认 f32）；`INKLING_EXPERT_CACHE_MB=<n>` 以 LRU 淘汰限制打包专家缓存（64-256 MB 可省约 9 GB RSS，解码慢约 17-19%；默认不限）；`INKLING_MAX_PROMPT` 默认 4096（`0` 禁用长提示保护）；`INKLING_PROFILE=1` 输出分阶段耗时。

### HTTP 服务器

```bash
./runq qwen3_30b_q4.bin -z qwen3_tokenizer.bin -m server -P 8080 -c 32768 -t 0.7
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
r = client.chat.completions.create(model="any", messages=[{"role": "user", "content": "Hi!"}])
print(r.choices[0].message.content)
```

| 端点 | 支持 |
|---|---|
| `POST /v1/chat/completions` | `messages`（system / developer / user / assistant / tool）、`stream`（SSE）与 `stream_options.include_usage`、`tools` + `tool_calls`（含流式）、`tool_choice: "none"`、`temperature`、`top_p`、`min_p`、`presence_penalty`、`frequency_penalty`、`seed`、`max_tokens` / `max_completion_tokens`、`stop`；Qwen3.5 / 3.8 通过 `reasoning_effort` 或 `chat_template_kwargs.enable_thinking` 控制推理并返回 `reasoning_content`。仅当 `temperature > 0` 时应用惩罚项；贪心解码保持无惩罚，使推测验证仍然精确。 |
| `GET /v1/models` | 已加载模型（以文件名命名） |
| `GET /v1/sessions` | 已知会话（id、tokens、live）及磁盘上的状态文件 |
| `GET /metrics` | 运行时间、请求数、prompt/completion/cached token、会话、active/queued（设置 `-A` 时需 API 密钥） |
| `GET /health` | `{"status": "ok"}` |

- 默认仅监听 `127.0.0.1`；`-H 0.0.0.0` 暴露到网络，`-A <key>` 要求 `Authorization: Bearer <key>`。没有 TLS，公网访问请置于反向代理之后。
- **连续批处理**（适用于稠密与 MoE 模型，`-J <n>`，默认 4）：最多 n 个会话在一次权重读取中各自解码一个 token，每个会话拥有独立 KV 缓存。在 Qwen3-30B-A3B 上实测（2 sockets、i8 KV）：4 会话 x 128 token 聚合 104-109 tok/s，而 `-J 1` 为 65-73 tok/s（1.5-1.6x）；2 会话为 1.24x。混合模型 Qwen3.5 / 3.8 与 GLM 保持串行循环。v1 中预填充是阻塞的：新的长提示会暂停其他流直至完成；推测解码在批处理路径下关闭。每个会话独占完整 `-c` 大小的缓存（Qwen3-30B 32k 时 i8 约 0.55 GiB）；`-J 1` 恢复一次处理一个请求的行为。
- **运维。** SIGINT/SIGTERM 停止接收新请求；已激活的稠密/MoE 解码会话最多排空 `SRV_DRAIN_SECS`（默认 10）秒，然后以结束块和 `[DONE]` 收尾，排队的串行请求返回 503。阻塞中的预填充仍会运行到结束（分块预填充留待后续实现）。`/metrics` 报告 request/token/cache/active/queue 计数，可用于健康看板和自动扩缩容。
- **多核扩展。** 解码受带宽/延迟限制：线程数远未到 256 就停止带来收益，超订阅（`-T 240`）反而更慢。Qwen3-30B-A3B Q4 单进程：`-J 16 -T 128` 约 229 tok/s，`-J 32` 约 238。更有用的单位是拥有独立队列和 KV 缓存的 **NUMA 本地副本**。满载 J16（128 客户端）实测聚合：**8 x T16/J16 704.3 tok/s**、8 x T32/J16 668.7、16 x T16/J16 598.9；用满 256 核慢于 128 核的 8 x T16 布局，8 x T16/J32（256 客户端）降至 472.8。启动命令为 `scripts/serve_replicas.sh MODEL TOKENIZER 8 16 16 19000 8192`：每个副本获得不相交的 CPU 切片和节点本地内存绑定（`numactl --physcpubind/--membind`），因此不会跨越 CCIX。前面放置 `scripts/replica_router.py 8080 127.0.0.1:19000 ...`：新 `session_id` 轮询分配并保持粘性，使每个对话的 KV 留在同一副本上；SSE 逐块转发。每个副本加载自己的模型拷贝，需预算 RAM（Qwen3-30B Q4 每个约 19 GB）；剩余核心可留给路由器、其他模型或操作系统。
- 请求之间保留 KV 缓存：逐轮增长的对话只处理新消息（`usage.prompt_tokens_details.cached_tokens`）。混合模型（Qwen3.5 / 3.8、GLM）只能从前一提示末尾（或开头）恢复。
- **会话跨重启保留。** 每个对话记录到 `<session_dir>/<id>.jsonl`（含完整请求体），其 token 历史与模型状态（KV 缓存 / 循环状态 + GLM latent / indexer 缓存）转储到 `<session_dir>/<id>.bin`（按增长 2048 token 或 30 秒节流），重启后客户端重连无需重新处理历史。转储按 head-major 排列并记录 KV 格式：int8（默认）使缓存部分缩小 4 倍（Qwen3.8-27B 在 131k token 时 16 GB -> 4 GB）。旧版本（格式 v1）的转储会被忽略并重建。会话 id 来自请求的 `session_id` / `conversation_id` 字段或 `x-opencode-session-id`（也支持 `x-session-id`、`x-conversation-id`）头；没有时使用单个 `default` 会话。会话还保留内存快照：在对话间切换（或恢复已转储会话）只是内存拷贝，无需重新预填充。使用连续批处理（`-J > 1`）时，每个活跃会话的缓存跨轮**常驻**，正常追问无需分配缓存、磁盘恢复或转储。常驻集合按可用 RAM 做 LRU 上限（`RUNQ_KV_RESIDENT_MB`；默认 `MemAvailable` 的四分之一，最多 32 GiB）；每 `RUNQ_DUMP_SECS` 秒（默认 300）以及被淘汰时转储缓存。`-W <dir>` 设置会话目录（默认 `workspace/sessions`，`-W none` 禁用）。`GET /v1/sessions` 列出已知会话。opencode 等客户端会自动发送会话头，因此重启服务器后可继续 opencode 对话。流式响应立即发送响应头并在预填充期间发送 keep-alive 注释，避免慢首 token 触发客户端超时。
- **系统提示只处理一次。** Agent 客户端每个会话都会发送相同的庞大系统提示（工具 + 说明，通常 >10k token）。服务器捕获该前缀结束时（最多 8 个不同前缀）的模型状态，并为共享该前缀的任意会话恢复，因此新 opencode 会话的首个请求只需处理自己的尾部——11k token 系统提示约 5 分钟的预填充变为亚秒级状态加载。仅长度至少 2048 token 的前缀占用槽位，短标题/旁路请求不会挤掉 agent 前缀。
- 工具由客户端执行；`-f` 沙箱仅用于 CLI 聊天。
- 不支持：`/v1/completions`、`/v1/embeddings`、图像和音频、`n > 1`、`logprobs`、`response_format`（JSON 模式）、用 `tool_choice: "required"` 强制调用。
- `tests/server_test.py` 使用官方 `openai` Python 客户端检查以上全部行为。

Inkling 服务器一次处理一个请求并保持单轮多轮会话缓存（prompt token + 48 槽状态 + 最后 logits）；发送上一轮助手 `reasoning_content` 与 `content` 的客户端可复用它（新的 `session_id` 重置缓存）。流式使用带预填充 keep-alive 的 SSE，并单独返回 `reasoning_content` 与 `content`；支持 `stop`、`min_p`、presence/frequency 惩罚、seed、`reasoning_effort` 和 `stream_options.include_usage`；客户端工具使用模型原生的 `tool_declare`/`content_invoke_tool_json` token 并返回 OpenAI `tool_calls`。`/metrics` 暴露 requests/tokens/cache hits/errors，SIGINT/SIGTERM 触发优雅关闭。并发请运行多个实例并用 `scripts/replica_router.py` 分发。`-J` 不适用于 Inkling 前向；`-T` 设置其 OpenMP 线程数（默认 min(16, cores)）。由于其预填充是逐 token 的，超过 `INKLING_MAX_PROMPT`（默认 4096）的请求会以明确的 400 拒绝而不是长时间阻塞；设置 `INKLING_MAX_PROMPT=0` 可禁用该保护。Agent 客户端（opencode）请使用批处理 Qwen/稠密服务器。

### 测试

```bash
make tests
# 相对独立 fp32 numpy 参考的 logits 校验（KL、top-1 一致率）
tests/dump_logits model.bin data/tokenizer.bin 64 logits.bin "some text" > ids.txt
python3 tests/ref_logits.py /path/to/hf-model ids.txt logits.bin
# tokenizer 与由 tokenizer.json 构建的参考 BPE 对比（Qwen 使用 NDIG=1）
tests/encode data/tokenizer.bin 128256 0 < corpus.txt > c.txt
TOKJSON=/path/to/tokenizer.json python3 tests/tok_ref.py < corpus.txt > p.txt && diff c.txt p.txt
# 批量预填充 / 多 token 步 / 草稿循环与普通解码对比
tests/check_batch model.bin 64 300
tests/check_multi model.bin
tests/check_draft main.bin draft.bin
# OpenAI 兼容服务器（使用官方 openai 客户端，pip install openai）
./runq model.bin -m server -P 18080 & python3 tests/server_test.py http://127.0.0.1:18080/v1
```

numpy 参考校验（`tests/ref_*.py`、`dump_logits`）要求 `RUNQ_KV=f32`，因为默认 int8 KV 会引入约 0.005 KL。修改内核后至少运行 `tests/check_batch <model> 192 64`（同时测试 `RUNQ_KV=f32`），修改 `forward_sessions` / KV 存储后运行 `tests/check_seqs <model> 64`；`tests/check_inkling <model.ink2>` 校验 INK2 加载器（会写出 `/dev/shm/inkling2/logits_ours.bin`，可用 `scripts/compare_inkling_logits.py` 对比）。

## 限制

- 仅支持 Linux（pthreads、NUMA 系统调用、futex）；可移植 C/NEON 回退路径正确但未调优，x86-64 不是主要优化目标。
- 仅支持文本：Qwen3.5 / 3.8、Inkling-2-Mini 与 GLM-5.3-Flash 不包含视觉塔、音频或 MTP 头。
- Inkling-2-Mini 的前向是逐 token 的（暂不支持批量预填充）：服务器一次只处理一个请求，`-J` 不适用；超过 `INKLING_MAX_PROMPT`（默认 4096）的长提示会被直接以 400 拒绝；不支持服务端 `-f tools.json` 工具执行，客户端工具每次助手回合仅支持一个调用；Q4/Q8 容器是 numallama 自有格式而非 GGUF，导出脚本是复现的最终依据。打包专家缓存无上限时最多可能增长约一份额外模型拷贝（Q4 约 +16 GB），低内存设备应设置 `INKLING_EXPERT_CACHE_MB`。
- Qwen3.5 / 3.8 混合模型与 GLM 仅走串行服务器路径（`-J 1`）；混合模型关闭推测解码（循环状态无法回滚被拒绝的草稿）；GLM 的推测解码也默认关闭。
- 连续批处理（`-J > 1`）的预填充在 v1 中阻塞其他流，推测解码在该路径下关闭；每个会话独占完整 `-c` 大小的 KV 缓存（int8 格式在 Qwen3-30B 32k 下约 0.55 GiB）。
- 服务器不支持 `/v1/completions`、`/v1/embeddings`、图像与音频、`n > 1`、`logprobs`、`response_format`（JSON 模式）以及 `tool_choice: "required"`；不提供 TLS；无会话头时只有一个 `default` 会话；旧版本（格式 v1）的会话转储会被忽略并重建。
- 模型文件为 numallama 自有 `.bin` / `.ink2` 格式，不能与 llama.cpp、Ollama 或 transformers 通用；旧版对称 Q4 文件需要重新导出。
- 许可证：代码为 MIT（见 `LICENSE`），与上游项目 [llama2.c](https://github.com/karpathy/llama2.c) 和 [llama3.c](https://github.com/jameswdelancey/llama3.c) 相同。`data/tokenizer.bin` 由 Meta Llama 3 tokenizer 转换而来，受 [Llama 3 Community License](https://www.llama.com/llama3/license/) 约束，不适用 MIT 许可证。模型权重不包含在本仓库中，转换后的模型沿用原模型许可证。
