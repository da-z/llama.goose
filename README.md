# llama.goose

> [!WARNING]
> **Experimental project:** `llama.goose` is under active development. APIs, file layouts, CLI flags, and behavior may change without notice. It is not intended for production use.

A clean-room, AnTT-verified LLM inference engine written in pure [Goose](https://github.com/aardappel/goose), inspired by [llama.cpp](https://github.com/ggml-org/llama.cpp) and [basalt](https://github.com/jesdga95/basalt). It runs GGUF v2/v3, `.basalt` v2/v3 (NVFP4 + DFlash-2 / MTP), and Hugging Face `safetensors` (including MLX 4-bit and 8-bit) models on **CUDA (PTX + CUDA Graphs + Blackwell FP4)**, **ROCm/HIP (HIPRTC + HIP Graphs)**, **Vulkan 1.4**, **Apple Silicon Metal**, and **x86-64 SIMD CPUs** on Linux, Windows, and macOS — with no Python, C++, CUDA Toolkit, ROCm SDK, or hand-written GLSL dependencies.

**Website:** [da-z.github.io/llama.goose](https://da-z.github.io/llama.goose/) · **Releases:** [github.com/da-z/llama.goose/releases](https://github.com/da-z/llama.goose/releases)

`llama.goose` imports [`honk`](https://github.com/da-z/honk) (`da-z/honk@v0.4.1`) for its OpenAI-compatible HTTP/SSE server and bundled Inertia.js v3 Web UI (`--ui`), `vk_compute` from [`goose-gpu`](https://github.com/da-z/goose-gpu) (`da-z/goose-gpu@v0.1.0`) for vendor-agnostic Vulkan 1.4 and native Apple Silicon Metal compute, and `tensor` from [`goose-tensor`](https://github.com/da-z/goose-tensor) (`da-z/goose-tensor@v0.1.0`) for dual-target cooperative-matrix and DP4A GEMM kernels directly as Goose packages. The `upstream/goose-antt` and `upstream/rattle` submodules are only needed to re-run AnTT formal proofs (`goose-antt verify core`) or recompile SPIR-V and Metal MSL shaders (`goose-antt compile-gpu [--target metal]`).

## Supported formats and backends

| Layer | Implementation | Details |
| --- | --- | --- |
| GGUF v2/v3 (`src/gguf.goose`) | Pure-Goose parser and BPE encoder | Reads `F32`, `F16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q8_0`, `Q4_K`, `Q6_K` (plus compile-tested `Q5_K`), `TQ1_G` (`Loyal Puli 1.5`), and `PTQ1_S` (`Pack of Pups`). Non-`Q4_0` standard GGUF weights are lossily repacked to symmetric Group-32 `Q4_0` at load time. Supports untied `output.weight`, architecture metadata, `tokenizer.ggml.tokens`, and `tokenizer.ggml.merges` via FNV-1a hash tables (`--prompt`, `--n-gen`, `--max-seq`, `--profile`). |
| `.basalt` v2/v3 (`src/basalt_fmt.goose`, `src/basalt.goose`, `src/inkling2.goose`, `src/qwen_mtp.goose`) | Native `"BASALTMF"` NVFP4 engines (Qwen4 35B-A3B + Inkling 2 Mini) | 6-bank VRAM and host-mapped PCIe 5.0 NVFP4 expert tiering, Belady topic-aware prefill pre-warming, TinyLFU adaptive GPU VRAM swapping, optional Lagrangian rate-distortion VRAM routing (`--route-prior`), built-in 5-layer `Q8_0` DFlash-2 (`--dflash`) or 1-layer `Q8_0`+`Q2_0` MTP (`--mtp`, `--mtp-th`) speculative decoding + `SuffixDrafter`, `B=512` cooperative-matrix prefill, and native 24L/48-visit looped Inkling 2 Mini execution with embedded 5-layer DFlash-2 block-diffusion drafting and batched `B=8` expert-grouped verification (Block AttnRes, 4-tap ShortConv, 3-way parallel low-rank loop controllers, relative bias, sink, and softcapped NVFP4 MoE). |
| Hugging Face `safetensors` and MLX (`src/safetensors.goose`) | File or model-directory loader | Accepts a `model.safetensors` file or model directory (`--model /path/to/model_dir`), parses sibling `config.json` and `tokenizer.json` (both `"a b"` and `["a", "b"]` merges, `added_tokens`, and UTF-8 JSON escapes), dequantizes `BF16`/`F16`/`F32` and MLX 4-bit/8-bit (`U32` + `.scales` + `.biases`, `group_size=32/64/128`) in parallel (`par for`), and permutes HF half-rotated RoPE rows into GGUF interleaved order. |
| CUDA PTX + Graphs (`--target cuda`) | Same `.goose` kernels compiled to PTX (`sm_89` / Blackwell `sm_120a`) | Dynamically loads `libcuda.so.1` (Linux) or `nvcuda.dll` (Windows) with zero `libcudart` dependency. Executes barrier-grouped parallel CUDA Graph DAGs and native Blackwell `cvt.rn.f16x2.e2m1x2` + `__hfma2` FP4 MoE (`165–190 tok/s` on Inkling 2 Mini at 32K context on RTX 5080). |
| ROCm/HIP + Graphs (`--target hip`) | Same `.goose` kernels compiled to zero-header HIP C | Dynamically loads `libamdhip64.so` + `libhiprtc.so` (Linux) or `amdhip64.dll` + `hiprtc64.dll` (Windows) with zero ROCm SDK link dependencies. Compiles for the detected AMD architecture via HIPRTC (`gfx1036` / RDNA 2/3/4 / CDNA) and runs parallel HIP Graph DAGs. Override backend selection with `LLAMA_GOOSE_BACKEND=hip\|vulkan`. |
| Vulkan 1.4 GPU (`gpu/` + `goose-tensor`) | 186 model shaders across 11 modules + 15 dual-target `goose-tensor` shaders | Compiled via `goose-antt compile-gpu`. Dynamically loads `libvulkan.so.1` (Linux) or `vulkan-1.dll` (Windows). Uses `requiredSubgroupSize = 32`, `VK_KHR_cooperative_matrix` (auto-gated for RDNA 2 / older GPUs), hardware DP4A, 128-bit `uvec4` loads, 4-warp Split-T FlashAttention, and pre-recorded multi-slot command buffers. |
| Apple Silicon Metal (`--target metal`) | Same `.goose` kernels compiled to native MSL | Uses `simdgroup_half8x8` / `simdgroup_multiply_accumulate`, unified `MTLResourceStorageModeShared` memory, and a 256-entry PSO cache with no Objective-C++ or extra linker flags. |
| AVX-512 / AVX2 CPU (`src/main.goose`, `src/cpu_nvfp4.goose`) | Multi-threaded pure-Goose SIMD kernels | 32-row (`2×16`) dual-accumulator SIMD `Q4_0` GEMV (`simd for l in 16`) with algebraic `-8 * sum(x_g)` bias hoisting, 4-register SIMD GQA attention, parallel SwiGLU, and a zero-gather pure-Goose NVFP4 MoE engine (`68.63 GB/s` on Ryzen 7 9800X3D). |
| Server & bundled Web UI (`src/server.goose`, `src/ui.goose`) | `honk@v0.4.1` HTTP/SSE + Inertia.js v3 | Single binary ships both the OpenAI-compatible REST/SSE server (`--serve`) and an embedded Web UI (`--ui`, with CSS, JS, Geist fonts, and logo compiled via `embed_file`) supporting queue/steer while streaming, live GPU telemetry, context inspection, and opt-in web browsing. |

## Installation

### Prebuilt binaries (Linux x86_64 and Windows x86_64)

Download the latest self-contained release archive from [GitHub Releases](https://github.com/da-z/llama.goose/releases/latest). The Linux binary links only `libc` and `libm`; the Windows `.exe` links only `KERNEL32`, `WS2_32`, and Windows UCRT. Both load CUDA (`libcuda.so.1` / `nvcuda.dll`), ROCm/HIP (`libamdhip64.so` / `amdhip64.dll`), or Vulkan 1.4 (`libvulkan.so.1` / `vulkan-1.dll`) dynamically at runtime and dispatch SSE2, AVX2, or AVX-512 automatically.

**Linux x86_64:**

```bash
curl -fsSLO https://github.com/da-z/llama.goose/releases/latest/download/llama-goose-v0.2.0-linux-x86_64.tar.gz
curl -fsSLO https://github.com/da-z/llama.goose/releases/latest/download/SHA256SUMS.txt
sha256sum -c --ignore-missing SHA256SUMS.txt

tar -xzf llama-goose-v0.2.0-linux-x86_64.tar.gz
install -Dm755 llama-goose ~/.local/bin/llama-goose
```

**Windows x86_64:**

Download `llama-goose-v0.2.0-windows-x86_64.zip` from [GitHub Releases](https://github.com/da-z/llama.goose/releases/latest), extract `llama-goose.exe`, and run it directly from PowerShell or Command Prompt (`llama-goose.exe --model ... --gpu`).

For GPU inference, only the standard vendor graphics driver is required (NVIDIA driver for CUDA/Vulkan, AMD Adrenalin/ROCm or Mesa RADV for HIP/Vulkan, Intel ANV for Vulkan). CPU inference (`--cpu`) requires no GPU driver.

### Build from source (Linux and macOS Apple Silicon)

Requires [`goose`](https://github.com/aardappel/goose) on `PATH` and `clang`:

```bash
git clone --recursive https://github.com/da-z/llama.goose.git
cd llama.goose

mkdir -p bin
# Portable x86_64 binary with runtime SSE2/AVX2/AVX-512 dispatch (or use --simd native for this machine)
GOOSE_CC=clang goose build --simd sse2+ --stack-reserve 16G src/main.goose -o bin/llama-goose
```

`--stack-reserve 16G` reserves virtual address space (no physical RAM until touched) for multi-GB GGUF and `.basalt` models.

## Downloading models from Hugging Face

Install the Hugging Face CLI (`hf`):

```bash
curl -LsSf https://hf.co/cli/install.sh | bash -s
```

If a repository is gated, sign in once with `hf auth login`.

### Recommended models

| Model | Format | Size | Min VRAM / RAM | Best for | Hugging Face download command |
| --- | --- | ---: | ---: | --- | --- |
| **Qwen4 35B-A3B NVFP4 (Official Basalt)** | `.basalt` (NVFP4 + built-in DFlash-2 & MTP) | ~34 GB disk | 16 GB VRAM + 32 GB RAM | Flagship coding & reasoning (`197–295 tok/s` via PCIe 5.0 tiering) | `hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir ./models` ([HF](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt)) |
| **Qwen4 35B-A3B NVFP4 (Uncensored)** | `.basalt` (NVFP4 + built-in DFlash-2 & MTP) | ~34 GB disk | 16 GB VRAM + 32 GB RAM | Uncensored Qwen4 35B-A3B variant | `hf download da-z/Qwen4-35B-A3B-Uncensored-NVFP4-Basalt Qwen4-35B-A3B-Uncensored-NVFP4.basalt --local-dir ./models` |
| **Inkling 2 Mini NVFP4 (Uncensored)** | `.basalt` (NVFP4) | Compact | 8–16 GB VRAM | Fast uncensored `.basalt` variant | `hf download da-z/Inkling-2-Mini-Uncensored-NVFP4-Basalt --local-dir ./models/inkling-2-mini` |
| **Loyal Puli 1.5 30B** | GGUF `TQ1_G` (1.60 bpw ternary) | ~7 GB | 8 GB VRAM | High-throughput 30B MoE (`79–350 tok/s`) | `hf download LoyalAI/Loyal-Puli-1.5-30B-GGUF Loyal-Puli-1.5-30B-TQ1_G.gguf --local-dir ./models` |
| **Llama 3.2 1B Instruct** | GGUF `Q4_K_M` / `Q4_0` | 737–770 MB | 2 GB VRAM or CPU | Fast local assistant (`726 tok/s` Vulkan, `4,678 tok/s` prefill, `206 tok/s` M2 Max, `73 tok/s` CPU) | `hf download bartowski/Llama-3.2-1B-Instruct-GGUF Llama-3.2-1B-Instruct-Q4_K_M.gguf --local-dir ./models` |
| **SmolLM2 135M Instruct** | GGUF `Q4_K_M` / `Q4_0` | 85–100 MB | 512 MB VRAM or CPU | Instant smoke test (`1,176 tok/s` Vulkan native `Q4_K_M`, `1,150 tok/s` CPU) | `hf download bartowski/SmolLM2-135M-Instruct-GGUF SmolLM2-135M-Instruct-Q4_K_M.gguf --local-dir ./models` |

You can also download any standard Llama-family Hugging Face `safetensors` or MLX 4-bit/8-bit model directory and pass the folder directly to `--model`:

```bash
hf download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir ./models/SmolLM2-135M-Instruct
llama-goose --model ./models/SmolLM2-135M-Instruct --prompt "Explain how gravity works in two sentences."
```

## Usage

### Run a prompt from the CLI

```bash
# Standard GGUF on Vulkan 1.4 GPU (or Apple Silicon Metal)
llama-goose --model ./models/Llama-3.2-1B-Instruct-Q4_0.gguf \
  --prompt "Explain how gravity works in two sentences." --n-gen 128

# Multi-threaded CPU inference with per-layer profiling
llama-goose --model ./models/SmolLM2-135M-Instruct-Q4_0.gguf --cpu --n-gen 128 --profile

# Qwen4 35B-A3B NVFP4 (.basalt) with built-in MTP speculative decoding
llama-goose --model ./models/Qwen4-35B-A3B-Uncensored-NVFP4.basalt \
  --mtp --route-prior 0.8 --max-seq 32768 --n-gen 256

# Qwen4 35B-A3B NVFP4 (.basalt) with built-in 5-layer DFlash-2 drafter
llama-goose --model ./models/Qwen4-35B-A3B-Uncensored-NVFP4.basalt \
  --dflash ./models/Qwen4-35B-A3B-Uncensored-NVFP4.basalt --route-prior 0.8 --max-seq 32768

# Loyal Puli 1.5 30B ternary GGUF (batched B=4 decode)
llama-goose --model ./models/Loyal-Puli-1.5-30B-TQ1_G.gguf --batch 4 --max-seq 16384 --n-gen 128
```

### Start the OpenAI-compatible HTTP/SSE server

`--serve` starts a `honk` HTTP/1.1 + SSE server exposing `GET /v1/health`, `GET /v1/models`, and `POST /v1/chat/completions`:

```bash
llama-goose --serve --port 8091 \
  --model ./models/Qwen4-35B-A3B-Uncensored-NVFP4.basalt \
  --mtp --route-prior 0.8 --max-seq 32768
```

Query it with `curl`, any OpenAI SDK (`base_url="http://127.0.0.1:8091/v1"`), or [OpenCode](https://opencode.ai/):

```bash
curl http://127.0.0.1:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "stream": true,
    "max_tokens": 512,
    "messages": [
      {"role": "user", "content": "Write a 3-line Python quicksort."}
    ]
  }'
```

### Start the bundled Web UI

All HTML, CSS, JavaScript, Geist fonts, and logo assets are embedded directly in the `llama-goose` binary:

```bash
llama-goose --ui --port 8093 --state ~/.local/share/llama-goose/state.json
```

Pass `--root ./ui` only if you want to serve assets from disk during frontend development.

### Common CLI flags

| Flag | Description |
| --- | --- |
| `--model <path>` | Path to a `.gguf` file, `.basalt` file, or Hugging Face `safetensors`/MLX directory |
| `--prompt <text>` | Input prompt for CLI generation |
| `--n-gen <N>` | Maximum tokens to generate (default `128`, up to `16384`) |
| `--max-seq <N>` | Context length (`512` to `131072`; capped at `49152` with DFlash-2 / `65536` with MTP on 16 GB `.basalt`) |
| `--cpu` | Run on multi-threaded SIMD CPU instead of GPU |
| `--mtp` / `--mtp-th <f>` | Enable `.basalt` 1-layer MTP speculative decoding and acceptance threshold (default `0.35`) |
| `--dflash <path>` | Enable 5-layer DFlash-2 speculative decoding (`.basalt` section or `.safetensors` drafter) |
| `--route-prior <f>` | VRAM-aware expert routing bias for `.basalt` MoE models (for example `0.8`) |
| `--batch <1\|4\|8>` | Parallel batch size for Loyal Puli `TQ1_G` decode |
| `--serve` / `--port <N>` | Start the OpenAI-compatible HTTP/SSE server (default port `8091`) |
| `--ui` / `--state <path>` | Start the embedded Inertia.js v3 Web UI server (default port `8093`) |
| `--profile` | Print per-phase timing breakdown |

<details>
<summary>Re-verify AnTT formal proofs and recompile Vulkan 1.4 / Apple Silicon Metal shaders</summary>

```bash
# Link shared rattle submodule and build the goose-antt verifier binary
ln -sfn ../../rattle upstream/goose-antt/upstream/rattle
(cd upstream/goose-antt && GOOSE_CC=clang goose build src/main.goose -o bin/goose-antt.bin)

# 1. Verify all 8 zero-axiom AnTT contracts with mechanical non-vacuity checks
./upstream/goose-antt/bin/goose-antt verify core --no-cache --core
./upstream/goose-antt/bin/goose-antt audit core

# 2. Compile pure-Goose Vulkan 1.4 SPIR-V shaders (pass `--target metal` on macOS for Metal MSL)
./upstream/goose-antt/bin/goose-antt compile-gpu gpu/llama_kernels.goose gpu/llama_shaders.goose core
./upstream/goose-antt/bin/goose-antt compile-gpu gpu/puli_kernels.goose gpu/puli/puli_shaders.goose core
./upstream/goose-antt/bin/goose-antt compile-gpu gpu/dflash2_kernels.goose gpu/dflash2/dflash2_shaders.goose core
./upstream/goose-antt/bin/goose-antt compile-gpu gpu/pups_kernels.goose gpu/pups/pups_shaders.goose core
./upstream/goose-antt/bin/goose-antt compile-gpu gpu/pups_b8_kernels.goose gpu/pups_b8/pups_b8_shaders.goose core
./upstream/goose-antt/bin/goose-antt compile-gpu gpu/qwen_df2_kernels.goose gpu/qwen_df2/qwen_df2_shaders.goose core
./upstream/goose-antt/bin/goose-antt compile-gpu gpu/qwen_mtp_kernels.goose gpu/qwen_mtp/qwen_mtp_shaders.goose core
./upstream/goose-antt/bin/goose-antt compile-gpu gpu/basalt_kernels.goose gpu/basalt/basalt_shaders.goose core
```

</details>

## Benchmarks

Unless noted otherwise, x86/Vulkan benchmarks were measured on an **AMD Ryzen 7 9800X3D** (8-core / 16-thread Zen 5 AVX-512, 96 MB 3D V-Cache) and an **NVIDIA GeForce RTX 5080** (16 GB Blackwell).

### 1. Native `.basalt` v2/v3 (`Qwen4-35B-A3B-Uncensored-NVFP4.basalt`, `34.4 GiB`, `40L` + DFlash-2)

Streams `dense_i8` (`1.42 GB`), `head_i8` (`509 MB`), `hc_fp8` (`354 MB`, repacked to per-row INT8 DP4A at load time), `dense` (`130 MB`), and `dflash2` (`294 MB` + 256-rank bilinear `candidate_selector` with `O(1)` BF16 LUT) alongside 6-bank tiered NVFP4 experts (`6,900` hot experts in VRAM via `--expert-profile`, `3,340` cold experts host-mapped over PCIe 5.0, a `64`-slot GDDR7 DMA staging bank, and GPU-side zero-copy adaptive VRAM swapping).

| Workload (RTX 5080 16 GB) | `llama.goose` (Vulkan 1.4 / Goose CPU) | `basalt` v0.12.0 (CUDA 13.5 + AVX-512) | Ratio and key details |
| --- | ---: | ---: | --- |
| Prefill (`497` tok, `--route-prior 0.8`) | **`6,070.0 tok/s`** (`81.88 ms` warm, `96.4–116.6 ms` cold TTFT) | `3,573.9 tok/s` (`133.5 ms` warm, `2,350.3 ms` cold TTFT, `477` tok) | **`1.70×` warm** and **`20–24×` cold TTFT**. At `1,132` tokens (`max_seq=2048`), multi-chunk prefill reaches `3,869.0 tok/s` (`292.6 ms` cold TTFT). |
| Prefill (`497` tok, exact Top-8) | **`4,745.1 tok/s`** (`104.74 ms` warm, `112.7 ms` cold TTFT, `1,523` DMA experts) | `3,573.9 tok/s` (`133.5 ms` warm, `2,350.3 ms` cold TTFT) | **`1.33×` warm** and **`20.9×` cold TTFT** with lossless `--route-prior 0` (`32/32` exact match vs `B=1` on the 73-token B-trees prompt). Multi-chunk `1,132` tokens runs at `3,810.5 tok/s` (`297.1 ms` cold). |
| Prefill (`27–29` tok, Python quicksort) | **`299.1 tok/s`** (`90.3 ms` TTFT) | `338.3 tok/s` (`76.8 ms` warm, `2,257 ms` cold TTFT) | `B=8` chunked prefill with Belady pre-warming (`3.69×` up from `81.0 tok/s`, **`25.0×` faster cold TTFT**). |
| Decode `B=8` + MTP (quicksort, `255` tok, `--route-prior 0.8`) | **`197.1 tok/s`** (`avg_accept=3.39`, `1.87 ms/round` MTP, `71.8 ms` cold TTFT) | `282.2 tok/s` (`--drafter mtp`, `avg_accept=2.52`, `2,500 ms` cold TTFT); `120.3 tok/s` (`--drafter dflash2`) | Higher acceptance rate than Basalt MTP (`3.39` vs `2.52`), **`1.18×` vs `llama.goose` DFlash-2** (`167.1 tok/s`), **`1.64×` vs Basalt DFlash-2**, and **`34.8×` faster cold TTFT** using 275 MB VRAM (`mtp/dense` `Q8_0` + `mtp/experts` `Q2_0` + 40,282-token `mtp/draft_vocab`). |
| Decode `B=8` + MTP (ocean poem, `70` tok, exact Top-8) | **`135.8 tok/s`** (`avg_accept=2.69`, `119.9 ms` cold TTFT) | `296.4 tok/s` (`--drafter mtp`, `avg_accept=2.68`, `2,429 ms` cold TTFT); `164.7 tok/s` (`--drafter dflash2`) | Matches Basalt MTP acceptance rate (`2.69` vs `2.68`), exact `70/70` lossless token parity with DFlash-2 (`129.8 tok/s`), and **`20.3×` faster cold TTFT**. |
| Decode `B=8` + DFlash-2 (quicksort, `--route-prior 0.8`) | **`295.6 tok/s`** (`297.1` GPU, `128` tok) / **`254.3 tok/s`** (`180` tok) | `146.1 tok/s` CLI (`6.84 ms/round`, `192` tok) | **`2.02×` vs Basalt CLI**. Verify takes `12.90–13.01 ms/step` at `99.9%` VRAM hit (`14.37 ms/step` with cold hits). On `basalt-bench`, Basalt CUDA + DFlash-2 reaches `513.8 tok/s` (`community-1` avg: `389` conv, `308` prose, `796` struct) and `12,362–22,098 tok/s` prefill (`16K–32K`); Basalt CUDA + MTP reaches `349` conv / `316` prose / `732` struct and `20,331 tok/s` (`32K` prefill). |
| Decode `B=8` + DFlash-2 (quicksort, exact Top-8) | **`198.1 tok/s`** (`208.5` GPU, `5.05 ms/tok`, `182` tok) | `146.1 tok/s` CLI (`6.84 ms/round`) | **`1.36×` vs Basalt CLI** with exact Top-8 (`--route-prior 0`) and `avg_accept=5.20`. |
| Decode `B=8` + DFlash-2 (DP summary, `--route-prior 0.8`) | **`196.9 tok/s`** (`199.8` GPU, `5.08 ms/tok`, `179` tok) | `134.8 tok/s` CLI (`6.36 ms/round`) | **`1.46×` vs Basalt CLI** (`avg_accept=3.73`, `99.7%` VRAM hit, `15.91 ms/round`). |
| Decode `B=1` (ocean poem, `72` tok, no drafter) | **`109.5 tok/s`** (`118.4` GPU, `9.14 ms/tok`) | `102.3 tok/s` (`0` drafts accepted) | `2.85×` up from the initial `38.4 tok/s` (`7,350` hot VRAM experts). |
| CPU NVFP4 MoE (`64` experts = `113.2 MB`, `T=1`) | **`68.63 GB/s`** (`1.650 ms`, `25.8 µs/exp`, `src/cpu_nvfp4.goose`) | `58.1 GB/s` (C++ AVX-512 intrinsics) | **`1.18×` vs Basalt C++ AVX-512** on Ryzen 7 9800X3D (`GOOSE_THREADS=8`). Multi-token throughput is `49.5 GB/s` (`T=2`), `36.8 GB/s` (`T=4`), and `26.4 GB/s` / `752 GFLOP/s` (`T=8`), verified exact across `T=1,2,3,4,5,8` with `gather+scatter`. |

**How the `.basalt` kernels hit these numbers.** For `B=512` prefill (keeping shared memory at or below `32 KB` for Metal compatibility), a dedicated hardware async DMA queue ping-pongs `2.7 GB` of cold experts over PCIe 5.0 at `48.9 GB/s` while overlapping with hot VRAM MoE compute. MoE kernels decode two NVFP4 nibbles at a time with `unpackHalf2x16` using specialized 4-bank VRAM and 1-bank DMA cooperative-matrix passes (`18.4 KB` SMEM). Attention and recurrence use 4-warp register-`O` FlashAttention-2 (`18.5 KB` SMEM, `1.35 ms`) and 4-warp `C=32` WY-transform GDN (`6.35 ms`), alongside `BK=64` cooperative-matrix dense, router, and HC-up-mix GEMMs, a 64-workgroup split planner (`0.78 ms`), single-submit `B=512` DFlash-2 KV injection (`0.81 ms`), and a `Slot 99` final-token output head (`0.63 ms`) that removes the `B=1` tail.

For `B=8` decode, packed `FP16` KV caching cuts query-attention time from `1.38 ms` to `0.71 ms`. Fusing `hc_up+mix` eliminates 81 barriers, and fusing `sh_gate_up+SwiGLU+Q8` eliminates 40 dispatches while overlapping `p8_shd` with `p8_rt_plan`. Zero-SMEM 2-row/warp `moe_gu` (`2.22 ms`, `797 GB/s`), 8-row/warp `moe_dn` (`1.46 ms`), `BK=64` cooperative-matrix `gdn_qkv` (`872 GB/s`, 91% of roofline), 4-warp Split-K `hc_dn` and router passes, fused `mred+hc_combine_norm`, and a TinyLFU swap deadband handle the remaining bottlenecks. On CPU, `src/cpu_nvfp4.goose` combines zero-gather `0xC8643210` register decode, `inline fn` zero-BCE hot loops, and `par for` parallelism.

### 2. Native Apple Silicon Metal and `goose-tensor` (`Apple M2 Max`, 64 GB)

Shared GEMM, quantization, and elementwise kernels live in [da-z/goose-tensor](https://github.com/da-z/goose-tensor) (`TensorCtx`, `Tensor`, `gemm_i8_coop`, `gemm_f16_coop`, `gemm_i8_tiled`, and dual-target `tensor_pipe_*` constructors). The exact same `.goose` kernel source compiles to Vulkan 1.4 SPIR-V (`VK_KHR_cooperative_matrix`) and to native Apple Silicon Metal MSL (`simdgroup_half8x8`, unified `MTLResourceStorageModeShared` memory).

| Workload | Hardware | Backend | Throughput | Accuracy and notes |
| --- | --- | --- | ---: | --- |
| `tensor_gemm_i8_coop` (`12288×2048`, `B=64` / `B=256`) | RTX 5080 (16 GB) | Vulkan 1.4 `VK_KHR_cooperative_matrix` | **`75.7` / `81.65 TFLOP/s`** (`0.043` / `0.158 ms/L`) | `max_abs_err = 0.00329` vs CPU FP32 |
| `tensor_gemm_i8_coop` (`12288×2048`, `B=64` / `B=256`) | Apple M2 Max (64 GB) | Native Metal `simdgroup_half8x8` | **`5.61` / `6.81 TFLOP/s`** (`0.574` / `1.892 ms/L`) | `max_abs_err = 0.00134` vs CPU FP32 (~50% M2 Max peak) |
| `SmolLM2-135M-Q4_0` (`tg128`, `B=1`) | Apple M2 Max (64 GB) | Native Metal (`llama_kernels.goose`) | **`334.5 tok/s`** (`2.99 ms/tok`) | `3.54×` faster than M2 Max CPU (`94.5 tok/s`), coherent output |
| `Llama-3.2-1B-Q4_0` (`tg128`, `B=1`) | Apple M2 Max (64 GB) | Native Metal (`llama_kernels.goose`) | **`206.0 tok/s`** (`4.85 ms/tok`) | `5.51×` faster than M2 Max CPU (`37.4 tok/s`), exact token match |
| `Qwen4-35B-A3B-NVFP4.basalt` (`B=1` / `B=8` + DFlash-2, `B=512` prefill) | Apple M2 Max (64 GB) | Native Metal (`simdgroup_half8x8`, `<= 32 KB` SMEM) | **`36.1` / `91.4 tok/s`** decode; **`421.3–463.7 tok/s`** prefill | Exact Top-8 (`--route-prior 0`, `0` swaps). Single-chunk `497` tokens runs at `421.3–435.2 tok/s` (`1,142–1,180 ms` TTFT), multi-chunk `762` tokens reaches `463.7 tok/s` (`1,643 ms` TTFT), with `32/32` exact token parity against RTX 5080 Vulkan and `B=1` on 73-token B-trees. |

### 3. `Loyal-Puli-1.5-30B-TQ1_G.gguf` (`7.1 GiB`, `muse-glimmer`, `52L`, `27.85B` total / `24.99B` ternary)

*Powered by Loyal Puli 1.5 by Loyal.*

Model dimensions: `C=6656`, `H=32/2` GQA, `d_h=128`, `H_ff=19968`, `V=202,048`.

| Engine | Backend | Hardware | Decode (`tg128`) | Notes |
| --- | --- | --- | ---: | --- |
| `llama.goose` GPU (`B=1` + DFlash-2, code) | Vulkan 1.4 DP4A + `Q4_0` DFlash-2 (`blk=4`) | RTX 5080 (16 GB) | **`148.9 tok/s`** (`6.72 ms/tok`, `256` tok) | `avg_accept=2.91 tok/step`, `~9.2 GB` VRAM, greedy-lossless vs batched verify |
| `llama.goose` GPU (`B=1` + DFlash-2, prose) | Vulkan 1.4 DP4A + `Q4_0` DFlash-2 (`blk=4`) | RTX 5080 (16 GB) | **`133.1 tok/s`** (`7.51 ms/tok`, `128` tok) | `avg_accept=2.61 tok/step` (`blk=8`: `3.22–3.62`), exact match with `B=1` on tested prompts |
| `llama.goose` GPU (`B=8`) | Vulkan 1.4 DP4A (`--batch 8` SWAR GEMM, 8 KV caches) | RTX 5080 (16 GB) | **`350.3 tok/s`** (`2.86 ms/tok`, `1,024` tok) | `8/8` slots identical on shared prompt, `~7.7 GB` weights (`6.81 GB/tok`), `3.60 s` load |
| `llama.goose` GPU (`B=4`) | Vulkan 1.4 DP4A (`--batch 4` SWAR GEMM, 4 KV caches) | RTX 5080 (16 GB) | **`241.1 tok/s`** (`4.15 ms/tok`, `512` tok) | `4/4` slots identical on shared prompt, `fgu` `5.37 ms` / 4 tok |
| `llama.goose` GPU (`B=1`) | Vulkan 1.4 DP4A (`1.60 bpw` `TQ1_G` + `FWHT_512` + `Q8_0`/`Q4_1`) | RTX 5080 (16 GB) | **`79.3 tok/s`** (`12.61 ms/tok`; `83.0` on 2-bit) | `fgu` `3.90 ms` (`821 GB/s`), `lm` `0.93 ms` (`901 GB/s`), `~7.7 GB` VRAM (fits 8 GB GPUs) |
| `dedene` Triton + DFlash-2 | CUDA/Triton 5-rows/byte + FP8 DFlash-2 (`B=4` / `B=1`) | DGX Spark GB10 (`273 GB/s`) | `105` / `34.7 tok/s` | Reference with DFlash-2 (`53.2` at `B=4` and `24.2` at `B=1` without drafter) |
| Loyal `llama.cpp` fork | Metal (published reference) | Apple M5 Max | `40.7 tok/s` | Loyal's `TQ1_G` patch ships CPU and Metal only |
| Loyal `llama.cpp` fork | AVX-512 CPU (published reference) | 32-core x86 | `~10 tok/s` | Published reference CPU figure from Loyal AI |

At load time, `llama.goose` repacks base-3 `TQ1_G` trits into a bit-exact 5-output-rows-per-byte (`1.60 bpw`) layout inspired by `dedene/Loyal-Puli-30B-DGX-Spark` (`5.00 GB` trits, `0.78 GB` packed FP16 scales and gains, `0.19 GB` `Q8_0` K/V, and `0.84 GB` `Q4_1` LM head, totaling `6.81 GB/tok` and `~7.7 GB` VRAM). Each warp unpacks 5 rows simultaneously with borrow-free 4-byte SWAR `div3` (`((v & 0x00FF00FF) * 171) >> 9 & 0x007F007F`) directly into `gpu_dp4a`, sharing every `Q8_1` activation load across 5 rows and running in-SMEM 512-point Sylvester FWHT.

With `--dflash`, `llama.goose` loads `meta-models/Muse-Glimmer-1.5-30B-assistant` (`DFlash2DraftModel`, a 5-layer block-diffusion drafter with 2-tap `GroupedDynamicCausalConv` and a 256-rank bilinear `candidate_selector`), quantizes its BF16 weights to `Q4_0` on 16 CPU threads (`~1.53 GB` VRAM in `~2.1 s`), and replays two pre-recorded Vulkan command buffer slots (draft and verify) driven by host-visible control buffers.

With `--serve --port 8091`, `llama.goose` keeps both models resident in VRAM and serves a loopback OpenAI-compatible HTTP/SSE API (`GET /v1/health`, `GET /v1/models`, and `POST /v1/chat/completions` for the latest user message within the 512-token window).

<details>
<summary>Sample greedy output (raw non-Jinja prompt)</summary>

```text
Loyal-Puli-1.5-30B-TQ1_G.gguf | Prompt: Explain how gravity works in two sentences.
Gravity is the attractive force exerted by massive objects, like the Earth and the Sun, on other
objects with mass, pulling them toward each other. It is caused by the curvature of spacetime
created by mass, which bends the paths of objects and causes them to fall toward the source of
gravity.
```

</details>

### 4. `Pack-of-Pups-35B-A3B-PTQ1_S.gguf` (`16 GiB`, `qwen4exp`, `40L`: 30 GDN + 10 QSA + 1 PLE)

Model dimensions: `256×8` MoE, `C=2048`, `V=248,320`.

| Engine | Backend | Hardware | Decode | Notes |
| --- | --- | --- | ---: | --- |
| `llama.goose` GPU (`B=1`) | Vulkan 1.4 (`UVec4` coalesced `PTQ1_S` + DP4A `Q8_0` + fused HC/GDN) | RTX 5080 (16 GB) | **`109.0 tok/s`** (`9.17 ms/tok`) | `13.3 GB` VRAM, `<350 MB` host RAM, zero hand-written GLSL |
| PrismML `llama.cpp` CUDA | `llama-completion` CUDA 13.5 (`sm_120a`) | RTX 5080 (16 GB) | `110.9 tok/s` (`9.02 ms/tok`) | End-to-end completion (`llama-bench tg128`: `131.5 tok/s`) |
| `llama.goose` GPU (`B=8` + DFlash-2) | Vulkan 1.4 + 32 KB SMEM FP32 `pups_gdn_verify_b8` + 5L `Q8_0` DFlash-2 + `candidate_selector` | RTX 5080 (16 GB) | **`70.7 tok/s`** (`94.4` GPU, `avg_accept=1.68`) | Bit-exact parity with `B=1` (1-pass exact GDN/PLE commit + `target_layers` tap) |

### 5. `Llama-3.2-1B-Instruct` and `SmolLM2-135M-Instruct` (GGUF and `safetensors` / MLX)

#### `Llama-3.2-1B-Instruct` (`16L`, `C=2048`, `H=32/8` GQA, `H_ff=8192`, `V=128,256`)

| Model file | Engine | Backend | Hardware | `B=1` decode (`tg128`) | vs `llama.cpp` |
| --- | --- | --- | --- | ---: | ---: |
| `Q4_0` (`737 MB`) | `llama.cpp` CPU | `llama-bench` AVX-512 (`-ngl 0 -t 16`) | Ryzen 7 9800X3D | `65.4 tok/s` (`15.29 ms/tok`) | `1.00×` (CPU ref) |
| `Q4_0` (`737 MB`) | `llama.goose` CPU | 16T AVX-512 AnTT-verified `Q4_0` | Ryzen 7 9800X3D | **`73.2 tok/s`** (`13.66 ms/tok`) | **`1.12×` vs CPU** |
| `Q4_0` (`737 MB`) | `llama.goose` GPU | Vulkan 1.4 DP4A + packed FP16 scales (`Q4_0 × Q8_1`) | RTX 5080 | **`711.3 tok/s`** (`1.406 ms/tok`) | `0.91×` vs CUDA |
| `Q4_0` (`737 MB`) | `llama.cpp` CUDA | `llama-bench` CUDA 13.5 DP4A (`-ngl 99`) | RTX 5080 | `783.2 tok/s` (`1.277 ms/tok`) | `1.00×` (CUDA ref) |
| `Q4_K_M` (`771 MB`) | `llama.cpp` CPU | `llama-bench` AVX-512 (`-ngl 0 -t 16`) | Ryzen 7 9800X3D | `68.8 tok/s` (`14.53 ms/tok`) | `1.00×` (CPU ref) |
| `Q4_K_M` (`771 MB`) | `llama.goose` CPU | 16T AVX-512 (lossy `Q4_K/Q6_K -> Q4_0` repack) | Ryzen 7 9800X3D | **`76.2 tok/s`** (`13.12 ms/tok`) | **`1.11×` vs CPU** |
| `Q4_K_M` (`771 MB`) | `llama.goose` GPU | Vulkan 1.4 `UVec4` DP4A native `Q4_K`/`Q6_K` (zero repack, 195 ms load, FP16 KV) | RTX 5080 | **`589.9 tok/s`** (`5,265 tok/s` 2.3K prefill, `395.2 tok/s` 2.3K decode) | `0.85×` vs CUDA |
| `Q4_0` (`737 MB`, 2.3K ctx) | `llama.goose` GPU | Vulkan 1.4 Split-K (`S=16`) + CoopMat prefill (`B<=64`) + FP16 KV | RTX 5080 | **`582.1 tok/s`** (`4,678 tok/s` prefill) | `3.17×` vs unsplit |
| `Q4_K_M` (`771 MB`) | `llama.cpp` CUDA | `llama-bench` CUDA 13.5 native `Q4_K_M` (`-ngl 99 -r 5`) | RTX 5080 | `693.6 tok/s` (`1.442 ms/tok`) | `1.00×` (CUDA ref) |

*On GPU, `llama.goose` evaluates native `Q4_K` and `Q6_K` super-blocks directly on device without repacking to `Q4_0`, cutting `Llama-3.2-1B-Q4_K_M` load time from `2,588 ms` to `95 ms` (`27×` faster) while preserving full 4.5-bit and 6.56-bit accuracy. Via the native `safetensors` loader, `mlx-community/Llama-3.2-1B-Instruct-4bit` runs at **`758.8 tok/s`** on RTX 5080 GPU and **`77.2 tok/s`** on 16T AVX-512 CPU.*

#### `SmolLM2-135M-Instruct-Q4_0.gguf` (`87 MB`, `30L`, `C=576`, `H=9/3` GQA, `H_ff=1536`, `V=49,152`)

| Engine | Backend | Hardware | `B=1` decode (`tg128`) | vs PyTorch eager | vs PyTorch CUDA Graphs | vs `llama.cpp` |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| PyTorch 2.11 | CUDA Eager BF16 (`enable_gqa`) | RTX 5080 | `231.2 tok/s` (`4.325 ms/tok`) | `1.00×` | `0.66×` | `0.17×` |
| PyTorch 2.11 | CUDA Graphs BF16 (`enable_gqa`) | RTX 5080 | `350.0 tok/s` (`2.857 ms/tok`) | `1.51×` | `1.00×` | `0.25×` |
| `llama.goose` GPU | Vulkan 1.4 DP4A + packed FP16 scales (`Q4_0 × Q8_1`) | RTX 5080 | **`937.0 tok/s`** (peak `1,006.6`, `1.067 ms/tok`) | **`4.05×`** | **`2.68×`** | `0.68×` vs CUDA |
| `llama.goose` GPU (`Q4_K_M`) | Vulkan 1.4 DP4A native `Q4_K`/`Q6_K` + FP16 KV (zero repack) | RTX 5080 | **`1,176.5 tok/s`** (`0.850 ms/tok`, `5,799 tok/s` prefill) | **`5.09×`** | **`3.36×`** | — |
| `llama.cpp` CPU | `llama-bench` AVX-512 (`-ngl 0 -t 16`) | Ryzen 7 9800X3D | `1,083.3 tok/s` (`0.923 ms/tok`) | `4.69×` | `3.10×` | `1.00×` (CPU ref) |
| `llama.goose` CPU | 16T AVX-512 AnTT-verified `Q4_0` (32-row dual-FMA + SIMD GQA) | Ryzen 7 9800X3D | **`1,196.3 tok/s`** (`0.836 ms/tok`, peak `1,206.7`) | **`5.17×`** | **`3.42×`** | **`1.10×` vs CPU** |
| `llama.cpp` CUDA | `llama-bench` CUDA 13.5 DP4A (`-ngl 99`) | RTX 5080 | `1,375.4 tok/s` (`0.727 ms/tok`) | `5.95×` | `3.93×` | `1.00×` (CUDA ref) |

*PyTorch 2.11 runs BF16 weights, whereas `llama.goose` and `llama.cpp` run the identical `Q4_0` GGUF files. Via the native `safetensors` loader, `HuggingFaceTB/SmolLM2-135M-Instruct` BF16 runs at **`1,096 tok/s`** on RTX 5080 GPU and **`1,270 tok/s`** on 16T AVX-512 CPU.*

<details>
<summary>Sample greedy output (Llama-3.2-1B-Instruct-Q4_0.gguf, identical on CPU and GPU)</summary>

```text
Llama-3.2-1B-Instruct-Q4_0.gguf | Prompt: Explain how gravity works in two sentences.
Gravity is a fundamental force of nature that attracts two objects with mass towards each other,
with the strength of the force decreasing with distance. According to Newton's law of universal
gravitation, every point mass attracts every other point mass with a force proportional to their
masses and inversely proportional to the square of the distance between them.
```

</details>

## Formal verification

[`core/`](core/) proves **8 zero-axiom AnTT contracts** in `antt-core --kernel proved` with zero externs, zero spec warnings, and 8 mechanical non-vacuity witnesses. `goose-antt compile-gpu` inlines these proved functions directly into GPU shaders and checks every shader for barrier uniformity, shared-memory bounds, and RAW/WAR race freedom (`gpu-check: ok`).

| Contract | Proved property |
| --- | --- |
| `gguf_q4_0_dequant`, `gguf_q4_0_dequant16` | Symmetric Group-32 `Q4_0` scalar and 16-lane dequantization bounds |
| `gguf_q8_0_dequant` | Group-32 `Q8_0` dequantization bounds |
| `llama_rmsnorm_denom` | Strictly positive RMSNorm denominator (covers real `rms_norm_eps` down to `1/1048576 ≈ 9.54e-7`) |
| `llama_softmax_shift` | Non-positive overflow-free softmax shift |
| `llama_rope_x0`, `llama_rope_x1` | NeoX and interleaved RoPE rotation bounds |
| `llama_kv_slot_ok` | KV-cache slot bounds guard |

## Next optimizations

- **GPU:** On-device `mmproj` ViT vision encoder for `.basalt` (`vision/mmproj`) and GGUF vision checkpoints, Inkling 2 Mini MXFP8 layer support, and `Gemma 4` `.basalt` execution backend.
- **CPU:** Multi-token batched CPU prefill (`B=8` / `B=16`) with AVX-512 VNNI `Q4_0 × Q8_0` GEMM.
- **Community & tooling:** Community benchmark leaderboard PR workflow consuming `llama-goose bench --community` JSON rows.

## Ecosystem

- **[da-z/goose-gpu](https://github.com/da-z/goose-gpu):** Headless Vulkan 1.4 and Apple Silicon Metal GPU compute runtime (`vk_compute`).
- **[da-z/goose-tensor](https://github.com/da-z/goose-tensor):** Dual-target Vulkan 1.4 and Apple Silicon Metal tensor and cooperative-matrix GEMM library (`tensor`).
- **[da-z/goose-antt](https://github.com/da-z/goose-antt):** Formal verification bridge and pure-Goose GPU shader compiler (`compile-gpu [--target metal]`).
- **[da-z/honk](https://github.com/da-z/honk):** AnTT-verified pure-Goose HTTP/1.1, Radix Trie, and TLS 1.3 web framework.
- **[da-z/goose-antt-examples](https://github.com/da-z/goose-antt-examples):** 51 verified scientific and ML examples and CPU/GPU benchmarks.

## License

Apache-2.0. See [LICENSE](LICENSE).
