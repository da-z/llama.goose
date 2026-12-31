#!/usr/bin/env bash
set -euo pipefail

MODEL="${1:-/tmp/llama-goose/models/smollm2-135m-q4_0.gguf}"
LLAMA_BENCH="${2:-/tmp/llama-goose/llama.cpp/build/bin/llama-bench}"

mkdir -p /tmp/llama-goose
GOOSE_CC=clang ./upstream/goose-antt/bin/goose build --simd native src/main.goose -o /tmp/llama-goose/llama-goose

echo "=== llama.goose GPU (Vulkan 1.4, AnTT-verified Q4_0) ==="
/tmp/llama-goose/llama-goose --model "$MODEL" | grep -E "loaded GGUF|GPU Decode"

echo "=== llama.goose CPU (16T AVX-512, AnTT-verified Q4_0) ==="
/tmp/llama-goose/llama-goose --model "$MODEL" --cpu | grep -E "loaded GGUF|CPU Decode"

if [ -x "$LLAMA_BENCH" ]; then
    echo "=== llama.cpp CUDA (llama-bench -ngl 99) ==="
    "$LLAMA_BENCH" -m "$MODEL" -p 0 -n 128 -ngl 99 -r 3
    echo "=== llama.cpp CPU (llama-bench -ngl 0 -t 16) ==="
    "$LLAMA_BENCH" -m "$MODEL" -p 0 -n 128 -ngl 0 -t 16 -r 3
fi
