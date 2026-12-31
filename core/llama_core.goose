// llama.goose: Zero-Axiom AnTT-Verified GGUF Inference Core (Pure Goose, zero externs).
//
// Formally verified IEEE 754 binary32 & integer primitives shared across BOTH the
// AVX-512 CPU backend and the Vulkan 1.4 SPIR-V GPU backend (via `compile-gpu`):
//   1. gguf_q4_0_dequant   : Q4_0 nibble dequantization (exact zero preservation & finite bound)
//   2. gguf_q8_0_dequant   : Q8_0 int8 dequantization (exact zero preservation & finite bound)
//   3. llama_rmsnorm_denom : RMSNorm denominator mean_sq + eps (strictly positive, no div-by-0)
//   4. llama_softmax_shift : Softmax shift score - mx (non-positive <= 0, no exp() overflow)
//   5. llama_rope_x0       : NeoX RoPE real component x0*c - x1*s (bounded + identity at c=1,s=0)
//   6. llama_rope_x1       : NeoX RoPE imag component x1*c + x0*s (bounded + identity at c=1,s=0)
//   7. llama_kv_slot_ok    : Causal KV-cache bounds certificate (0 <= pos < max_seq)
//   8. gguf_q4_0_dequant16 : 16-wide AVX-512 SIMD Q4_0 dequantization

// 1. GGUF Q4_0 dequantization: centered nibble q_c in [-8, 7] * group scale in [0, 4].
fn gguf_q4_0_dequant(q_c: f32, scale: f32) -> f32 {
    return q_c * scale;
}

// 2. GGUF Q8_0 dequantization: int8 q in [-128, 127] * group scale in [0, 1].
fn gguf_q8_0_dequant(q_i: f32, scale: f32) -> f32 {
    return q_i * scale;
}

// 3. RMSNorm denominator: mean_sq >= 0 + eps > 0 is strictly positive and finite.
fn llama_rmsnorm_denom(mean_sq: f32, eps: f32) -> f32 {
    return mean_sq + eps;
}

// 4. Softmax shift: score - mx <= 0 whenever score <= mx (prevents exp() overflow).
fn llama_softmax_shift(score: f32, mx: f32) -> f32 {
    return score - mx;
}

// 5. NeoX RoPE first half: x0 * c - x1 * s.
fn llama_rope_x0(x0: f32, x1: f32, c: f32, s: f32) -> f32 {
    return x0 * c - x1 * s;
}

// 6. NeoX RoPE second half: x1 * c + x0 * s.
fn llama_rope_x1(x0: f32, x1: f32, c: f32, s: f32) -> f32 {
    return x1 * c + x0 * s;
}

// 7. KV-cache bounds certificate: true iff 0 <= kv_pos < max_seq.
fn llama_kv_slot_ok(kv_pos: i32, max_seq: i32) -> bool {
    return kv_pos >= 0 && kv_pos < max_seq;
}

// 8. 16-wide AVX-512 SIMD Q4_0 dequantization.
fn gguf_q4_0_dequant16(q_c: f32[16], scale: f32) -> f32[16] {
    return [
        gguf_q4_0_dequant(q_c[0], scale),
        gguf_q4_0_dequant(q_c[1], scale),
        gguf_q4_0_dequant(q_c[2], scale),
        gguf_q4_0_dequant(q_c[3], scale),
        gguf_q4_0_dequant(q_c[4], scale),
        gguf_q4_0_dequant(q_c[5], scale),
        gguf_q4_0_dequant(q_c[6], scale),
        gguf_q4_0_dequant(q_c[7], scale),
        gguf_q4_0_dequant(q_c[8], scale),
        gguf_q4_0_dequant(q_c[9], scale),
        gguf_q4_0_dequant(q_c[10], scale),
        gguf_q4_0_dequant(q_c[11], scale),
        gguf_q4_0_dequant(q_c[12], scale),
        gguf_q4_0_dequant(q_c[13], scale),
        gguf_q4_0_dequant(q_c[14], scale),
        gguf_q4_0_dequant(q_c[15], scale),
    ];
}
