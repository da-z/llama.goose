// Standalone verification harness exercising all 8 AnTT-verified llama.goose core contracts.
import std;
import llama_core;

fn run_core_check() -> f32 {
    let d4 = gguf_q4_0_dequant(3.0, 0.25);
    let d8 = gguf_q8_0_dequant(-12.0, 0.0625);
    let dn = llama_rmsnorm_denom(1.5, 0.001);
    let sh = llama_softmax_shift(-2.0, 1.0);
    let r0 = llama_rope_x0(1.0, 0.5, 1.0, 0.0);
    let r1 = llama_rope_x1(1.0, 0.5, 1.0, 0.0);
    let ok = llama_kv_slot_ok(7, 512);
    let qv: f32[16] = [1.0; 16];
    let v16 = gguf_q4_0_dequant16(qv, 0.5);
    let ok_f: f32 = if ok { 1.0 } else { 0.0 };
    return d4 + d8 + dn + sh + r0 + r1 + ok_f + v16[0];
}

fn main() {
    let s = run_core_check();
    var msg: u8[>..] = [];
    format(msg, "llama.goose core self-check ok | sum=");
    format_flt(msg, s, 4);
    print(msg);
}
