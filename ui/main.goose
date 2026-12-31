// Standalone entry point for llama.goose Web UI (shares embedded assets via src/ui.goose).
// Note: The main `llama-goose` binary already bundles this UI natively via `llama-goose --ui`.

import std;
import ui from "../src";

fn main() {
    var port: i64 = 8093;
    var state_path: u8[>..] = [];
    format(state_path, "state.json");
    var ui_root: u8[>..] = [];

    let argc = arg_count();
    var abuf: u8[>..] = [];
    var ai: i64 = 1;
    while ai < argc {
        abuf.resize(0, 0);
        arg(ai, abuf);
        if ui_str_eq(abuf, "--port") && ai + 1 < argc {
            ai = ai + 1;
            abuf.resize(0, 0);
            arg(ai, abuf);
            var v: i64 = 0;
            var ok = false;
            for i in 0..abuf.len {
                if abuf[i] >= 48 && abuf[i] <= 57 { v = v * 10 + (abuf[i] - 48); ok = true; }
            }
            if ok && v > 0 && v < 65536 { port = v; }
        } else if ui_str_eq(abuf, "--state") && ai + 1 < argc {
            ai = ai + 1;
            state_path.resize(0, 0);
            arg(ai, state_path);
        } else if ui_str_eq(abuf, "--root") && ai + 1 < argc {
            ai = ai + 1;
            ui_root.resize(0, 0);
            arg(ai, ui_root);
        }
        ai = ai + 1;
    }

    run_ui_server(port, state_path, ui_root);
}
