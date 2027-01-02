// Stops the program once the GPU has failed. A kernel that could not load or start is simply missing from the work,
// so carrying on would produce wrong text rather than an error.
import std;
import file_io;
import vk_compute from "da-z/goose-gpu@v0.3.0";

fn gpu_stop_if_failed(loading: bool) {
    if vk_failed() == 0 { return; }
    if loading {
        print("llama.goose: GPU setup failed, most likely for lack of GPU memory. Close other GPU programs or lower --max-seq.");
    } else {
        print("llama.goose: a GPU step failed; stopping");
    }
    vk_shutdown();
    goose_exit_failure();
}
