(() => {
  "use strict";

  const SUN = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>';
  const MOON = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';

  const themeBtn = document.getElementById("site-theme-btn");
  function syncThemeIcon() {
    const t = document.documentElement.dataset.theme === "light" ? "light" : "dark";
    if (themeBtn) themeBtn.innerHTML = t === "dark" ? SUN : MOON;
  }
  syncThemeIcon();
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "light" ? "dark" : "light";
      document.documentElement.dataset.theme = next;
      try { localStorage.setItem("lg-site-theme", next); } catch {}
      syncThemeIcon();
    });
  }

  // 1. Quickstart Command Tabs
  const CMDS = {
    install: [
      "curl -fsSLO https://github.com/da-z/llama.goose/releases/latest/download/llama-goose-v0.1.0-linux-x86_64.tar.gz",
      "tar -xzf llama-goose-v0.1.0-linux-x86_64.tar.gz",
      "install -Dm755 llama-goose ~/.local/bin/llama-goose",
    ].join("\n"),
    models: [
      "# Install Hugging Face CLI (hf)",
      "curl -LsSf https://hf.co/cli/install.sh | bash -s",
      "",
      "# Lightweight GGUF (works on any GPU or CPU)",
      "hf download bartowski/Llama-3.2-1B-Instruct-GGUF Llama-3.2-1B-Instruct-Q4_K_M.gguf --local-dir ./models",
      "",
      "# Official NVFP4 .basalt checkpoint (jesdga/Qwen4-35B-A3B-Basalt)",
      "hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir ./models",
      "",
      "# Uncensored NVFP4 .basalt checkpoints",
      "hf download da-z/Qwen4-35B-A3B-Uncensored-NVFP4-Basalt Qwen4-35B-A3B-Uncensored-NVFP4.basalt --local-dir ./models",
      "hf download da-z/Inkling-2-Mini-Uncensored-NVFP4-Basalt --local-dir ./models/inkling-2-mini",
    ].join("\n"),
    run: "llama-goose --model ./models/Llama-3.2-1B-Instruct-Q4_K_M.gguf --gpu --prompt \"Explain how gravity works in two sentences.\"",
    serve: "llama-goose --serve --port 8091 --model ./models/Qwen4-35B-A3B-Uncensored-NVFP4.basalt --mtp --route-prior 0.8 --max-seq 32768",
    ui: "llama-goose --ui --port 8093 --state ~/.local/share/llama-goose/state.json",
  };

  let curCmdTab = "install";
  const cmdCodeEl = document.getElementById("cmd-code");
  const cmdCopyBtn = document.getElementById("cmd-copy-btn");

  function renderCmd() {
    if (cmdCodeEl) cmdCodeEl.textContent = CMDS[curCmdTab] || "";
    document.querySelectorAll("[data-cmd-tab]").forEach((b) => {
      const on = b.getAttribute("data-cmd-tab") === curCmdTab;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
  }
  document.querySelectorAll("[data-cmd-tab]").forEach((b) => {
    b.addEventListener("click", () => {
      curCmdTab = b.getAttribute("data-cmd-tab");
      renderCmd();
    });
  });
  if (cmdCopyBtn) {
    cmdCopyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(CMDS[curCmdTab] || "");
        cmdCopyBtn.textContent = "Copied";
        setTimeout(() => { cmdCopyBtn.textContent = "Copy"; }, 1200);
      } catch {}
    });
  }
  renderCmd();

  // 2. Interactive Window Preview
  const showcaseEl = document.getElementById("showcase-body");
  let curWinTab = "chat";
  function renderShowcase() {
    if (!showcaseEl) return;
    document.querySelectorAll("[data-win-tab]").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-win-tab") === curWinTab);
    });
    const rail = `
      <aside class="mock-rail">
        <div class="mock-nav">
          <div class="${curWinTab === "chat" ? "on" : ""}">Chat</div>
          <div class="${curWinTab === "console" ? "on" : ""}">Console</div>
          <div class="${curWinTab === "context" ? "on" : ""}">Context</div>
        </div>
        <div class="mock-hw">
          <div style="display:flex;justify-content:space-between;color:var(--fg)"><span>RTX 5080</span><span style="color:var(--fg-faint)">Gen 5 x16</span></div>
          <div>VRAM 13.8 / 15.9 GB</div>
          <div class="mock-bar"><i style="width:86%"></i></div>
          <div style="display:flex;justify-content:space-between;color:var(--fg-faint)"><span>242/360W</span><span>2940 MHz</span><span>58°C</span></div>
        </div>
      </aside>`;

    if (curWinTab === "chat") {
      showcaseEl.innerHTML = rail + `
        <div class="mock-main">
          <div class="mock-user">Compare Goose and Blood programming languages (use browse tool)</div>
          <div class="mock-act">Searched <strong>2 queries</strong> · Fetched <strong>2 pages</strong> ▾</div>
          <div class="mock-reply">
            <strong>Goose</strong> focuses on zero-overhead systems, SIMD, parallel loops, and clean compilation to native code &amp; Vulkan/Metal compute kernels. <strong>Blood</strong> centers on algebraic effects, generational memory safety, and content-addressed compilation.
          </div>
          <div class="mock-foot">
            <span>qwen4-35b-a3b</span><span>·</span><span>1.4s</span><span>·</span><span class="hi">204.2 tok/s</span><span>·</span><span>TTFT 78 ms</span><span>·</span><span>642 in, 118 out</span>
          </div>
        </div>`;
    } else if (curWinTab === "console") {
      showcaseEl.innerHTML = rail + `
        <div class="mock-main">
          <div class="mock-kpis">
            <div class="mock-kpi">
              <div class="mock-kpi-k">DECODE</div>
              <div class="mock-kpi-v">295.6</div>
              <div class="mock-kpi-s">tok/s · DFlash-2</div>
            </div>
            <div class="mock-kpi">
              <div class="mock-kpi-k">PREFILL</div>
              <div class="mock-kpi-v">6,070</div>
              <div class="mock-kpi-s">tok/s · TTFT 71.8 ms</div>
            </div>
            <div class="mock-kpi">
              <div class="mock-kpi-k">MEMORY</div>
              <div class="mock-kpi-v">13.8 GB</div>
              <div class="mock-kpi-s">PCIe Gen 5 x16 · 360W cap</div>
            </div>
          </div>
          <div style="font-family:var(--mono);font-size:11.5px;color:var(--fg-muted);display:flex;flex-direction:column;gap:6px;padding-top:4px">
            <div style="display:flex;justify-content:space-between"><span>qwen4-35b-a3b</span><span>NVFP4 .basalt · DFlash-2 · 32K ctx · Loaded</span></div>
            <div style="display:flex;justify-content:space-between"><span>loyal-puli-30b</span><span>TQ1_G 1.60 bpw · DFlash-2 · 16K ctx · Idle</span></div>
            <div style="display:flex;justify-content:space-between"><span>pack-of-pups-30b</span><span>PTQ1_S 1-bit · Direct · 16K ctx · Idle</span></div>
          </div>
        </div>`;
    } else {
      showcaseEl.innerHTML = rail + `
        <div class="mock-main">
          <div style="display:flex;justify-content:space-between;align-items:center">
            <span class="mono" style="font-size:12.5px;font-weight:600">Context Inspector · 2.9% · 970 / 32.8k</span>
            <span class="mono" style="font-size:11px;color:var(--fg-faint)">Online FlashAttention</span>
          </div>
          <div style="display:flex;align-items:flex-end;gap:6px;height:68px;border-bottom:1px solid var(--border);padding-bottom:6px">
            ${[14, 22, 31, 44, 58, 62, 74, 86].map((h) => `<div style="flex:1;height:${h}%;background:var(--blue);border-radius:3px 3px 0 0;opacity:0.85"></div>`).join("")}
          </div>
          <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;font-family:var(--mono);font-size:12px;color:var(--fg-muted)">
            <div style="display:flex;justify-content:space-between"><span>System prompt</span><span style="color:var(--fg)">14</span></div>
            <div style="display:flex;justify-content:space-between"><span>Browse schema</span><span style="color:var(--fg)">248</span></div>
            <div style="display:flex;justify-content:space-between"><span>User messages</span><span style="color:var(--fg)">46</span></div>
            <div style="display:flex;justify-content:space-between"><span>Tool results</span><span style="color:var(--fg)">662</span></div>
          </div>
        </div>`;
    }
  }
  document.querySelectorAll("[data-win-tab]").forEach((b) => {
    b.addEventListener("click", () => {
      curWinTab = b.getAttribute("data-win-tab");
      renderShowcase();
    });
  });
  renderShowcase();

  // 3. Clean Numeric Benchmark Tables (Basalt-style, higher is better)
  const BENCHMARKS = [
    {
      id: "qwen4",
      label: "Qwen4 35B-A3B",
      title: "Qwen4 35B-A3B (.basalt NVFP4) on RTX 5080 (16 GB) + Ryzen 7 9800X3D",
      subtitle: "Tokens per second (higher is better). Highlighted values mark the fastest result in each column.",
      cols: ["Engine", "Backend / Mode", "Prefill (tok/s)", "Decode (tok/s)"],
      rows: [
        { ours: false, cells: ["basalt", "CUDA + DFlash-2 (basalt-bench, 32K pp / community-1 avg)", 22098, 513.8] },
        { ours: false, cells: ["basalt", "CUDA + MTP (basalt-bench, 32K pp / conv)", 20331, 349.0] },
        { ours: true,  cells: ["llama.goose", "Vulkan + DFlash-2 (497-tok pp / quicksort, route-prior 0.8)", 6070, 295.6] },
        { ours: true,  cells: ["llama.goose", "Vulkan + MTP (32K ctx, FP16 KV)", 229, 273.7] },
        { ours: true,  cells: ["llama.goose", "Vulkan + DFlash-2 (497-tok pp / quicksort, exact Top-8)", 4745, 198.1] },
      ],
      foot: "Measured on one RTX 5080 (16 GB) + Ryzen 7 9800X3D with PCIe 5.0 expert streaming. Basalt CUDA DFlash-2 basalt-bench: 12,362 (16K) / 22,098 (32K) prefill; 389 conv, 308 prose, 796 struct (513.8 community-1 avg). Basalt CUDA MTP: 349 conv, 316 prose, 732 struct. llama.goose runs portable Vulkan 1.4 without CUDA.",
    },
    {
      id: "llama1b",
      label: "Llama 3.2 1B",
      title: "Llama 3.2 1B Instruct (GGUF) on RTX 5080 and Ryzen 7 9800X3D",
      subtitle: "Tokens per second (higher is better). Includes short-context and 2.3K long-context runs.",
      cols: ["Engine", "Quant / Backend", "Prefill 2.3K (tok/s)", "Decode short (tok/s)", "Decode 2.3K (tok/s)"],
      rows: [
        { ours: true,  cells: ["llama.goose", "Q4_0 · Vulkan (FP16 KV + Split-K)", 4678, 726.8, 582.1] },
        { ours: true,  cells: ["llama.goose", "Q4_K_M · Native Vulkan (no repack)", 5265, 589.9, 395.2] },
        { ours: false, cells: ["llama.cpp", "Q4_0 · CUDA", "—", 783.2, "—"] },
        { ours: false, cells: ["llama.cpp", "Q4_K_M · CUDA", "—", 693.6, "—"] },
        { ours: true,  cells: ["llama.goose", "Q4_0 · 16T CPU", "—", 72.5, "—"] },
        { ours: false, cells: ["llama.cpp", "Q4_0 · 16T CPU", "—", 65.4, "—"] },
      ],
      foot: "Native Q4_K_M on llama.goose loads in 95 ms (27× faster than repacking) with zero lossy conversion.",
    },
    {
      id: "smol",
      label: "SmolLM2 135M",
      title: "SmolLM2 135M Instruct (GGUF) on Ryzen 7 9800X3D and RTX 5080",
      subtitle: "Tokens per second (higher is better).",
      cols: ["Engine", "Quant / Backend", "Prefill (tok/s)", "Decode (tok/s)"],
      rows: [
        { ours: true,  cells: ["llama.goose", "Q4_K_M · Native Vulkan", 5799, 1176.5] },
        { ours: true,  cells: ["llama.goose", "Q4_0 · Vulkan (FP16 KV)", 4828, 1111.0] },
        { ours: true,  cells: ["llama.goose", "Q4_0 · 16T CPU", "—", 1150.3] },
        { ours: false, cells: ["llama.cpp", "Q4_0 · 16T CPU", "—", 1083.3] },
        { ours: false, cells: ["PyTorch 2.11", "BF16 · CUDA Graphs", "—", 350.0] },
      ],
      foot: "Greedy decoding on identical GGUF files (PyTorch ran BF16).",
    },
    {
      id: "puli",
      label: "Loyal Puli 30B",
      title: "Loyal Puli 1.5 30B (TQ1_G, 1.60 bpw) on RTX 5080 (16 GB)",
      subtitle: "Tokens per second (higher is better).",
      cols: ["Engine", "Mode", "Decode (tok/s)"],
      rows: [
        { ours: true,  cells: ["llama.goose", "Vulkan · B=8 batched", 350.3] },
        { ours: true,  cells: ["llama.goose", "Vulkan · B=4 batched", 241.1] },
        { ours: true,  cells: ["llama.goose", "Vulkan · B=1 + DFlash-2", 148.9] },
        { ours: true,  cells: ["llama.goose", "Vulkan · B=1 direct", 79.3] },
        { ours: false, cells: ["Loyal llama.cpp", "Metal · M5 Max (published ref)", 40.7] },
      ],
      foot: "7.1 GB model with packed FP16 KV cache.",
    },
    {
      id: "pups",
      label: "Pack of Pups 35B",
      title: "Pack of Pups 35B-A3B (PTQ1_S, 1.58-bit) on RTX 5080 (16 GB)",
      subtitle: "Tokens per second (higher is better).",
      cols: ["Engine", "Backend", "Decode (tok/s)"],
      rows: [
        { ours: true,  cells: ["llama.goose", "Vulkan · B=1 (FP16 KV)", 109.0] },
        { ours: false, cells: ["PrismML llama.cpp", "CUDA · B=1", 110.9] },
      ],
      foot: "13.3 GB VRAM with packed FP16 KV cache.",
    },
    {
      id: "metal",
      label: "Apple M2 Max",
      title: "Apple Silicon Metal on M2 Max (64 GB unified memory)",
      subtitle: "Tokens per second (higher is better).",
      cols: ["Model", "Backend", "Decode (tok/s)"],
      rows: [
        { ours: true, cells: ["SmolLM2 135M (Q4_0)", "Native Metal GPU", 334.5] },
        { ours: true, cells: ["Llama 3.2 1B (Q4_0)", "Native Metal GPU", 206.0] },
      ],
      foot: "Runs natively on Apple Silicon Metal without translation layers.",
    },
  ];

  let curBench = "qwen4";
  const benchTabsEl = document.getElementById("bench-tabs");
  const benchPanelEl = document.getElementById("bench-panel");

  function fmtCell(v) {
    if (typeof v !== "number") return String(v);
    return Number.isInteger(v) ? v.toLocaleString("en-US") : v.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  }

  function renderBenchmarks() {
    if (benchTabsEl) {
      benchTabsEl.innerHTML = BENCHMARKS.map((b) =>
        `<button type="button" class="cmd-tab ${b.id === curBench ? "active" : ""}" data-bench="${b.id}">${b.label}</button>`
      ).join("");
      benchTabsEl.querySelectorAll("[data-bench]").forEach((btn) => {
        btn.addEventListener("click", () => {
          curBench = btn.getAttribute("data-bench");
          renderBenchmarks();
        });
      });
    }
    const b = BENCHMARKS.find((x) => x.id === curBench) || BENCHMARKS[0];
    // Find max numeric value per column for single-accent highlight (like basaltllm.com)
    const colMax = b.cols.map((_, ci) => {
      let mx = -1;
      for (const r of b.rows) {
        if (typeof r.cells[ci] === "number" && r.cells[ci] > mx) mx = r.cells[ci];
      }
      return mx;
    });
    if (benchPanelEl) {
      benchPanelEl.innerHTML = `
        <div class="bench-meta">
          <strong>${b.title}</strong>
          <span>${b.subtitle}</span>
        </div>
        <div class="table-wrap">
          <table class="bench-table">
            <thead>
              <tr>
                ${b.cols.map((c, ci) => `<th class="${ci >= 2 ? "num" : ""}">${c}</th>`).join("")}
              </tr>
            </thead>
            <tbody>
              ${b.rows.map((r) => `
                <tr>
                  ${r.cells.map((val, ci) => {
                    if (ci === 0) return `<td class="tb-name ${r.ours ? "ours" : ""}">${val}</td>`;
                    if (ci === 1) return `<td>${val}</td>`;
                    const isBest = typeof val === "number" && val === colMax[ci] && colMax[ci] > 0;
                    return `<td class="num ${isBest ? "best" : ""}">${fmtCell(val)}</td>`;
                  }).join("")}
                </tr>`).join("")}
            </tbody>
          </table>
        </div>
        ${b.foot ? `<div class="bench-foot">${b.foot}</div>` : ""}`;
    }
  }
  renderBenchmarks();

  // 4. API Code Snippets
  const API_SNIPPETS = {
    curl: {
      file: "request.sh",
      code: `curl http://127.0.0.1:8091/v1/chat/completions \\
  -H "Content-Type: application/json" \\
  -d '{
    "model": "qwen4-35b-a3b",
    "stream": true,
    "messages": [
      {"role": "user", "content": "Explain Vulkan subgroup reductions in two sentences."}
    ]
  }'`,
    },
    python: {
      file: "chat.py",
      code: `from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8091/v1", api_key="local")
stream = client.chat.completions.create(
    model="qwen4-35b-a3b",
    stream=True,
    messages=[{"role": "user", "content": "Write a 3-line Python quicksort."}],
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)`,
    },
    ts: {
      file: "chat.ts",
      code: `import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://127.0.0.1:8091/v1",
  apiKey: "local",
});

const res = await client.chat.completions.create({
  model: "qwen4-35b-a3b",
  messages: [{ role: "user", content: "Summarize online FlashAttention." }],
});
console.log(res.choices[0].message.content);`,
    },
    opencode: {
      file: "~/.config/opencode/opencode.json",
      code: `{
  "provider": {
    "llama-goose": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "llama.goose (local)",
      "options": { "baseURL": "http://127.0.0.1:8091/v1" },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4 35B-A3B (DFlash-2)",
          "capabilities": { "tools": true, "input": ["text"], "output": ["text"] },
          "limit": { "context": 32768, "output": 8192 }
        }
      }
    }
  }
}`,
    },
  };

  let curApi = "curl";
  const apiCodeEl = document.getElementById("api-code");
  const apiFileEl = document.getElementById("api-filename");
  const apiCopyBtn = document.getElementById("api-copy-btn");

  function renderApi() {
    const s = API_SNIPPETS[curApi] || API_SNIPPETS.curl;
    if (apiCodeEl) apiCodeEl.textContent = s.code;
    if (apiFileEl) apiFileEl.textContent = s.file;
    document.querySelectorAll("[data-api-tab]").forEach((b) => {
      b.classList.toggle("active", b.getAttribute("data-api-tab") === curApi);
    });
  }
  document.querySelectorAll("[data-api-tab]").forEach((b) => {
    b.addEventListener("click", () => {
      curApi = b.getAttribute("data-api-tab");
      renderApi();
    });
  });
  if (apiCopyBtn) {
    apiCopyBtn.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText((API_SNIPPETS[curApi] || API_SNIPPETS.curl).code);
        apiCopyBtn.textContent = "Copied";
        setTimeout(() => { apiCopyBtn.textContent = "Copy"; }, 1200);
      } catch {}
    });
  }
  renderApi();
})();
