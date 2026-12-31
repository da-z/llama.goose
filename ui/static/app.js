(() => {
  "use strict";

  // =========================================================================
  // 1. Minimal Inertia.js v3 Client Runtime
  // =========================================================================
  const pageEl = document.querySelector('script[data-page="app"][type="application/json"]');
  const initialPage = pageEl ? JSON.parse(pageEl.textContent) : {
    component: "Chat",
    props: { telemetry: {}, models: [], hardware: {} },
    url: "/",
    version: "llama-goose-ui-v1",
    flash: {},
    onceProps: {}
  };

  function getInitialTheme() {
    const attr = document.documentElement.dataset.theme;
    if (attr === "light" || attr === "dark") return attr;
    try {
      const saved = localStorage.getItem("lg-theme");
      if (saved === "light" || saved === "dark") return saved;
    } catch {}
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  }

  const isMac = typeof navigator !== "undefined" && /Mac|iPhone|iPad/i.test(navigator.platform || navigator.userAgent || "");
  const modKeyLabel = isMac ? "⌘↵" : "Ctrl+↵";
  const RAIL_MIN = 184;
  const RAIL_MAX = 420;
  const RAIL_DEFAULT = 240;
  const DRAWER_MIN = 300;
  const DRAWER_MAX = 960;
  const DRAWER_DEFAULT_CTX = 380;
  const DRAWER_DEFAULT_BROWSER = 540;
  const CHATS_STORAGE_KEY = "lg-chats-v1";
  const ACTIVE_CHAT_KEY = "lg-active-chat-id";

  function getInitialRailWidth() {
    try {
      const n = Number(localStorage.getItem("lg-rail-w"));
      if (isFinite(n) && n >= RAIL_MIN && n <= RAIL_MAX) return Math.round(n);
    } catch {}
    return RAIL_DEFAULT;
  }

  function getInitialDrawerWidth() {
    try {
      const n = Number(localStorage.getItem("lg-drawer-w"));
      if (isFinite(n) && n >= DRAWER_MIN && n <= DRAWER_MAX) return Math.round(n);
    } catch {}
    return null;
  }

  function getInitialPaneDock(key, fallback = "right") {
    try {
      const d = localStorage.getItem(key);
      if (d === "right" || d === "left" || d === "bottom" || d === "top" || d === "right-split") return d;
    } catch {}
    return fallback;
  }

  function getInitialDrawerHeight() {
    try {
      const n = Number(localStorage.getItem("lg-drawer-h"));
      if (isFinite(n) && n >= 200 && n <= 900) return Math.round(n);
    } catch {}
    return 360;
  }

  function getInitialRailCollapsed() {
    try { return localStorage.getItem("lg-rail-collapsed") === "1"; } catch { return false; }
  }

  function modelSupportsThinking(m) {
    if (!m) return false;
    const s = `${m.id || ""} ${m.name || ""} ${m.quant || ""}`.toLowerCase();
    return /qwen4|qwen3|pups|inkling|deepseek|qwq|r1|think|reason/.test(s);
  }

  function modelSupportsTools(m) {
    if (!m) return false;
    const s = `${m.id || ""} ${m.name || ""}`.toLowerCase();
    return !/smollm|135m/.test(s);
  }

  function renderModelDetailCardHtml(m) {
    if (!m) return "";
    const hasImg = typeof modelSupportsVision === "function" ? modelSupportsVision(m) : /qwen4|vl|vision|inkling/i.test(`${m.id} ${m.name}`);
    const hasReason = modelSupportsThinking(m);
    const hasTools = modelSupportsTools(m);
    const hasSpec = Boolean(m.drafter && m.drafter !== "None");
    const capRow = (ico, lbl, ok) => `
      <div class="pop-det-cap ${ok ? "ok" : "no"}">
        <span class="pop-det-cap-l">${ico}<span>${lbl}</span></span>
        <span class="pop-det-cap-r">${ok ? "✓" : "—"}</span>
      </div>`;
    const icoImg = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35"><rect x="2" y="2.5" width="12" height="11" rx="1.8"/><circle cx="5.7" cy="6.2" r="1.1"/><path d="M2.5 11.5l3.2-3 2.5 2.4 2.2-2 3.1 2.8"/></svg>';
    const icoReason = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35"><path d="M8 2.2a4.3 4.3 0 0 0-2.5 7.8v1.5h5V10A4.3 4.3 0 0 0 8 2.2z"/><path d="M6.2 13.5h3.6"/></svg>';
    const icoTools = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35"><rect x="2" y="2.5" width="12" height="11" rx="1.8"/><path d="M5 6.2l2 1.8-2 1.8M8.5 9.8h2.5"/></svg>';
    const icoSpec = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.35"><path d="M9.2 1.8L3.8 9h4.1l-1.1 5.2L12.2 7H8.1l1.1-5.2z"/></svg>';
    return `
      <div class="pop-det-hdr">
        <span class="pop-det-title">${esc(m.name)}</span>
      </div>
      <div class="pop-det-meta">
        <div class="pop-det-kv"><span>Format</span><span class="pop-det-val">${esc(m.quant || "—")}</span></div>
        <div class="pop-det-kv"><span>Context</span><span class="pop-det-val mono">${Number(m.context || 0).toLocaleString()}</span></div>
        <div class="pop-det-kv"><span>Max output</span><span class="pop-det-val mono">${Number(m.output || 0).toLocaleString()}</span></div>
        ${hasSpec ? `<div class="pop-det-kv"><span>Drafter</span><span class="pop-det-val">${esc(m.drafter)}</span></div>` : ""}
      </div>
      <div class="pop-det-div"></div>
      <div class="pop-det-caps">
        ${capRow(icoImg, "Image", hasImg)}
        ${capRow(icoReason, "Reasoning", hasReason)}
        ${capRow(icoTools, "Tools", hasTools)}
        ${capRow(icoSpec, "Speculative", hasSpec)}
      </div>`;
  }

  function getThinkingLevel(modelId) {
    if (!modelId) return "Medium";
    try {
      const map = JSON.parse(localStorage.getItem("lg-thinking-levels") || "{}");
      const v = map && map[modelId];
      if (v === "Off" || v === "Low" || v === "Medium" || v === "High") return v;
    } catch {}
    return "Medium";
  }

  function setThinkingLevel(modelId, level) {
    if (!modelId) return;
    try {
      const map = JSON.parse(localStorage.getItem("lg-thinking-levels") || "{}");
      map[modelId] = level;
      localStorage.setItem("lg-thinking-levels", JSON.stringify(map));
    } catch {}
  }

  function getInitialBrowserTool() {
    try { return localStorage.getItem("lg-browser-tool") === "1"; } catch { return false; }
  }

  function getInitialBrowserEval() {
    try { return localStorage.getItem("lg-browser-eval") === "1"; } catch { return false; }
  }

  function loadSavedChats() {
    try {
      const raw = localStorage.getItem(CHATS_STORAGE_KEY);
      const parsed = raw ? JSON.parse(raw) : [];
      return Array.isArray(parsed) ? parsed.filter((c) => c && c.id && Array.isArray(c.messages)) : [];
    } catch {
      return [];
    }
  }

  function getInitialActiveChatId(chats) {
    try {
      const id = localStorage.getItem(ACTIVE_CHAT_KEY);
      if (id && chats.some((c) => c.id === id)) return id;
    } catch {}
    return chats.length > 0 ? chats[0].id : null;
  }

  const initialChats = loadSavedChats();
  const initialActiveChatId = getInitialActiveChatId(initialChats);
  const initialActiveChat = initialChats.find((c) => c.id === initialActiveChatId) || null;

  function makeBrowserTabState() {
    return {
      input: "",
      loading: false,
      mode: "empty",
      viewMode: "visual",
      inspectMode: false,
      title: "",
      url: "",
      proxyUrl: "",
      text: "",
      viewport: { width: 1024, height: 768 },
      elements: [],
      inspected: null,
      history: [],
      histIdx: -1,
      canBack: false,
      canForward: false,
      moreOpen: false,
      typeDraft: "",
      error: "",
    };
  }
  const initialBrowserTab = makeBrowserTabState();
  const state = {
    page: initialPage,
    theme: getInitialTheme(),
    railWidth: getInitialRailWidth(),
    drawerWidth: getInitialDrawerWidth(),
    drawerHeight: getInitialDrawerHeight(),
    contextDock: getInitialPaneDock("lg-ctx-dock", "right"),
    browserDock: getInitialPaneDock("lg-browser-dock", "right"),
    railCollapsed: getInitialRailCollapsed(),
    browserToolEnabled: getInitialBrowserTool(),
    browserEvalEnabled: getInitialBrowserEval(),
    contextOpen: false,
    browserOpen: false,
    ctxOpen: false,
    drawerTab: "context",
    browserTabs: [initialBrowserTab],
    activeBrowserTabIdx: 0,
    browserPane: initialBrowserTab,
    chats: initialChats,
    activeChatId: initialActiveChatId,
    confirmDeleteChatId: null,
    attachedElements: [],
    attachedImages: [],
    onceCache: {},
    navBusy: false,
    selectedModel: (initialActiveChat && initialActiveChat.model) || "",
    popoverOpen: false,
    modelFilter: "",
    consoleTab: "models",
    logFilter: "all",
    selectedReqId: null,
    settingsOpen: false,
    systemPrompt: "You are a concise, helpful engineering assistant.",
    maxTokens: 2048,
    messages: initialActiveChat ? JSON.parse(JSON.stringify(initialActiveChat.messages)) : [],
    draft: (initialActiveChat && typeof initialActiveChat.draft === "string") ? initialActiveChat.draft : "",
    queue: [],
    nextQueueId: 1,
    pendingSteer: null,
    stopReason: null,
    streaming: false,
    abortCtrl: null,
    toast: null,
    toastTimer: null,
  };

  function serializeMessagesForStorage(msgs) {
    return (msgs || []).map((m) => {
      if (m.role === "user") {
        const out = { role: "user", content: String(m.content || ""), ts: m.ts || undefined };
        if (m.rawText != null) out.rawText = String(m.rawText);
        if (Array.isArray(m.attachments) && m.attachments.length > 0) out.attachments = m.attachments.map((a) => ({ ...a }));
        if (Array.isArray(m.images) && m.images.length > 0) out.images = m.images.map((im) => (typeof im === "string" ? im : { ...im }));
        return out;
      }
      return {
        role: "assistant",
        content: String(m.content || ""),
        model: m.model || "",
        metrics: m.metrics || null,
        error: m.error || null,
        interrupted: Boolean(m.interrupted),
        stopped: Boolean(m.stopped),
        tools: Array.isArray(m.tools) ? m.tools.map((t) => ({ name: t.name, args: t.args, status: t.status, result: t.result })) : [],
        toolHistory: Array.isArray(m.toolHistory) ? m.toolHistory : [],
      };
    });
  }

  function makeChatTitle(msgs) {
    const firstUser = (msgs || []).find((m) => m.role === "user" && String(m.content || "").trim());
    if (!firstUser) return "New chat";
    const s = String(firstUser.content).replace(/\s+/g, " ").trim();
    return s.length > 44 ? `${s.slice(0, 44)}…` : s;
  }

  function persistChats() {
    try {
      localStorage.setItem(CHATS_STORAGE_KEY, JSON.stringify(state.chats));
      if (state.activeChatId) localStorage.setItem(ACTIVE_CHAT_KEY, state.activeChatId);
      else localStorage.removeItem(ACTIVE_CHAT_KEY);
    } catch {}
  }

  function syncActiveChatMeta() {
    if (!state.activeChatId) return;
    const found = state.chats.find((c) => c.id === state.activeChatId);
    if (!found) return;
    found.model = state.selectedModel || found.model || "";
    found.draft = String(state.draft || "");
    persistChats();
  }

  function syncActiveChat() {
    if (!state.messages || state.messages.length === 0) return;
    const now = Date.now();
    const snap = serializeMessagesForStorage(state.messages);
    if (!state.activeChatId) {
      const id = `chat_${now}_${Math.random().toString(36).slice(2, 7)}`;
      state.activeChatId = id;
      state.chats.unshift({
        id,
        title: makeChatTitle(snap),
        updatedAt: now,
        model: state.selectedModel || "",
        draft: String(state.draft || ""),
        messages: snap,
      });
    } else {
      const idx = state.chats.findIndex((c) => c.id === state.activeChatId);
      const entry = {
        id: state.activeChatId,
        title: makeChatTitle(snap),
        updatedAt: now,
        model: state.selectedModel || "",
        draft: String(state.draft || ""),
        messages: snap,
      };
      if (idx >= 0) {
        state.chats.splice(idx, 1);
      }
      state.chats.unshift(entry);
    }
    persistChats();
  }

  function startNewChat() {
    if (state.streaming) return;
    syncActiveChatMeta();
    state.activeChatId = null;
    state.messages = [];
    state.draft = "";
    state.queue = [];
    persistChats();
    if (state.page.component !== "Chat") Inertia.visit("/chat");
    else renderApp();
  }

  function selectSavedChat(id) {
    if (state.streaming) return;
    syncActiveChatMeta();
    const found = state.chats.find((c) => c.id === id);
    if (!found) return;
    state.activeChatId = found.id;
    state.messages = JSON.parse(JSON.stringify(found.messages || []));
    state.draft = typeof found.draft === "string" ? found.draft : "";
    if (found.model && getModels().some((m) => m.id === found.model)) {
      state.selectedModel = found.model;
    }
    state.queue = [];
    persistChats();
    if (state.page.component !== "Chat") Inertia.visit("/chat");
    else renderApp();
  }

  function deleteSavedChat(id) {
    if (state.streaming && state.activeChatId === id) return;
    state.chats = state.chats.filter((c) => c.id !== id);
    if (state.activeChatId === id) {
      if (state.chats.length > 0) {
        const next = state.chats[0];
        state.activeChatId = next.id;
        state.messages = JSON.parse(JSON.stringify(next.messages || []));
        state.draft = typeof next.draft === "string" ? next.draft : "";
        if (next.model && getModels().some((m) => m.id === next.model)) {
          state.selectedModel = next.model;
        }
      } else {
        state.activeChatId = null;
        state.messages = [];
        state.draft = "";
      }
      state.queue = [];
    }
    persistChats();
    renderApp();
  }

  function getEffectiveDrawerWidth() {
    if (state.drawerWidth != null) return state.drawerWidth;
    return state.drawerTab === "browser" ? DRAWER_DEFAULT_BROWSER : DRAWER_DEFAULT_CTX;
  }

  function setDrawerWidth(px, persist = true) {
    const maxAllowed = Math.min(DRAWER_MAX, Math.max(DRAWER_MIN, Math.round(window.innerWidth * 0.72)));
    const clamped = Math.max(DRAWER_MIN, Math.min(maxAllowed, Math.round(Number(px) || DRAWER_DEFAULT_BROWSER)));
    state.drawerWidth = clamped;
    document.querySelectorAll(".ctx-drawer.dock-left, .ctx-drawer.dock-right").forEach((d) => {
      d.style.setProperty("--drawer-width", `${clamped}px`);
    });
    if (persist) {
      try { localStorage.setItem("lg-drawer-w", String(clamped)); } catch {}
    }
    return clamped;
  }

  function setDrawerHeight(px, persist = true) {
    const maxAllowed = Math.max(220, Math.round(window.innerHeight * 0.75));
    const clamped = Math.max(200, Math.min(maxAllowed, Math.round(Number(px) || 360)));
    state.drawerHeight = clamped;
    document.querySelectorAll(".ctx-drawer.dock-top, .ctx-drawer.dock-bottom").forEach((d) => {
      d.style.setProperty("--drawer-height", `${clamped}px`);
    });
    if (persist) {
      try { localStorage.setItem("lg-drawer-h", String(clamped)); } catch {}
    }
    return clamped;
  }

  function setPaneDock(pane, dock) {
    if (dock !== "right" && dock !== "left" && dock !== "bottom" && dock !== "top" && dock !== "right-split") return;
    if (pane === "context") {
      const clean = dock === "right-split" ? "right" : dock;
      state.contextDock = clean;
      state.contextOpen = true;
      if (state.browserOpen && state.browserDock === clean) state.drawerTab = "context";
      try { localStorage.setItem("lg-ctx-dock", clean); } catch {}
    } else {
      state.browserDock = dock;
      state.browserOpen = true;
      state.drawerTab = "browser";
      try { localStorage.setItem("lg-browser-dock", dock); } catch {}
    }
    state.ctxOpen = state.contextOpen || state.browserOpen;
    renderApp();
  }

  function setRailWidth(px, persist = true) {
    const clamped = Math.max(RAIL_MIN, Math.min(RAIL_MAX, Math.round(Number(px) || RAIL_DEFAULT)));
    state.railWidth = clamped;
    const shell = document.querySelector(".app-shell");
    if (shell) shell.style.setProperty("--rail-width", `${clamped}px`);
    if (persist) {
      try { localStorage.setItem("lg-rail-w", String(clamped)); } catch {}
    }
    return clamped;
  }

  function setRailCollapsed(collapsed) {
    state.railCollapsed = Boolean(collapsed);
    try { localStorage.setItem("lg-rail-collapsed", state.railCollapsed ? "1" : "0"); } catch {}
    renderApp();
  }

  function setBrowserToolEnabled(enabled) {
    state.browserToolEnabled = Boolean(enabled);
    try { localStorage.setItem("lg-browser-tool", state.browserToolEnabled ? "1" : "0"); } catch {}
    renderApp();
  }

  function setBrowserEvalEnabled(enabled) {
    state.browserEvalEnabled = Boolean(enabled);
    try { localStorage.setItem("lg-browser-eval", state.browserEvalEnabled ? "1" : "0"); } catch {}
    renderApp();
  }

  function applyTheme(next) {
    state.theme = next === "light" ? "light" : "dark";
    document.documentElement.dataset.theme = state.theme;
    try { localStorage.setItem("lg-theme", state.theme); } catch {}
  }
  applyTheme(state.theme);

  function toggleTheme() {
    applyTheme(state.theme === "dark" ? "light" : "dark");
    renderApp();
  }

  function cacheOnceProps(page) {
    if (!page.onceProps || !page.props) return;
    for (const [key, meta] of Object.entries(page.onceProps)) {
      const propName = (meta && meta.prop) || key;
      if (Object.prototype.hasOwnProperty.call(page.props, propName)) {
        state.onceCache[key] = { prop: propName, value: page.props[propName] };
      }
    }
  }
  cacheOnceProps(initialPage);

  function mergePageProps(nextPage, isPartial) {
    const merged = isPartial
      ? Object.assign({}, state.page.props, nextPage.props || {})
      : Object.assign({}, nextPage.props || {});
    for (const [key, entry] of Object.entries(state.onceCache)) {
      if (!Object.prototype.hasOwnProperty.call(merged, entry.prop)) {
        merged[entry.prop] = entry.value;
      }
    }
    nextPage.props = merged;
    cacheOnceProps(nextPage);
  }

  function showToast(msg) {
    state.toast = msg;
    if (state.toastTimer) clearTimeout(state.toastTimer);
    state.toastTimer = setTimeout(() => {
      state.toast = null;
      renderToast();
    }, 3000);
    renderToast();
  }

  function setProgress(mode) {
    const el = document.getElementById("inertia-progress");
    if (!el) return;
    el.className = "progress-bar" + (mode ? " " + mode : "");
  }

  const Inertia = {
    async visit(url, opts = {}) {
      const isPartial = Array.isArray(opts.only) && opts.only.length > 0;
      const headers = {
        "Accept": "text/html, application/xhtml+xml",
        "X-Requested-With": "XMLHttpRequest",
        "X-Inertia": "true",
        "X-Inertia-Version": state.page.version || "",
      };
      if (isPartial) {
        headers["X-Inertia-Partial-Component"] = state.page.component;
        headers["X-Inertia-Partial-Data"] = opts.only.join(",");
      } else {
        const cachedKeys = Object.keys(state.onceCache);
        if (cachedKeys.length > 0) {
          headers["X-Inertia-Except-Once-Props"] = cachedKeys.join(",");
        }
      }

      if (!opts.silent) {
        state.navBusy = true;
        setProgress("active");
      }

      try {
        const res = await fetch(url, { method: "GET", headers });
        if (res.status === 409) {
          const loc = res.headers.get("X-Inertia-Location") || "/";
          if (loc.startsWith("/") && !loc.startsWith("//")) window.location.href = loc;
          else window.location.reload();
          return;
        }
        if (!res.ok) return;
        const nextPage = await res.json();
        mergePageProps(nextPage, isPartial);
        state.page = nextPage;
        if (!isPartial) {
          if (!opts.replace && window.location.pathname !== nextPage.url) {
            window.history.pushState({ url: nextPage.url }, "", nextPage.url);
          }
          document.title = `llama.goose — ${nextPage.component}`;
        }
        syncSelectedModel();
        if (isPartial && opts.patchOnly) {
          patchRailHw();
        } else {
          renderApp();
        }
      } catch (_err) {
      } finally {
        if (!opts.silent) {
          state.navBusy = false;
          setProgress("done");
          setTimeout(() => setProgress(""), 200);
        }
      }
    },

    reload(only, silent = true) {
      return this.visit(state.page.url || window.location.pathname, {
        only,
        silent,
        replace: true,
        patchOnly: silent && state.page.component === "Chat",
      });
    },
  };

  window.addEventListener("popstate", () => {
    Inertia.visit(window.location.pathname, { replace: true });
  });

  // =========================================================================
  // 2. Formatting, Syntax Highlighting & Safe Markdown
  // =========================================================================
  function esc(s) {
    return String(s == null ? "" : s)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtNum(v, digits = 1) {
    if (v == null || !isFinite(v) || Number(v) <= 0) return "—";
    return Number(v).toFixed(digits);
  }

  function fmtCtx(n) {
    const num = Number(n);
    if (!num) return "—";
    return num >= 1024 ? `${Math.round(num / 1024)}K` : String(num);
  }

  function fmtDuration(sec) {
    if (sec == null || Number(sec) < 0) return "—";
    const s = Math.max(0, Math.round(Number(sec)));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return m > 0 ? `${m}m ${String(r).padStart(2, "0")}s` : `${r}s`;
  }

  function fmtWallMs(ms) {
    if (ms == null || !isFinite(ms) || ms < 0) return "";
    if (ms < 1000) return `${Math.round(ms)} ms`;
    const s = ms / 1000;
    if (s < 60) return `${s.toFixed(1)}s`;
    const m = Math.floor(s / 60);
    const r = Math.round(s % 60);
    return `${m}m ${r}s`;
  }

  function fmtCompactTok(n) {
    const num = Math.max(0, Math.round(Number(n) || 0));
    if (num >= 10000) return `${(num / 1000).toFixed(0)}k`;
    if (num >= 1000) return `${(num / 1000).toFixed(1)}k`;
    return String(num);
  }

  function highlightCode(code, lang) {
    const l = String(lang || "").toLowerCase();
    const isJson = l === "json";
    const isHashComment = ["py","python","sh","bash","zsh","yaml","yml","toml","rb","r"].includes(l);
    const kwSet = new Set([
      "fn","let","var","const","mut","pub","struct","enum","impl","trait","type","import","from","export","default",
      "return","if","else","elif","while","for","in","loop","break","continue","match","switch","case","try","catch",
      "finally","throw","raise","def","class","async","await","yield","with","as","pass","lambda","and","or","not",
      "true","false","null","None","True","False","nil","void","static","inline","extern","sizeof","typedef","new",
      "delete","this","self","super","distinct","root","select","where","join","group","order","by","limit","insert",
      "into","values","update","set","create","table","using","namespace","template","typename","auto","constexpr"
    ]);
    const tySet = new Set([
      "i8","i16","i32","i64","u8","u16","u32","u64","f16","f32","f64","bool","usize","isize","int","float","double",
      "char","str","string","String","Vec","Option","Result","Promise","Array","Object","Map","Set","vec2","vec3",
      "vec4","uvec4","ivec4","mat4","UVec4","Vec4","dict","list","tuple","bytes","uint32_t","int32_t","size_t"
    ]);

    const src = String(code || "");
    const out = [];
    let i = 0;
    const n = src.length;

    while (i < n) {
      const ch = src[i];
      const next = i + 1 < n ? src[i + 1] : "";

      if ((ch === "/" && next === "/") || (isHashComment && ch === "#") || (l === "sql" && ch === "-" && next === "-")) {
        let j = i;
        while (j < n && src[j] !== "\n") j++;
        out.push(`<span class="tok-cm">${esc(src.slice(i, j))}</span>`);
        i = j;
        continue;
      }
      if (ch === "/" && next === "*") {
        let j = src.indexOf("*/", i + 2);
        j = j < 0 ? n : j + 2;
        out.push(`<span class="tok-cm">${esc(src.slice(i, j))}</span>`);
        i = j;
        continue;
      }
      if (ch === '"' || ch === "'" || ch === "`") {
        const q = ch;
        let j = i + 1;
        while (j < n) {
          if (src[j] === "\\" && j + 1 < n) { j += 2; continue; }
          if (src[j] === q) { j += 1; break; }
          if (src[j] === "\n" && q !== "`") break;
          j += 1;
        }
        const tok = src.slice(i, j);
        if (isJson && q === '"') {
          let k = j;
          while (k < n && (src[k] === " " || src[k] === "\t")) k++;
          const cls = src[k] === ":" ? "tok-fn" : "tok-str";
          out.push(`<span class="${cls}">${esc(tok)}</span>`);
        } else {
          out.push(`<span class="tok-str">${esc(tok)}</span>`);
        }
        i = j;
        continue;
      }
      if ((ch >= "0" && ch <= "9") && (i === 0 || !/[A-Za-z0-9_$]/.test(src[i - 1]))) {
        let j = i;
        if (ch === "0" && (next === "x" || next === "X")) {
          j += 2;
          while (j < n && /[0-9a-fA-F_]/.test(src[j])) j++;
        } else {
          while (j < n && /[0-9._eE+-]/.test(src[j])) {
            if ((src[j] === "+" || src[j] === "-") && src[j - 1] !== "e" && src[j - 1] !== "E") break;
            j++;
          }
        }
        out.push(`<span class="tok-num">${esc(src.slice(i, j))}</span>`);
        i = j;
        continue;
      }
      if (/[A-Za-z_$]/.test(ch)) {
        let j = i + 1;
        while (j < n && /[A-Za-z0-9_$]/.test(src[j])) j++;
        const word = src.slice(i, j);
        if (kwSet.has(word)) out.push(`<span class="tok-kw">${esc(word)}</span>`);
        else if (tySet.has(word) || (/^[A-Z][A-Za-z0-9_]+$/.test(word) && !/^[A-Z0-9_]+$/.test(word))) out.push(`<span class="tok-ty">${esc(word)}</span>`);
        else if (j < n && src[j] === "(") out.push(`<span class="tok-fn">${esc(word)}</span>`);
        else out.push(esc(word));
        i = j;
        continue;
      }
      out.push(esc(ch));
      i += 1;
    }
    return out.join("");
  }

  function splitTableRow(line) {
    let s = line.trim();
    if (s.startsWith("|")) s = s.slice(1);
    if (s.endsWith("|")) s = s.slice(0, -1);
    return s.split("|").map((c) => c.trim());
  }

  function isTableSep(line) {
    const cells = splitTableRow(line);
    return cells.length >= 2 && cells.every((c) => /^:?-{2,}:?$/.test(c));
  }

  function inlineFmt(s) {
    // Stash inline code spans with private-use placeholders so bold/italic wrap around `code` cleanly
    const codes = [];
    const withTokens = String(s || "").replace(/`([^`]+)`/g, (_, inner) => {
      const idx = codes.length;
      codes.push(`<code>${esc(inner)}</code>`);
      return `\uE000${idx}\uE001`;
    });
    const formatted = esc(withTokens)
      .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>')
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>");
    return formatted.replace(/\uE000(\d+)\uE001/g, (_, idx) => codes[Number(idx)] || "");
  }

  function renderProseSegment(text) {
    const lines = text.split("\n");
    const out = [];
    let inUl = false;
    let inOl = false;

    function closeLists() {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (inOl) { out.push("</ol>"); inOl = false; }
    }

    for (let i = 0; i < lines.length; i++) {
      const line = lines[i];
      const next = i + 1 < lines.length ? lines[i + 1] : "";
      if (line.includes("|") && next && isTableSep(next)) {
        closeLists();
        const headers = splitTableRow(line);
        const aligns = splitTableRow(next).map((c) => {
          if (c.startsWith(":") && c.endsWith(":")) return "center";
          if (c.endsWith(":")) return "right";
          return "left";
        });
        const rows = [];
        let j = i + 2;
        while (j < lines.length && lines[j].trim() && lines[j].includes("|")) {
          rows.push(splitTableRow(lines[j]));
          j += 1;
        }
        const ths = headers.map((h, ci) => `<th style="text-align:${aligns[ci] || "left"}">${inlineFmt(h)}</th>`).join("");
        const trs = rows.map((r) =>
          `<tr>${headers.map((_, ci) => `<td style="text-align:${aligns[ci] || "left"}">${inlineFmt(r[ci] || "")}</td>`).join("")}</tr>`
        ).join("");
        out.push(`<div class="md-table-wrap"><table class="md-table"><thead><tr>${ths}</tr></thead><tbody>${trs}</tbody></table></div>`);
        i = j - 1;
        continue;
      }
      if (line.trim() && /^={3,}\s*$/.test(next)) {
        closeLists();
        out.push(`<h2>${inlineFmt(line.trim())}</h2>`);
        i += 1;
        continue;
      }
      if (line.trim() && /^-{3,}\s*$/.test(next)) {
        closeLists();
        out.push(`<h3>${inlineFmt(line.trim())}</h3>`);
        i += 1;
        continue;
      }
      if (/^\s*[-*_]{3,}\s*$/.test(line)) {
        closeLists();
        out.push("<hr>");
      } else if (/^>\s?/.test(line)) {
        closeLists();
        out.push(`<blockquote>${inlineFmt(line.replace(/^>\s?/, ""))}</blockquote>`);
      } else if (/^###\s+/.test(line)) {
        closeLists();
        out.push(`<h3>${inlineFmt(line.replace(/^###\s+/, ""))}</h3>`);
      } else if (/^##\s+/.test(line)) {
        closeLists();
        out.push(`<h2>${inlineFmt(line.replace(/^##\s+/, ""))}</h2>`);
      } else if (/^#\s+/.test(line)) {
        closeLists();
        out.push(`<h1>${inlineFmt(line.replace(/^#\s+/, ""))}</h1>`);
      } else if (/^\s*[-*]\s+/.test(line)) {
        if (inOl) { out.push("</ol>"); inOl = false; }
        if (!inUl) { out.push("<ul>"); inUl = true; }
        out.push(`<li>${inlineFmt(line.replace(/^\s*[-*]\s+/, ""))}</li>`);
      } else if (/^\s*\d+\.\s+/.test(line)) {
        if (inUl) { out.push("</ul>"); inUl = false; }
        if (!inOl) { out.push("<ol>"); inOl = true; }
        out.push(`<li>${inlineFmt(line.replace(/^\s*\d+\.\s+/, ""))}</li>`);
      } else if (line.trim() === "") {
        closeLists();
      } else {
        closeLists();
        out.push(`<p>${inlineFmt(line)}</p>`);
      }
    }
    closeLists();
    return out.join("");
  }

  function stripToolCallsForDisplay(raw) {
    let s = String(raw || "");
    s = s.replace(/<tool_call>[\s\S]*?<\/tool_call>/g, "");
    const openIdx = s.indexOf("<tool_call>");
    if (openIdx >= 0) {
      s = s.slice(0, openIdx);
    }
    return s.trim();
  }

  function hasPendingToolCallTag(raw) {
    const s = String(raw || "");
    const lastOpen = s.lastIndexOf("<tool_call>");
    if (lastOpen < 0) return false;
    return s.indexOf("</tool_call>", lastOpen) < 0;
  }

  function renderMarkdown(raw, thinkOpenOverride) {
    let text = stripToolCallsForDisplay(raw);
    let thinkHtml = "";

    const thinkMatch = text.match(/<think>([\s\S]*?)(<\/think>|$)/);
    if (thinkMatch) {
      const thinkBody = thinkMatch[1].trim();
      const closed = thinkMatch[2] === "</think>";
      text = text.replace(thinkMatch[0], "").trimStart();
      if (thinkBody) {
        const isOpen = typeof thinkOpenOverride === "boolean" ? thinkOpenOverride : !closed;
        thinkHtml = `<details class="think-block"${isOpen ? " open" : ""}><summary class="think-trigger"><span class="${closed ? "" : "shimmer-label"}">Thinking</span><span class="think-chev">${ICONS.chev}</span></summary><div class="think-body">${esc(thinkBody)}</div></details>`;
      }
    } else if (text.includes("</think>")) {
      const idx = text.indexOf("</think>");
      const thinkBody = text.slice(0, idx).trim();
      text = text.slice(idx + 8).trimStart();
      if (thinkBody) {
        const isOpen = typeof thinkOpenOverride === "boolean" ? thinkOpenOverride : false;
        thinkHtml = `<details class="think-block"${isOpen ? " open" : ""}><summary class="think-trigger"><span>Thinking</span><span class="think-chev">${ICONS.chev}</span></summary><div class="think-body">${esc(thinkBody)}</div></details>`;
      }
    }

    const segs = [];
    const fenceRe = /```([a-zA-Z0-9_+-]*)[ \t]*\n([\s\S]*?)(?:\n```[ \t]*(?=\n|$)|```|$)/g;
    let lastIdx = 0;
    let m;
    while ((m = fenceRe.exec(text)) !== null) {
      if (m.index > lastIdx) segs.push(renderProseSegment(text.slice(lastIdx, m.index)));
      const lang = m[1] || "text";
      const code = m[2].replace(/\n$/, "");
      segs.push(
        `<div class="code-block"><div class="code-head"><span>${esc(lang)}</span><button type="button" class="btn ghost sm copy-code-btn" data-code="${esc(code)}">Copy</button></div><pre><code>${highlightCode(code, lang)}</code></pre></div>`
      );
      lastIdx = fenceRe.lastIndex;
    }
    if (lastIdx < text.length) segs.push(renderProseSegment(text.slice(lastIdx)));
    const pendingTagHtml = hasPendingToolCallTag(raw)
      ? `<div class="tool-trigger"><span class="shimmer-label">Preparing browser tool call...</span></div>`
      : "";
    return thinkHtml + segs.join("") + pendingTagHtml;
  }

  function renderSparkline(values, color, id) {
    const arr = Array.isArray(values) ? values.filter((x) => typeof x === "number" && x > 0) : [];
    const w = 320;
    const h = 48;
    if (arr.length === 0) {
      return `<svg class="spark-svg" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
        <line x1="0" y1="${h - 6}" x2="${w}" y2="${h - 6}" stroke="var(--border-muted)" stroke-width="1"/>
      </svg>`;
    }
    const pts = arr.length === 1 ? [arr[0], arr[0]] : arr;
    const maxV = Math.max(...pts) * 1.12;
    const minV = Math.min(...pts) * 0.7;
    const span = Math.max(maxV - minV, 1);
    const coords = pts.map((v, i) => {
      const x = (i / (pts.length - 1)) * w;
      const y = h - 4 - ((v - minV) / span) * (h - 10);
      return [x, y];
    });
    const lineD = coords.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
    const areaD = `${lineD} L${w},${h} L0,${h} Z`;
    return `<svg class="spark-svg" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
      <defs>
        <linearGradient id="g-${id}" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="${color}" stop-opacity="0.14"/>
          <stop offset="100%" stop-color="${color}" stop-opacity="0.0"/>
        </linearGradient>
      </defs>
      <path d="${areaD}" fill="url(#g-${id})"/>
      <path d="${lineD}" fill="none" stroke="${color}" stroke-width="1.5" vector-effect="non-scaling-stroke"/>
    </svg>`;
  }

  // =========================================================================
  // 3. Model Selection & Actions
  // =========================================================================
  function getModels() {
    return Array.isArray(state.page.props.models) ? state.page.props.models : [];
  }

  function getTelemetry() {
    return state.page.props.telemetry || {};
  }

  function syncSelectedModel() {
    const tel = getTelemetry();
    const models = getModels();
    if (!state.selectedModel) {
      if (tel.loaded_model) state.selectedModel = tel.loaded_model;
      else if (tel.default_model) state.selectedModel = tel.default_model;
      else if (models.length > 0) state.selectedModel = models[0].id;
    }
  }
  syncSelectedModel();

  function currentModelObj() {
    const models = getModels();
    return models.find((m) => m.id === state.selectedModel) || models[0] || null;
  }

  async function apiLoadModel(modelId) {
    state.selectedModel = modelId;
    state.popoverOpen = false;
    renderApp();
    showToast(`Loading ${modelId}...`);
    try {
      const res = await fetch("/api/load", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: modelId }),
      });
      const data = await res.json();
      if (res.ok) showToast(`${modelId} ready`);
      else showToast(data.error || `Failed to load ${modelId}`);
    } catch (e) {
      showToast(`Load error: ${e.message}`);
    }
    await Inertia.reload(["telemetry", "models", "logs"], false);
  }

  async function apiUnloadModel() {
    state.popoverOpen = false;
    try {
      const res = await fetch("/api/unload", { method: "POST" });
      const data = await res.json();
      if (res.ok && data.unloaded) showToast("Model unloaded — VRAM released");
      else showToast("Cannot unload while a request is active");
    } catch (e) {
      showToast(`Unload error: ${e.message}`);
    }
    await Inertia.reload(["telemetry", "models", "logs"], false);
  }

  // =========================================================================
  // 4. Streaming Chat Controller (with Queue & Steer)
  // =========================================================================
  function resizeChatInput(el) {
    if (!el) return;
    el.style.height = "auto";
    el.style.height = Math.min(el.scrollHeight, 180) + "px";
  }

  function updateComposerActions() {
    const hasDraft = state.draft.trim().length > 0;
    const queueBtn = document.getElementById("queue-chat-btn");
    const steerBtn = document.getElementById("steer-chat-btn");
    if (queueBtn) queueBtn.disabled = !hasDraft;
    if (steerBtn) steerBtn.disabled = !hasDraft;
  }

  function setDraft(val) {
    state.draft = val;
    const inputEl = document.getElementById("chat-input");
    if (inputEl) {
      inputEl.value = val;
      resizeChatInput(inputEl);
    }
    updateComposerActions();
  }

  function focusChatInput(toEnd = false) {
    const inputEl = document.getElementById("chat-input");
    if (!inputEl) return;
    inputEl.focus({ preventScroll: true });
    if (toEnd) {
      const len = inputEl.value.length;
      try { inputEl.setSelectionRange(len, len); } catch {}
    }
  }

  function readAndClearComposer() {
    const inputEl = document.getElementById("chat-input");
    const raw = inputEl ? inputEl.value : state.draft;
    const text = raw.trim();
    if (!text) return "";
    setDraft("");
    return text;
  }

  function queueMessage(promptOverride) {
    const text = promptOverride != null ? String(promptOverride).trim() : readAndClearComposer();
    if (!text) return;
    if (!state.streaming) {
      sendChat(text);
      return;
    }
    state.queue.push({ id: state.nextQueueId++, text });
    renderApp();
    if (promptOverride == null) focusChatInput(true);
  }

  function steerChat(promptOverride, removeQueueId = null) {
    const text = promptOverride != null ? String(promptOverride).trim() : readAndClearComposer();
    if (!text) return;
    if (removeQueueId != null) {
      state.queue = state.queue.filter((q) => q.id !== removeQueueId);
    }
    if (!state.streaming) {
      sendChat(text);
      return;
    }
    state.pendingSteer = text;
    state.stopReason = "steer";
    if (state.abortCtrl) state.abortCtrl.abort();
    if (promptOverride == null) focusChatInput(true);
  }

  function sendQueuedNow(queueId) {
    const item = state.queue.find((q) => q.id === queueId);
    if (!item) return;
    if (state.streaming) {
      steerChat(item.text, queueId);
    } else {
      state.queue = state.queue.filter((q) => q.id !== queueId);
      sendChat(item.text);
    }
  }

  function editQueuedItem(queueId) {
    const item = state.queue.find((q) => q.id === queueId);
    if (!item) return;
    state.queue = state.queue.filter((q) => q.id !== queueId);
    const inputEl = document.getElementById("chat-input");
    const cur = (inputEl ? inputEl.value : state.draft).trim();
    setDraft(cur ? `${cur}\n${item.text}` : item.text);
    renderApp();
    focusChatInput(true);
  }

  function removeQueuedItem(queueId) {
    state.queue = state.queue.filter((q) => q.id !== queueId);
    renderApp();
  }

  function clearQueue() {
    state.queue = [];
    renderApp();
  }

  // =========================================================================
  // 4b. Opt-In Browse & In-Browser Tool Runtime (OpenCode browse approach)
  // =========================================================================
  function buildBrowseToolPrompt() {
    const lines = [
      "You have an opt-in Web & Live Side-Browser Tool enabled for this conversation.",
      "Emit tool calls using exact tags: <tool_call>{\"name\":\"TOOL_NAME\",\"arguments\":{...}}</tool_call>",
      "ROUTING RULES (follow strictly):",
      "1. Distinguish between TEXT FETCH, WEB SEARCH, and WEB BROWSER:",
      "   - For any search request (e.g. 'search for X'), ALWAYS use web_search first — do NOT type into google.com (Google Search blocks proxied iframes). If the user wants to see search results visually in the Browser sidebar, open https://search.brave.com/search?q=...",
      "   - Use web_fetch for reading text pages, documentation, articles, raw files, or factual lookups. web_fetch returns clean plain text and does NOT open the visual Browser sidebar.",
      "   - Use browser_open (and browser_click, browser_type, browser_scroll, browser_inspect, browser_nav) ONLY when the user asks to browse, open, visit, show, view, click, type on, scroll, or inspect a website in the live web browser sidebar.",
      "2. NEVER open browser popups or navigate the user's main tab.",
      "3. Use browser_info ONLY when the user asks about this local app, GPU, VRAM, RAM, or hardware telemetry.",
      "Available tools:",
      '- web_search({"query":"search terms","limit":5}): search the public web and return titles, URLs, and snippets.',
      '- web_fetch({"url":"https://..."}): lightweight text-only fetch of a public webpage (articles, docs, text pages) without opening the Browser sidebar.',
      '- browser_open({"url":"https://..."}): open a public URL in the live right-hand Browser sidebar (rendered in the user\'s browser) and return title, URL, visible text, and interactive elements with CSS selectors.',
      '- browser_click({"selector":"CSS"} or {"x":500,"y":300}): click an element or coordinate inside the live Browser sidebar page.',
      '- browser_type({"text":"...","selector":"CSS (optional)","submit":true}): type text into the live Browser sidebar page and optionally press Enter.',
      '- browser_scroll({"dy":400}): scroll the live Browser sidebar page vertically (negative scrolls up).',
      '- browser_inspect({"selector":"CSS","limit":15} or {"x":500,"y":300}): inspect DOM elements (tag, selector, text, href, attributes, bounds) in the live Browser sidebar page.',
      '- browser_nav({"dir":"back|forward|reload"}): navigate back, forward, or reload the live Browser sidebar.',
      '- browser_info({}): inspect local llama.goose app state & live GPU/VRAM/RAM telemetry.',
      '- browser_ui({"action":"set_theme|navigate|console_tab|select_model|set_sidebar_width|copy_text","value":...}): control the llama.goose UI.',
    ];
    if (state.browserEvalEnabled) {
      lines.push('- browser_eval({"code":"JS body returning a value"}): run JavaScript inside the live Browser sidebar page.');
    }
    lines.push("After emitting <tool_call>...</tool_call>, stop and wait for <tool_response> before giving your final answer. Always cite facts from tool outputs accurately.");
    return lines.join("\n");
  }

  function safeSerialize(val, maxLen = 4000) {
    let str;
    try {
      if (typeof val === "string") {
        str = val;
      } else if (val === undefined) {
        str = "undefined";
      } else {
        const seen = new WeakSet();
        str = JSON.stringify(val, (_k, v) => {
          if (typeof v === "bigint") return `${v.toString()}n`;
          if (typeof v === "function") return `[Function ${v.name || "anonymous"}]`;
          if (typeof Node !== "undefined" && v instanceof Node) {
            return `<${v.nodeName.toLowerCase()}${v.id ? `#${v.id}` : ""}>`;
          }
          if (v && typeof v === "object") {
            if (seen.has(v)) return "[Circular]";
            seen.add(v);
          }
          return v;
        }, 2);
      }
    } catch (e) {
      str = String(val);
    }
    if (str == null) str = "null";
    return str.length > maxLen ? `${str.slice(0, maxLen)}\n... [truncated ${str.length - maxLen} chars]` : str;
  }

  function parseToolCallBody(body) {
    const trimmed = String(body || "").trim();
    if (!trimmed) return null;
    // 1. JSON format: {"name": "...", "arguments": {...}}
    const braceIdx = trimmed.indexOf("{");
    if (braceIdx >= 0) {
      let depth = 0;
      let inStr = false;
      let escNext = false;
      let endIdx = -1;
      for (let i = braceIdx; i < trimmed.length; i++) {
        const c = trimmed[i];
        if (escNext) { escNext = false; continue; }
        if (inStr) {
          if (c === "\\") escNext = true;
          else if (c === '"') inStr = false;
        } else {
          if (c === '"') inStr = true;
          else if (c === "{") depth++;
          else if (c === "}") {
            depth--;
            if (depth === 0) { endIdx = i; break; }
          }
        }
      }
      if (endIdx > braceIdx) {
        try {
          const obj = JSON.parse(trimmed.slice(braceIdx, endIdx + 1));
          if (obj && typeof obj.name === "string" && obj.name.trim()) {
            const args = (obj.arguments && typeof obj.arguments === "object")
              ? obj.arguments
              : ((obj.args && typeof obj.args === "object") ? obj.args : {});
            return { name: obj.name.trim(), args };
          }
        } catch {}
      }
    }
    // 2. Qwen XML function format: <function=name><parameter=k>v</parameter></function>
    const fnMatch = trimmed.match(/<function=([a-zA-Z0-9_.-]+)>([\s\S]*?)(?:<\/function>|$)/);
    if (fnMatch) {
      const name = fnMatch[1].trim();
      const args = {};
      const paramRe = /<parameter=([a-zA-Z0-9_.-]+)>([\s\S]*?)<\/parameter>/g;
      let pm;
      while ((pm = paramRe.exec(fnMatch[2])) !== null) {
        const k = pm[1].trim();
        const rawVal = pm[2].trim();
        try { args[k] = JSON.parse(rawVal); } catch { args[k] = rawVal; }
      }
      return { name, args };
    }
    return null;
  }

  function extractToolCalls(raw) {
    const src = String(raw || "");
    const calls = [];
    let lastEnd = 0;
    const closedRe = /<tool_call>([\s\S]*?)<\/tool_call>/g;
    let m;
    while ((m = closedRe.exec(src)) !== null) {
      const parsed = parseToolCallBody(m[1]);
      if (parsed) calls.push(parsed);
      lastEnd = closedRe.lastIndex;
    }
    // Also handle a trailing unclosed <tool_call>{...} when model stops on </tool_call> special token / EOS
    const rem = src.slice(lastEnd);
    const openIdx = rem.indexOf("<tool_call>");
    if (openIdx >= 0) {
      const parsed = parseToolCallBody(rem.slice(openIdx + 11));
      if (parsed) calls.push(parsed);
    }
    return calls;
  }

  function toolMeta(name, args) {
    const a = args || {};
    switch (name) {
      case "web_search":
        return { kind: "search", verb: "Search", target: String(a.query || "").slice(0, 72), live: `Searching "${String(a.query || "").slice(0, 48)}"...` };
      case "web_fetch": {
        let host = String(a.url || "");
        try { const u = new URL(host); host = u.hostname + (u.pathname && u.pathname !== "/" ? u.pathname : ""); } catch {}
        return { kind: "fetch", verb: "Fetch", target: host.slice(0, 72), live: `Fetching ${host.slice(0, 48)}...` };
      }
      case "browser_open":
        return { kind: "browser", verb: "Browse", target: String(a.url || "").slice(0, 72), live: `Opening ${String(a.url || "").slice(0, 48)} in side browser...` };
      case "browser_type":
        return { kind: "browser", verb: "Type", target: String(a.text || "").slice(0, 64), live: `Typing in side browser...` };
      case "browser_scroll":
        return { kind: "browser", verb: "Scroll", target: `dy=${Number(a.dy || 360)}`, live: "Scrolling side browser..." };
      case "browser_inspect":
        return { kind: "browser", verb: "Inspect", target: String(a.selector || (a.x != null ? `${a.x},${a.y}` : "*")).slice(0, 64), live: "Inspecting side browser DOM..." };
      case "browser_nav":
        return { kind: "browser", verb: "Nav", target: String(a.dir || "reload"), live: `Browser ${String(a.dir || "reload")}...` };
      case "browser_info":
        return { kind: "browser", verb: "Browser", target: "app & GPU telemetry", live: "Inspecting app & telemetry..." };
      case "browser_dom":
        return { kind: "browser", verb: "DOM", target: String(a.selector || "*").slice(0, 64), live: `Querying ${String(a.selector || "*").slice(0, 40)}...` };
      case "browser_click":
        return { kind: "browser", verb: "Click", target: String(a.selector || (a.x != null ? `(${a.x}, ${a.y})` : "")).slice(0, 64), live: `Clicking ${String(a.selector || "page").slice(0, 40)}...` };
      case "browser_ui":
        return { kind: "browser", verb: "UI", target: `${String(a.action || "")}${a.value != null ? ` ${String(a.value).slice(0, 36)}` : ""}`, live: `Updating UI (${String(a.action || "")})...` };
      case "browser_fetch":
        return { kind: "fetch", verb: "Fetch", target: String(a.url || "").slice(0, 72), live: `Fetching ${String(a.url || "").slice(0, 48)}...` };
      case "browser_eval":
        return { kind: "browser", verb: "Eval", target: String(a.code || "").replace(/\s+/g, " ").slice(0, 64), live: "Evaluating JS in browser..." };
      default:
        return { kind: "browser", verb: name, target: "", live: `Running ${name}...` };
    }
  }

  function formatToolBadge(t) {
    if (t.status === "running") return "";
    if (t.status === "err") {
      const errMsg = t.result && t.result.error ? String(t.result.error) : "";
      const codeM = errMsg.match(/\b(4\d\d|5\d\d)\b/);
      const lbl = codeM ? `HTTP ${codeM[1]}` : "Failed";
      return `<span class="act-badge err" title="${esc(errMsg || "Tool failed")}">${esc(lbl)}</span>`;
    }
    if (t.name === "web_search" && t.result && Array.isArray(t.result.results)) {
      const n = t.result.results.length;
      return `<span class="act-badge">${n} ${n === 1 ? "result" : "results"}</span>`;
    }
    if (t.name === "web_fetch" && t.result && t.result.status) {
      return `<span class="act-badge ok">${Number(t.result.status)}</span>`;
    }
    if ((t.name === "browser_dom" || t.name === "browser_inspect") && t.result && typeof t.result.count === "number") {
      return `<span class="act-badge">${t.result.count} ${t.result.count === 1 ? "node" : "nodes"}</span>`;
    }
    return '<span class="act-badge ok">ok</span>';
  }

  let liveBrowserIframe = null;
  let liveIframeLoadResolve = null;

  function ensureBrowserIframe() {
    const f = document.getElementById("bp-iframe");
    if (!f) return liveBrowserIframe;
    if (!f.__lgLoadBound) {
      f.__lgLoadBound = true;
      f.addEventListener("load", () => {
        const bp = state.browserPane;
        if (!bp.proxyUrl) return;
        bp.loading = false;
        attachIframeInspectListener(f);
        const snap = extractIframeSnapshot(f);
        if (snap) {
          if (snap.title) bp.title = snap.title;
          bp.text = snap.text || "";
          bp.elements = snap.elements || [];
          if (bp.url) recordBrowserRecent(bp.url, bp.title || bp.url);
        }
        if (liveIframeLoadResolve) {
          const res = liveIframeLoadResolve;
          liveIframeLoadResolve = null;
          res(snap);
        }
        renderApp();
      });
    }
    liveBrowserIframe = f;
    return f;
  }

  function syncBrowserIframe() {
    const bp = state.browserPane;
    const host = document.getElementById("bp-iframe-host");
    if (!host) return;
    const bSlot = state.browserDock === "right-split" ? "right" : state.browserDock;
    const sameDock = state.contextOpen && state.browserOpen && state.contextDock === bSlot && state.browserDock !== "right-split";
    const browserActive = state.browserOpen && (!sameDock || state.drawerTab === "browser");
    const visible = Boolean(
      state.page.component === "Chat" &&
      browserActive &&
      bp.mode === "page" &&
      bp.viewMode === "visual" &&
      bp.proxyUrl
    );
    const targetSlot = document.querySelector(`[data-dock-iframe="${bSlot}"]`);
    if (targetSlot && host.parentElement !== targetSlot) {
      targetSlot.appendChild(host);
    }
    host.style.display = visible ? "flex" : "none";
    if (visible) ensureBrowserIframe();
  }

  function buildCssSelector(el) {
    if (!el || el.nodeType !== 1) return "";
    if (el.id) return `#${CSS.escape ? CSS.escape(el.id) : el.id}`;
    const parts = [];
    let cur = el;
    let depth = 0;
    while (cur && cur.nodeType === 1 && depth < 4) {
      let seg = cur.tagName.toLowerCase();
      if (cur.id) {
        parts.unshift(`#${CSS.escape ? CSS.escape(cur.id) : cur.id}`);
        break;
      }
      const parent = cur.parentElement;
      if (parent) {
        const same = Array.from(parent.children).filter((c) => c.tagName === cur.tagName);
        if (same.length > 1) seg += `:nth-of-type(${same.indexOf(cur) + 1})`;
      }
      parts.unshift(seg);
      cur = parent;
      depth++;
    }
    return parts.join(" > ");
  }

  function describeDomElement(el) {
    if (!el || el.nodeType !== 1) return null;
    const r = el.getBoundingClientRect();
    return {
      tag: el.tagName.toLowerCase(),
      selector: buildCssSelector(el),
      text: (el.innerText || el.textContent || el.getAttribute("aria-label") || el.getAttribute("placeholder") || "").replace(/\s+/g, " ").trim().slice(0, 160),
      href: el.getAttribute("href") || undefined,
      role: el.getAttribute("role") || undefined,
      rect: { x: Math.round(r.left), y: Math.round(r.top), w: Math.round(r.width), h: Math.round(r.height) },
    };
  }

  function extractIframeSnapshot(iframe) {
    const bp = state.browserPane;
    try {
      const doc = iframe && iframe.contentDocument;
      const win = iframe && iframe.contentWindow;
      if (!doc || !doc.body) return null;
      const title = (doc.title || "").trim() || bp.url;
      let text = (doc.body.innerText || doc.body.textContent || "").replace(/\n{3,}/g, "\n\n").trim().slice(0, 12000);
      if (!text && doc.documentElement && /enablejs|captcha|turnstile/i.test(doc.documentElement.innerHTML.slice(0, 8000))) {
        text = "[This site returned an origin-locked JavaScript anti-bot gate and cannot render inside the sidebar proxy. Use web_search or open search.brave.com instead.]";
      }
      const nodes = Array.from(doc.querySelectorAll("a[href], button, input, textarea, select, [role='button']")).slice(0, 60);
      const elements = [];
      for (const el of nodes) {
        const r = el.getBoundingClientRect();
        if (r.width <= 0 && r.height <= 0) continue;
        const desc = describeDomElement(el);
        if (desc) elements.push(desc);
        if (elements.length >= 28) break;
      }
      return {
        ok: true,
        url: bp.url,
        title,
        text,
        elements,
        viewport: { width: win ? win.innerWidth : 0, height: win ? win.innerHeight : 0 },
        scroll: { x: win ? Math.round(win.scrollX) : 0, y: win ? Math.round(win.scrollY) : 0 },
      };
    } catch {
      return { ok: true, url: bp.url, title: bp.title || bp.url, text: bp.text || "", elements: bp.elements || [] };
    }
  }

  function clearIframeInspectOverlay(iframe) {
    try {
      const doc = (iframe || liveBrowserIframe) && (iframe || liveBrowserIframe).contentDocument;
      if (!doc) return;
      const box = doc.getElementById("__lg-inspect-box");
      const tip = doc.getElementById("__lg-inspect-tip");
      const pop = doc.getElementById("__lg-inspect-pop");
      if (box) box.style.display = "none";
      if (tip) tip.style.display = "none";
      if (pop) pop.remove();
      doc.__lgInspectLocked = false;
      if (doc.documentElement) doc.documentElement.style.cursor = "";
    } catch {}
  }

  function attachIframeInspectListener(iframe) {
    try {
      const doc = iframe && iframe.contentDocument;
      if (!doc || doc.__lgInspectBound) return;
      doc.__lgInspectBound = true;

      const ensureOverlays = () => {
        let box = doc.getElementById("__lg-inspect-box");
        let tip = doc.getElementById("__lg-inspect-tip");
        if (!box && doc.body) {
          box = doc.createElement("div");
          box.id = "__lg-inspect-box";
          box.style.cssText = "position:fixed;z-index:2147483646;pointer-events:none;display:none;background:rgba(56,189,248,0.22);border:1.5px solid rgba(56,189,248,0.85);box-sizing:border-box;border-radius:2px;";
          doc.body.appendChild(box);
        }
        if (!tip && doc.body) {
          tip = doc.createElement("div");
          tip.id = "__lg-inspect-tip";
          tip.style.cssText = "position:fixed;z-index:2147483647;pointer-events:none;display:none;background:#ffffff;color:#18181b;border-radius:6px;padding:7px 10px;box-shadow:0 6px 20px rgba(0,0,0,0.35);font:12px/1.45 system-ui,-apple-system,sans-serif;min-width:170px;max-width:280px;border:1px solid rgba(0,0,0,0.08);";
          doc.body.appendChild(tip);
        }
        return { box, tip };
      };

      doc.addEventListener("mousemove", (e) => {
        if (!state.browserPane.inspectMode) {
          clearIframeInspectOverlay(iframe);
          return;
        }
        if (doc.__lgInspectLocked) return;
        const target = e.target;
        if (!target || target.nodeType !== 1 || target.id === "__lg-inspect-box" || target.id === "__lg-inspect-tip" || target.closest("#__lg-inspect-pop")) return;
        const { box, tip } = ensureOverlays();
        if (!box || !tip) return;
        const r = target.getBoundingClientRect();
        if (r.width <= 0 && r.height <= 0) return;
        if (doc.documentElement) doc.documentElement.style.cursor = "crosshair";

        box.style.display = "block";
        box.style.background = "rgba(56,189,248,0.22)";
        box.style.borderColor = "rgba(56,189,248,0.85)";
        box.style.left = `${Math.round(r.left)}px`;
        box.style.top = `${Math.round(r.top)}px`;
        box.style.width = `${Math.round(r.width)}px`;
        box.style.height = `${Math.round(r.height)}px`;

        const tag = target.tagName.toLowerCase();
        const idPart = target.id ? `#${target.id}` : "";
        const clsList = typeof target.className === "string"
          ? target.className.trim().split(/\s+/).filter(Boolean).slice(0, 2).map((c) => `.${c}`).join("")
          : "";
        const label = `${tag}${idPart}${clsList}`;
        const role = target.getAttribute("role") || "generic";
        const nameTxt = (target.getAttribute("aria-label") || target.innerText || "").replace(/\s+/g, " ").trim().slice(0, 48);
        const dims = `${Math.round(r.width)} × ${Math.round(r.height)}`;

        tip.innerHTML =
          `<div style="display:flex;align-items:baseline;justify-content:space-between;gap:10px;margin-bottom:4px">` +
          `<span style="font-weight:600;color:#4338ca;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(label)}</span>` +
          `<span style="color:#71717a;font-size:11px;white-space:nowrap">${esc(dims)}</span>` +
          `</div>` +
          `<div style="border-top:1px solid #e4e4e7;padding-top:4px;font-size:11px;color:#52525b;display:flex;flex-direction:column;gap:2px">` +
          (nameTxt ? `<div style="display:flex;justify-content:space-between;gap:8px"><span style="color:#71717a">Name</span><span style="color:#18181b;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(nameTxt)}</span></div>` : "") +
          `<div style="display:flex;justify-content:space-between;gap:8px"><span style="color:#71717a">Role</span><span style="color:#18181b">${esc(role)}</span></div>` +
          `</div>`;
        tip.style.display = "block";
        const winW = (iframe.contentWindow && iframe.contentWindow.innerWidth) || 400;
        const winH = (iframe.contentWindow && iframe.contentWindow.innerHeight) || 400;
        const tr = tip.getBoundingClientRect();
        const tipLeft = Math.max(6, Math.min(winW - tr.width - 6, r.left));
        const tipTop = (r.bottom + tr.height + 10 <= winH) ? (r.bottom + 8) : Math.max(6, r.top - tr.height - 8);
        tip.style.left = `${Math.round(tipLeft)}px`;
        tip.style.top = `${Math.round(tipTop)}px`;
      }, true);

      doc.addEventListener("mouseleave", () => {
        if (!doc.__lgInspectLocked) clearIframeInspectOverlay(iframe);
      }, true);

      doc.addEventListener("click", (e) => {
        if (!state.browserPane.inspectMode) return;
        if (e.target && e.target.closest && e.target.closest("#__lg-inspect-pop")) return;
        e.preventDefault();
        e.stopPropagation();
        const target = e.target;
        const desc = describeDomElement(target);
        if (!desc) return;

        const { box, tip } = ensureOverlays();
        const r = target.getBoundingClientRect();
        if (tip) tip.style.display = "none";
        if (box) {
          box.style.display = "block";
          box.style.background = "transparent";
          box.style.borderColor = "#93c5fd";
          box.style.left = `${Math.round(r.left)}px`;
          box.style.top = `${Math.round(r.top)}px`;
          box.style.width = `${Math.round(r.width)}px`;
          box.style.height = `${Math.round(r.height)}px`;
        }
        doc.__lgInspectLocked = true;
        if (doc.documentElement) doc.documentElement.style.cursor = "";

        const oldPop = doc.getElementById("__lg-inspect-pop");
        if (oldPop) oldPop.remove();

        const pop = doc.createElement("div");
        pop.id = "__lg-inspect-pop";
        pop.style.cssText = "position:fixed;z-index:2147483647;background:#1c1c1e;color:#f4f4f5;border:1px solid rgba(255,255,255,0.12);border-radius:10px;padding:10px 12px;box-shadow:0 12px 32px rgba(0,0,0,0.55);font:13px/1.45 system-ui,-apple-system,sans-serif;width:290px;max-width:calc(100vw - 16px);box-sizing:border-box;";
        pop.innerHTML =
          `<div style="border-left:2px solid rgba(255,255,255,0.22);padding-left:9px;margin-bottom:10px;font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;color:#a1a1aa;word-break:break-all">${esc(desc.selector)}</div>` +
          `<div style="display:flex;align-items:center;gap:8px">` +
          `<input id="__lg-inspect-comment" type="text" placeholder="Add an optional comment..." style="flex:1;min-width:0;background:transparent;border:none;outline:none;color:#f4f4f5;font:13px system-ui,-apple-system,sans-serif;padding:2px 0">` +
          `<button id="__lg-inspect-ok" type="button" title="Add to chat" style="width:26px;height:26px;border:none;border-radius:6px;background:transparent;color:#a1a1aa;cursor:pointer;display:inline-flex;align-items:center;justify-content:center;flex-shrink:0"><svg viewBox="0 0 24 24" width="16" height="16" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg></button>` +
          `</div>`;
        doc.body.appendChild(pop);

        const winW = (iframe.contentWindow && iframe.contentWindow.innerWidth) || 400;
        const winH = (iframe.contentWindow && iframe.contentWindow.innerHeight) || 400;
        const pr = pop.getBoundingClientRect();
        const popLeft = Math.max(8, Math.min(winW - pr.width - 8, r.left));
        const popTop = (r.bottom + pr.height + 12 <= winH) ? (r.bottom + 8) : Math.max(8, r.top - pr.height - 8);
        pop.style.left = `${Math.round(popLeft)}px`;
        pop.style.top = `${Math.round(popTop)}px`;

        const inp = doc.getElementById("__lg-inspect-comment");
        const okBtn = doc.getElementById("__lg-inspect-ok");
        const commit = () => {
          const comment = inp ? inp.value.trim() : "";
          const bp = state.browserPane;
          state.attachedElements.push({
            id: `el-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            selector: desc.selector,
            tag: desc.tag,
            text: desc.text || "",
            href: desc.href || "",
            url: bp.url || "",
            comment,
          });
          bp.inspected = desc;
          bp.inspectMode = false;
          clearIframeInspectOverlay(iframe);
          renderApp();
          focusChatInput(true);
        };
        if (okBtn) {
          okBtn.addEventListener("mouseenter", () => { okBtn.style.background = "rgba(255,255,255,0.08)"; okBtn.style.color = "#fff"; });
          okBtn.addEventListener("mouseleave", () => { okBtn.style.background = "transparent"; okBtn.style.color = "#a1a1aa"; });
          okBtn.addEventListener("click", (ev) => { ev.preventDefault(); ev.stopPropagation(); commit(); });
        }
        if (inp) {
          inp.focus();
          inp.addEventListener("keydown", (ev) => {
            if (ev.key === "Enter") { ev.preventDefault(); commit(); }
            else if (ev.key === "Escape") {
              ev.preventDefault();
              clearIframeInspectOverlay(iframe);
              state.browserPane.inspectMode = false;
              renderApp();
            }
          });
        }
      }, true);
    } catch {}
  }

  window.addEventListener("message", (e) => {
    const msg = e && e.data;
    if (!msg || typeof msg !== "object") return;
    if (msg.type === "lg-proxy-nav" && typeof msg.url === "string" && /^https?:\/\//i.test(msg.url)) {
      browserApiCall("navigate", { url: msg.url }, undefined, true);
    } else if (msg.type === "lg-proxy-meta") {
      if (msg.title && msg.title !== state.browserPane.title) {
        state.browserPane.title = msg.title;
        renderApp();
      }
    }
  });
  window.addEventListener("resize", () => syncBrowserIframe());

  function summarizeBrowserForModel(data) {
    if (!data) return {};
    return {
      url: data.url,
      title: data.title,
      viewport: data.viewport,
      scroll: data.scroll,
      clicked: data.clicked,
      text: String(data.text || "").slice(0, 3500),
      elements: Array.isArray(data.elements)
        ? data.elements.slice(0, 24).map((e) => ({ tag: e.tag, selector: e.selector, text: e.text, href: e.href || undefined, rect: e.rect }))
        : undefined,
    };
  }

  function updateBrowserHistoryFlags() {
    const bp = state.browserPane;
    bp.canBack = bp.histIdx > 0;
    bp.canForward = bp.histIdx >= 0 && bp.histIdx < bp.history.length - 1;
  }

  async function iframeNavigateTo(url, pushHistory, signal, openDrawer) {
    const bp = state.browserPane;
    if (openDrawer) {
      state.browserOpen = true;
      state.ctxOpen = true;
      state.drawerTab = "browser";
    }
    bp.loading = true;
    bp.error = "";
    bp.mode = "page";
    bp.url = url;
    bp.input = url;
    bp.inspected = null;
    if (pushHistory) {
      if (bp.histIdx < bp.history.length - 1) bp.history = bp.history.slice(0, bp.histIdx + 1);
      if (bp.history[bp.history.length - 1] !== url) {
        bp.history.push(url);
        bp.histIdx = bp.history.length - 1;
      }
    }
    updateBrowserHistoryFlags();
    const proxyUrl = `/api/proxy?url=${encodeURIComponent(url)}`;
    bp.proxyUrl = proxyUrl;
    renderApp();
    const f = ensureBrowserIframe();
    syncBrowserIframe();
    return await new Promise((resolve) => {
      let settled = false;
      const done = (snap) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        if (liveIframeLoadResolve === done) liveIframeLoadResolve = null;
        bp.loading = false;
        renderApp();
        resolve(snap || extractIframeSnapshot(f) || { ok: true, url: bp.url, title: bp.title || bp.url, text: bp.text });
      };
      const timer = setTimeout(() => done(null), 12000);
      if (signal) {
        signal.addEventListener("abort", () => done({ ok: false, error: "Aborted" }), { once: true });
      }
      liveIframeLoadResolve = done;
      f.src = proxyUrl;
    });
  }

  async function browserApiCall(endpoint, payload, signal, openDrawer = true) {
    const bp = state.browserPane;
    const p = payload || {};
    if (openDrawer) {
      state.browserOpen = true;
      state.ctxOpen = true;
      state.drawerTab = "browser";
    }
    if (endpoint === "navigate") {
      const url = String(p.url || "").trim();
      if (!url) return { ok: false, error: "Missing URL" };
      return await iframeNavigateTo(url, true, signal, openDrawer);
    }
    if (endpoint === "nav") {
      const dir = String(p.dir || "reload");
      if (dir === "back" && bp.histIdx > 0) {
        bp.histIdx -= 1;
        updateBrowserHistoryFlags();
        return await iframeNavigateTo(bp.history[bp.histIdx], false, signal, openDrawer);
      }
      if (dir === "forward" && bp.histIdx < bp.history.length - 1) {
        bp.histIdx += 1;
        updateBrowserHistoryFlags();
        return await iframeNavigateTo(bp.history[bp.histIdx], false, signal, openDrawer);
      }
      if (bp.url) return await iframeNavigateTo(bp.url, false, signal, openDrawer);
      return { ok: false, error: "No page loaded" };
    }
    const f = liveBrowserIframe;
    const doc = f && f.contentDocument;
    const win = f && f.contentWindow;
    if (!doc || !win) return { ok: false, error: "No live page loaded in Browser sidebar" };

    try {
      if (endpoint === "inspect") {
        let els = [];
        if (p.selector) {
          els = Array.from(doc.querySelectorAll(p.selector)).slice(0, Number(p.limit) || 15).map(describeDomElement).filter(Boolean);
        } else if (typeof p.x === "number" && typeof p.y === "number") {
          const hit = doc.elementFromPoint(p.x, p.y);
          if (hit) els = [describeDomElement(hit)].filter(Boolean);
        } else {
          const snap = extractIframeSnapshot(f);
          els = (snap && snap.elements) || [];
        }
        if (els.length > 0) bp.inspected = els[0];
        renderApp();
        return { ok: true, count: els.length, elements: els };
      }
      if (endpoint === "click") {
        let el = null;
        if (p.selector) el = doc.querySelector(p.selector);
        else if (typeof p.x === "number" && typeof p.y === "number") el = doc.elementFromPoint(p.x, p.y);
        if (!el) return { ok: false, error: "Element not found" };
        el.scrollIntoView({ block: "center", inline: "center" });
        const link = el.closest ? el.closest("a[href]") : null;
        const href = link && link.getAttribute("href");
        if (href && !href.startsWith("#") && !/^(javascript|mailto|tel|data):/i.test(href)) {
          const resolved = new URL(href, bp.url).href;
          return await iframeNavigateTo(resolved, true, signal, openDrawer);
        }
        el.click();
        await new Promise((r) => setTimeout(r, 250));
        const snap = extractIframeSnapshot(f);
        if (snap) {
          bp.text = snap.text;
          bp.elements = snap.elements;
          snap.clicked = describeDomElement(el);
        }
        renderApp();
        return snap || { ok: true, url: bp.url };
      }
      if (endpoint === "type") {
        let el = p.selector ? doc.querySelector(p.selector) : doc.activeElement;
        if (!el || el === doc.body) el = doc.querySelector("input:not([type='hidden']), textarea");
        if (!el) return { ok: false, error: "No editable input found" };
        el.focus();
        if ("value" in el) {
          el.value = String(p.text || "");
          el.dispatchEvent(new Event("input", { bubbles: true }));
          el.dispatchEvent(new Event("change", { bubbles: true }));
        }
        if (p.submit && el.form) {
          const form = el.form;
          const m = (form.getAttribute("method") || "get").toLowerCase();
          if (m === "get") {
            const u = new URL(form.getAttribute("action") || bp.url, bp.url);
            const fd = new FormData(form);
            fd.forEach((v, k) => { if (typeof v === "string") u.searchParams.set(k, v); });
            return await iframeNavigateTo(u.href, true, signal, openDrawer);
          }
          form.requestSubmit ? form.requestSubmit() : form.submit();
        }
        await new Promise((r) => setTimeout(r, 200));
        const snap = extractIframeSnapshot(f);
        renderApp();
        return snap || { ok: true, url: bp.url };
      }
      if (endpoint === "scroll") {
        win.scrollBy({ left: Number(p.dx) || 0, top: Number(p.dy != null ? p.dy : 400), behavior: "smooth" });
        await new Promise((r) => setTimeout(r, 200));
        return extractIframeSnapshot(f) || { ok: true, url: bp.url };
      }
      if (endpoint === "eval") {
        const fn = new win.Function(String(p.code || ""));
        const val = fn();
        return { ok: true, result: safeSerialize(val) };
      }
      return { ok: false, error: `Unknown browser action: ${endpoint}` };
    } catch (err) {
      return { ok: false, error: err && err.message ? err.message : String(err) };
    }
  }

  async function runBrowserTool(name, args, signal) {
    const a = args || {};
    try {
      if (name === "web_search") {
        const query = String(a.query || a.q || "").trim();
        if (!query) return { ok: false, error: "Missing search query" };
        const res = await fetch("/api/browse", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal,
          body: JSON.stringify({ action: "search", query, limit: Number(a.limit) || 5 }),
        });
        const data = await res.json();
        return data.ok ? { ok: true, data } : { ok: false, error: data.error || `HTTP ${res.status}` };
      }

      if (name === "web_fetch") {
        const url = String(a.url || "").trim();
        if (!url) return { ok: false, error: "Missing URL" };
        const res = await fetch("/api/browse", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal,
          body: JSON.stringify({ action: "fetch", url, max_chars: Number(a.max_chars) || 7000 }),
        });
        const data = await res.json();
        return data.ok ? { ok: true, data } : { ok: false, error: data.error || `HTTP ${res.status}` };
      }

      if (name === "browser_info") {
        const tel = getTelemetry();
        const hw = state.page.props.hardware || {};
        return {
          ok: true,
          data: {
            url: window.location.href,
            pathname: window.location.pathname,
            title: document.title,
            view: state.page.component,
            theme: state.theme,
            sidebar: { width: state.railWidth, collapsed: state.railCollapsed },
            viewport: { width: window.innerWidth, height: window.innerHeight, dpr: window.devicePixelRatio || 1 },
            browser: { userAgent: navigator.userAgent, language: navigator.language, timezone: Intl.DateTimeFormat().resolvedOptions().timeZone, now: new Date().toISOString() },
            selectedModel: state.selectedModel,
            models: getModels().map((m) => ({ id: m.id, name: m.name, context: m.context, drafter: m.drafter, loaded: Boolean(m.loaded) })),
            telemetry: {
              loaded_model: tel.loaded_model || null,
              gpu: hw.gpu || tel.gpu_name || null,
              vram_used_mib: tel.vram_used_mib,
              vram_total_mib: tel.vram_total_mib,
              gpu_power_w: tel.gpu_power_w,
              gpu_power_limit_w: tel.gpu_power_limit_w,
              pcie: tel.pcie_width_cur ? `Gen ${tel.pcie_gen_cur} x${tel.pcie_width_cur}` : null,
              gpu_clock_mhz: tel.gpu_clock_mhz,
              gpu_clock_max_mhz: tel.gpu_clock_max_mhz,
              gpu_temp_c: tel.gpu_temp_c,
              ram_used_gb: tel.ram_used_gb,
              ram_total_gb: tel.ram_total_gb,
              total_requests: tel.total_requests,
            },
          },
        };
      }

      if (name === "browser_open") {
        const url = String(a.url || "").trim();
        if (!url) return { ok: false, error: "Missing URL" };
        const data = await browserApiCall("navigate", { url, width: a.width || 1024, height: a.height || 768 }, signal, true);
        return data.ok ? { ok: true, data: summarizeBrowserForModel(data) } : { ok: false, error: data.error || "Navigation failed" };
      }

      if (name === "browser_type") {
        const text = String(a.text || "");
        const data = await browserApiCall("type", { text, selector: a.selector || undefined, submit: Boolean(a.submit) }, signal, true);
        return data.ok ? { ok: true, data: summarizeBrowserForModel(data) } : { ok: false, error: data.error || "Type failed" };
      }

      if (name === "browser_scroll") {
        const data = await browserApiCall("scroll", { dx: Number(a.dx) || 0, dy: Number(a.dy != null ? a.dy : 400) }, signal, true);
        return data.ok ? { ok: true, data: summarizeBrowserForModel(data) } : { ok: false, error: data.error || "Scroll failed" };
      }

      if (name === "browser_nav") {
        const data = await browserApiCall("nav", { dir: String(a.dir || "reload") }, signal, true);
        return data.ok ? { ok: true, data: summarizeBrowserForModel(data) } : { ok: false, error: data.error || "Nav failed" };
      }

      if (name === "browser_inspect") {
        const data = await browserApiCall("inspect", { x: a.x, y: a.y, selector: a.selector, limit: Number(a.limit) || 15 }, signal, true);
        return data.ok ? { ok: true, data } : { ok: false, error: data.error || "Inspect failed" };
      }

      if (name === "browser_dom") {
        const selector = String(a.selector || "").trim();
        if (!selector) return { ok: false, error: "Missing CSS selector" };
        if (state.browserPane.mode === "page" && state.browserPane.url) {
          const data = await browserApiCall("inspect", { selector, limit: Number(a.limit) || 15 }, signal, true);
          return data.ok ? { ok: true, data } : { ok: false, error: data.error || "Inspect failed" };
        }
        const limit = Math.max(1, Math.min(40, Number(a.limit) || 20));
        const nodes = Array.from(document.querySelectorAll(selector)).slice(0, limit);
        const items = nodes.map((el) => {
          const r = el.getBoundingClientRect();
          const txt = (el.textContent || "").replace(/\s+/g, " ").trim().slice(0, 260);
          return {
            tag: el.tagName.toLowerCase(),
            id: el.id || undefined,
            className: typeof el.className === "string" && el.className ? el.className.slice(0, 120) : undefined,
            text: txt || undefined,
            href: el.getAttribute("href") || undefined,
            value: "value" in el && typeof el.value === "string" ? el.value.slice(0, 180) : undefined,
            rect: { x: Math.round(r.x), y: Math.round(r.y), w: Math.round(r.width), h: Math.round(r.height) },
          };
        });
        return { ok: true, data: { selector, count: items.length, elements: items } };
      }

      if (name === "browser_click") {
        const hasCoords = a.x != null && a.y != null;
        const selector = String(a.selector || "").trim();
        if (hasCoords || (state.browserPane.mode === "page" && state.browserPane.url)) {
          const data = await browserApiCall("click", { x: a.x, y: a.y, selector: selector || undefined }, signal, true);
          return data.ok ? { ok: true, data: summarizeBrowserForModel(data) } : { ok: false, error: data.error || "Click failed" };
        }
        if (!selector) return { ok: false, error: "Provide selector or x, y" };
        const el = document.querySelector(selector);
        if (!el) return { ok: false, error: `No element matched "${selector}"` };
        if (el.id === "browser-tool-toggle" || el.id === "browser-eval-toggle" || el.id === "browse-toggle-pill" || el.closest("[data-browser-tool-opt]")) {
          return { ok: false, error: "Cannot programmatically toggle the Browse Tool opt-in setting" };
        }
        el.click();
        return { ok: true, data: { clicked: selector, tag: el.tagName.toLowerCase(), text: (el.textContent || "").trim().slice(0, 80) } };
      }

      if (name === "browser_ui") {
        const action = String(a.action || "").trim();
        const val = a.value;
        if (action === "set_theme") {
          const t = val === "light" ? "light" : (val === "dark" ? "dark" : null);
          if (!t) return { ok: false, error: 'value must be "light" or "dark"' };
          applyTheme(t);
          renderApp();
          return { ok: true, data: { theme: state.theme } };
        }
        if (action === "navigate") {
          const allowed = ["/chat", "/console", "/requests"];
          const target = String(val || "").startsWith("/") ? String(val) : `/${String(val || "")}`;
          if (!allowed.includes(target)) return { ok: false, error: `Allowed routes: ${allowed.join(", ")}` };
          await Inertia.visit(target);
          return { ok: true, data: { navigated: target } };
        }
        if (action === "console_tab") {
          const allowed = ["models", "hardware", "logs"];
          if (!allowed.includes(String(val))) return { ok: false, error: `Allowed tabs: ${allowed.join(", ")}` };
          state.consoleTab = String(val);
          if (state.page.component !== "Console") await Inertia.visit("/console");
          else renderApp();
          return { ok: true, data: { consoleTab: state.consoleTab } };
        }
        if (action === "select_model") {
          const models = getModels();
          const hit = models.find((m) => m.id === String(val));
          if (!hit) return { ok: false, error: `Unknown model "${val}"` };
          state.selectedModel = hit.id;
          renderApp();
          return { ok: true, data: { selectedModel: hit.id } };
        }
        if (action === "set_sidebar_width") {
          if (val === "collapse") { setRailCollapsed(true); return { ok: true, data: { collapsed: true } }; }
          if (val === "expand") { setRailCollapsed(false); return { ok: true, data: { collapsed: false, width: state.railWidth } }; }
          const w = val === "reset" ? setRailWidth(RAIL_DEFAULT, true) : setRailWidth(val, true);
          if (state.railCollapsed) setRailCollapsed(false);
          return { ok: true, data: { width: w, collapsed: false } };
        }
        if (action === "open_tab") {
          const url = String(val || "").trim();
          if (!url) return { ok: false, error: "Missing URL" };
          const data = await browserApiCall("navigate", { url, width: 1024, height: 768 }, signal, true);
          return data.ok ? { ok: true, data: summarizeBrowserForModel(data) } : { ok: false, error: data.error || "Navigation failed" };
        }
        if (action === "copy_text") {
          await navigator.clipboard.writeText(String(val || ""));
          return { ok: true, data: { copiedChars: String(val || "").length } };
        }
        return { ok: false, error: `Unknown browser_ui action "${action}"` };
      }

      if (name === "browser_fetch") {
        const url = String(a.url || "").trim();
        if (!url || (!url.startsWith("/") && !/^https?:\/\//i.test(url))) {
          return { ok: false, error: "URL must start with /, http://, or https://" };
        }
        const res = await fetch(url, { method: "GET", signal });
        const ctype = res.headers.get("content-type") || "";
        const txt = await res.text();
        return {
          ok: res.ok,
          data: {
            url,
            status: res.status,
            contentType: ctype,
            body: txt.length > 6000 ? `${txt.slice(0, 6000)}\n... [truncated]` : txt,
          },
        };
      }

      if (name === "browser_eval") {
        if (!state.browserEvalEnabled) {
          return { ok: false, error: "browser_eval is disabled; enable 'Allow JS eval in this tab' in Settings" };
        }
        const code = String(a.code || "").trim();
        if (!code) return { ok: false, error: "Missing JS code" };
        if (state.browserPane.mode === "page" && state.browserPane.url) {
          const data = await browserApiCall("eval", { code }, signal, true);
          return data.ok ? { ok: true, data: safeSerialize(data.result, 4000) } : { ok: false, error: data.error || "Eval failed" };
        }
        let fn;
        try {
          fn = new Function(`return (async () => { return (${code}); })();`);
        } catch {
          fn = new Function(`return (async () => {\n${code}\n})();`);
        }
        const result = await fn();
        return { ok: true, data: safeSerialize(result, 4000) };
      }

      return { ok: false, error: `Unknown tool "${name}"` };
    } catch (err) {
      return { ok: false, error: err && err.message ? err.message : String(err) };
    }
  }

  async function sendChat(promptOverride) {
    if (state.streaming) {
      queueMessage(promptOverride);
      return;
    }
    let text = promptOverride != null ? String(promptOverride).trim() : readAndClearComposer();
    const rawUserText = text;
    const attached = promptOverride == null && state.attachedElements.length > 0 ? state.attachedElements.slice() : [];
    const attachedImgs = promptOverride == null && Array.isArray(state.attachedImages) && state.attachedImages.length > 0 ? state.attachedImages.slice() : [];
    if (!text && attached.length === 0 && attachedImgs.length === 0) return;
    if (attached.length > 0) {
      state.attachedElements = [];
      const refLines = attached.map((a) => {
        const meta = [`selector: ${a.selector}`, a.text ? `text: "${a.text.slice(0, 120)}"` : "", a.href ? `href: ${a.href}` : "", a.url ? `url: ${a.url}` : ""].filter(Boolean).join(" | ");
        return a.comment ? `${a.comment}\n(${meta})` : `[Element] ${meta}`;
      }).join("\n");
      text = text ? `${refLines}\n\n${text}` : refLines;
    }
    if (attachedImgs.length > 0) {
      state.attachedImages = [];
    }

    const modelObj = currentModelObj();
    const modelId = modelObj ? modelObj.id : "qwen4-35b-a3b-mtp";
    const toolArmed = Boolean(state.browserToolEnabled);
    const loopMessages = [];
    const sysParts = [];
    if (state.systemPrompt.trim()) sysParts.push(state.systemPrompt.trim());
    if (modelSupportsThinking(modelObj)) {
      const lvl = getThinkingLevel(modelId);
      if (lvl === "Off") sysParts.push("Respond directly without step-by-step chain-of-thought.");
      else if (lvl === "Low") sysParts.push("Keep internal reasoning brief and concise.");
      else if (lvl === "High") sysParts.push("Think thoroughly and carefully before answering.");
    }
    if (toolArmed) sysParts.push(buildBrowseToolPrompt());
    if (sysParts.length > 0) {
      loopMessages.push({ role: "system", content: sysParts.join("\n\n") });
    }
    const toApiUserContent = (txt, imgs) => {
      if (!Array.isArray(imgs) || imgs.length === 0) return txt;
      const parts = [];
      if (txt) parts.push({ type: "text", text: txt });
      for (const im of imgs) {
        const url = typeof im === "string" ? im : (im && im.dataUrl ? im.dataUrl : "");
        if (url) parts.push({ type: "image_url", image_url: { url } });
      }
      return parts.length > 0 ? parts : txt;
    };
    for (const m of state.messages) {
      if (m.role === "user") {
        loopMessages.push({ role: "user", content: toApiUserContent(m.content, m.images) });
      } else if (m.role === "assistant" && !m.stopped) {
        if (Array.isArray(m.toolHistory) && m.toolHistory.length > 0) {
          for (const h of m.toolHistory) loopMessages.push(h);
        }
        if (m.content) loopMessages.push({ role: "assistant", content: m.content });
      }
    }
    loopMessages.push({ role: "user", content: toApiUserContent(text, attachedImgs) });

    const userMsg = { role: "user", content: text, ts: Date.now() };
    if (attached.length > 0) {
      userMsg.rawText = rawUserText;
      userMsg.attachments = attached.map((a) => ({ ...a }));
    }
    if (attachedImgs.length > 0) {
      userMsg.images = attachedImgs.map((im) => (typeof im === "string" ? im : { ...im }));
    }
    state.messages.push(userMsg);
    syncActiveChat();
    const assistantMsg = {
      role: "assistant",
      model: modelId,
      content: "",
      tools: [],
      toolHistory: [],
      streaming: true,
      interrupted: false,
      stopped: false,
      metrics: null,
      error: null,
    };
    state.messages.push(assistantMsg);
    state.streaming = true;
    state.stopReason = null;
    state.abortCtrl = new AbortController();
    renderApp();
    scrollChatBottom();
    if (promptOverride == null) focusChatInput(true);

    const t0 = performance.now();
    let firstTokAt = 0;
    const MAX_TOOL_STEPS = 5;
    const seenToolKeys = new Set();
    let consecFailSteps = 0;
    let allowTools = toolArmed;

    try {
      for (let step = 0; step <= MAX_TOOL_STEPS; step++) {
        const reqBody = {
          model: modelId,
          stream: true,
          max_tokens: Number(state.maxTokens) || 2048,
          messages: loopMessages,
        };
        if (modelSupportsThinking(modelObj)) {
          const lvl = getThinkingLevel(modelId);
          reqBody.reasoning_effort = lvl === "Off" ? "none" : lvl.toLowerCase();
        }
        const res = await fetch("/v1/chat/completions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: state.abortCtrl.signal,
          body: JSON.stringify(reqBody),
        });

        if (!res.ok) {
          const errTxt = await res.text();
          throw new Error(`HTTP ${res.status}: ${errTxt.slice(0, 200)}`);
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder();
        let buf = "";
        let stepRaw = "";
        const prefixContent = assistantMsg.content;

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const parts = buf.split("\n");
          buf = parts.pop() || "";

          for (const rawLine of parts) {
            const line = rawLine.trim();
            if (!line.startsWith("data:")) continue;
            const payload = line.slice(5).trim();
            if (payload === "[DONE]") continue;
            let obj;
            try { obj = JSON.parse(payload); } catch { continue; }
            if (obj.choices && obj.choices[0] && obj.choices[0].delta) {
              const d = obj.choices[0].delta;
              const piece = (d.reasoning_content || "") + (d.content || "");
              if (piece) {
                if (!firstTokAt) firstTokAt = performance.now();
                stepRaw += piece;
                assistantMsg.content = prefixContent ? `${prefixContent}\n\n${stepRaw}` : stepRaw;
                updateStreamingMessage(assistantMsg);
              }
            }
            if (obj.timings || obj.usage) {
              assistantMsg.metrics = {
                timings: obj.timings || {},
                usage: obj.usage || {},
                wallMs: performance.now() - t0,
                ttftMs: firstTokAt ? (firstTokAt - t0) : null,
              };
            }
          }
        }

        const calls = allowTools ? extractToolCalls(stepRaw) : [];
        if (!calls.length) {
          const cleanFinal = stripToolCallsForDisplay(stepRaw);
          assistantMsg.content = prefixContent
            ? (cleanFinal ? `${prefixContent}\n\n${cleanFinal}` : prefixContent)
            : cleanFinal;
          break;
        }

        // Preserve any non-tool text before tool execution
        const cleanStepText = stripToolCallsForDisplay(stepRaw);
        assistantMsg.content = prefixContent
          ? (cleanStepText ? `${prefixContent}\n\n${cleanStepText}` : prefixContent)
          : cleanStepText;

        const responses = [];
        let stepHadNewSuccess = false;
        const stepSeen = new Set();

        for (const call of calls) {
          if (state.abortCtrl && state.abortCtrl.signal.aborted) {
            throw Object.assign(new Error("Aborted"), { name: "AbortError" });
          }
          const callKey = `${call.name}:${JSON.stringify(call.args || {})}`;
          if (seenToolKeys.has(callKey) || stepSeen.has(callKey)) {
            responses.push(`<tool_response>\n${JSON.stringify({
              name: call.name,
              ok: false,
              result: { error: "Already called with identical arguments in this turn. Do NOT retry the same call; use another URL/query or write your final answer now." },
            })}\n</tool_response>`);
            continue;
          }
          seenToolKeys.add(callKey);
          stepSeen.add(callKey);

          const meta = toolMeta(call.name, call.args);
          const entry = {
            name: call.name,
            args: call.args,
            kind: meta.kind,
            verb: meta.verb,
            target: meta.target,
            live: meta.live,
            status: "running",
            result: null,
          };
          assistantMsg.tools.push(entry);
          renderApp();
          scrollChatBottom();

          const resObj = await runBrowserTool(call.name, call.args, state.abortCtrl.signal);
          entry.status = resObj.ok ? "ok" : "err";
          entry.result = resObj.ok ? resObj.data : { error: resObj.error };
          if (resObj.ok) stepHadNewSuccess = true;
          renderApp();
          scrollChatBottom();

          responses.push(`<tool_response>\n${JSON.stringify({ name: call.name, ok: resObj.ok, result: entry.result })}\n</tool_response>`);
        }

        consecFailSteps = stepHadNewSuccess ? 0 : (consecFailSteps + 1);
        const turnAssistant = { role: "assistant", content: stepRaw };
        const mustFinish = (step >= MAX_TOOL_STEPS - 1) || (consecFailSteps >= 2);
        const toolPayload = mustFinish
          ? `${responses.join("\n")}\n\nNow write your complete final answer for the user based on the tool results above. Do NOT emit any more <tool_call> tags.`
          : responses.join("\n");
        const turnTool = { role: "user", content: toolPayload };
        loopMessages.push(turnAssistant, turnTool);
        assistantMsg.toolHistory.push(turnAssistant, turnTool);
        if (mustFinish) allowTools = false;
      }
    } catch (err) {
      if (err.name === "AbortError") {
        if (state.stopReason === "steer") {
          if (assistantMsg.content.trim() || assistantMsg.tools.length > 0) {
            assistantMsg.interrupted = true;
          } else if (state.messages[state.messages.length - 1] === assistantMsg) {
            state.messages.pop();
          }
        } else {
          if (assistantMsg.content.trim() || assistantMsg.tools.length > 0) {
            assistantMsg.interrupted = true;
          } else {
            assistantMsg.stopped = true;
          }
        }
      } else {
        assistantMsg.error = err.message;
      }
    } finally {
      assistantMsg.streaming = false;
      state.streaming = false;
      state.abortCtrl = null;
      syncActiveChat();
      const reason = state.stopReason;
      state.stopReason = null;
      const steerText = state.pendingSteer;
      state.pendingSteer = null;

      if (steerText) {
        renderApp();
        scrollChatBottom();
        queueMicrotask(() => sendChat(steerText));
      } else if (reason !== "user" && !assistantMsg.error && state.queue.length > 0) {
        const nextItem = state.queue.shift();
        renderApp();
        scrollChatBottom();
        queueMicrotask(() => sendChat(nextItem.text));
      } else {
        renderApp();
        Inertia.reload(["telemetry", "models"], true);
      }
    }
  }

  function stopChat() {
    state.stopReason = "user";
    state.pendingSteer = null;
    if (state.abortCtrl) state.abortCtrl.abort();
  }

  function isNearBottom(el, threshold = 90) {
    if (!el) return true;
    return (el.scrollHeight - el.scrollTop - el.clientHeight) <= threshold;
  }

  function scrollChatBottom() {
    const el = document.getElementById("chat-scroll");
    if (el) el.scrollTop = el.scrollHeight;
  }

  function updateStreamingMessage(msg) {
    const bodyEl = document.getElementById("streaming-msg-body");
    if (!bodyEl) return;
    const scrollEl = document.getElementById("chat-scroll");
    const stick = isNearBottom(scrollEl);
    const html = renderMarkdown(msg.content, msg._thinkOpen) + '<span class="cursor-blink"></span>';

    // Update Thinking block in-place so high-speed streaming never destroys <summary> mid-click.
    const existingDetails = bodyEl.querySelector(":scope > details.think-block");
    if (existingDetails) {
      const tmp = document.createElement("div");
      tmp.innerHTML = html;
      const newDetails = tmp.querySelector(":scope > details.think-block");
      if (newDetails) {
        const oldBody = existingDetails.querySelector(".think-body");
        const newBody = newDetails.querySelector(".think-body");
        if (oldBody && newBody && oldBody.textContent !== newBody.textContent) {
          oldBody.textContent = newBody.textContent;
        }
        const oldLbl = existingDetails.querySelector(".think-trigger > span:first-child");
        const newLbl = newDetails.querySelector(".think-trigger > span:first-child");
        if (oldLbl && newLbl && oldLbl.className !== newLbl.className) {
          oldLbl.className = newLbl.className;
        }
        const nowClosed = !(newLbl && newLbl.classList.contains("shimmer-label"));
        if (typeof msg._thinkOpen !== "boolean" && nowClosed && !msg._thinkAutoClosed) {
          msg._thinkAutoClosed = true;
          existingDetails.open = false;
        }
        newDetails.remove();
        let restEl = bodyEl.querySelector(":scope > .stream-rest");
        if (!restEl) {
          restEl = document.createElement("div");
          restEl.className = "stream-rest";
          while (existingDetails.nextSibling) existingDetails.nextSibling.remove();
          bodyEl.appendChild(restEl);
        }
        restEl.innerHTML = tmp.innerHTML;
        if (stick) scrollChatBottom();
        return;
      }
    }

    bodyEl.innerHTML = html;
    const det = bodyEl.querySelector(":scope > details.think-block");
    if (det && !det.dataset.boundThink) {
      det.dataset.boundThink = "1";
      det.addEventListener("click", (e) => {
        if (e.target && e.target.closest("summary.think-trigger")) {
          msg._thinkOpen = !det.open;
        }
      });
    }
    if (stick) scrollChatBottom();
  }

  // =========================================================================
  // 5. Icons & View Renderers
  // =========================================================================
  const ICONS = {
    chat: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    console: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><polyline points="4 17 10 11 4 5"/><line x1="12" y1="19" x2="20" y2="19"/></svg>',
    requests: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><line x1="3" y1="6" x2="3.01" y2="6"/><line x1="3" y1="12" x2="3.01" y2="12"/><line x1="3" y1="18" x2="3.01" y2="18"/></svg>',
    plus: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><line x1="12" y1="5" x2="12" y2="19"/><line x1="5" y1="12" x2="19" y2="12"/></svg>',
    sun: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>',
    moon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>',
    send: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="19" x2="12" y2="5"/><polyline points="5 12 12 5 19 12"/></svg>',
    stop: '<svg viewBox="0 0 24 24" fill="currentColor"><rect x="6" y="6" width="12" height="12" rx="2"/></svg>',
    sliders: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>',
    chev: '<svg viewBox="0 0 16 16" fill="none"><path d="M4.5 6.5L8 10l3.5-3.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>',
    copy: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>',
    check: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>',
    sidebar: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><line x1="9" y1="4" x2="9" y2="20"/></svg>',
    sidebarRight: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="16" rx="2"/><line x1="15" y1="4" x2="15" y2="20"/></svg>',
    globe: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M3 12h18"/><path d="M12 3a13 13 0 0 1 3.5 9 13 13 0 0 1-3.5 9 13 13 0 0 1-3.5-9A13 13 0 0 1 12 3z"/></svg>',
    arrowLeft: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="19" y1="12" x2="5" y2="12"/><polyline points="12 19 5 12 12 5"/></svg>',
    arrowRight: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="5" y1="12" x2="19" y2="12"/><polyline points="12 5 19 12 12 19"/></svg>',
    reload: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-2.64-6.36"/><polyline points="21 3 21 9 15 9"/></svg>',
    inspect: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M4 11V6a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v5"/><path d="M4 15v3a2 2 0 0 0 2 2h4"/><path d="m13 13 7 3-3 1-1 3-3-7z"/></svg>',
    more: '<svg viewBox="0 0 24 24" fill="currentColor"><circle cx="5" cy="12" r="1.7"/><circle cx="12" cy="12" r="1.7"/><circle cx="19" cy="12" r="1.7"/></svg>',
    closeSm: '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"><line x1="4" y1="4" x2="12" y2="12"/><line x1="12" y1="4" x2="4" y2="12"/></svg>',
    fork: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="18" r="2.2"/><circle cx="6" cy="6" r="2.2"/><circle cx="18" cy="6" r="2.2"/><path d="M18 8.2v1.6a3 3 0 0 1-3 3H9a3 3 0 0 1-3-3V8.2"/><path d="M12 12.8v3"/></svg>',
    undo: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 14 4 9 9 4"/><path d="M20 20v-7a4 4 0 0 0-4-4H4"/></svg>',
  };

  function formatMsgTime(ts) {
    if (!ts) return "";
    try {
      const d = new Date(ts);
      const now = new Date();
      const sameDay = d.getFullYear() === now.getFullYear() && d.getMonth() === now.getMonth() && d.getDate() === now.getDate();
      const t = d.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
      if (sameDay) return `Today, ${t}`;
      return `${d.toLocaleDateString([], { month: "short", day: "numeric" })}, ${t}`;
    } catch {
      return "";
    }
  }

  function loadBrowserRecent() {
    try {
      const arr = JSON.parse(localStorage.getItem("lg-browser-recent") || "[]");
      if (Array.isArray(arr) && arr.length > 0) return arr;
    } catch {}
    return [
      { title: "Brave Search", url: "https://search.brave.com/" },
      { title: "GitHub", url: "https://github.com/" },
      { title: "Hacker News", url: "https://news.ycombinator.com/" },
      { title: "Wikipedia", url: "https://en.wikipedia.org/" },
    ];
  }

  function recordBrowserRecent(url, title) {
    if (!url || !/^https?:\/\//i.test(url)) return;
    try {
      const prev = JSON.parse(localStorage.getItem("lg-browser-recent") || "[]");
      const list = Array.isArray(prev) ? prev.filter((x) => x && x.url !== url) : [];
      list.unshift({ title: String(title || url).slice(0, 80), url });
      localStorage.setItem("lg-browser-recent", JSON.stringify(list.slice(0, 12)));
    } catch {}
  }

  function formatShortUrl(u) {
    return String(u || "").replace(/^https?:\/\/(www\.)?/i, "").replace(/\/$/, "");
  }

  function resetBrowserNewTab(focusInput = true) {
    const bp = state.browserPane;
    bp.mode = "empty";
    bp.url = "";
    bp.proxyUrl = "";
    bp.input = "";
    bp.title = "";
    bp.text = "";
    bp.elements = [];
    bp.inspected = null;
    bp.error = "";
    bp.moreOpen = false;
    bp.loading = false;
    const f = document.getElementById("bp-iframe");
    if (f) { try { f.src = "about:blank"; } catch {} }
    state.browserOpen = true;
    state.ctxOpen = true;
    state.drawerTab = "browser";
    renderApp();
    if (focusInput) {
      const inp = document.getElementById("bp-url-input");
      if (inp) inp.focus();
    }
  }

  function renderRailHwInner() {
    const tel = getTelemetry();
    const hw = state.page.props.hardware || {};
    const vramUsed = Number(tel.vram_used_mib || 0) / 1024;
    const vramTotal = Math.max(Number(tel.vram_total_mib || 16303) / 1024, 1);
    const vramPct = Math.min(100, (vramUsed / vramTotal) * 100);
    const ramUsed = Number(tel.ram_used_gb || 0);
    const ramTotal = Math.max(Number(tel.ram_total_gb || 60), 1);
    const ramPct = Math.min(100, (ramUsed / ramTotal) * 100);
    const gpuName = String(hw.gpu || tel.gpu_name || "GPU").replace(/^NVIDIA GeForce\s+/i, "");
    const pcieW = Number(tel.pcie_width_max || tel.pcie_width_cur || 0);
    const pcieGMax = Number(tel.pcie_gen_max || tel.pcie_gen_cur || 0);
    const pcieGCur = Number(tel.pcie_gen_cur || 0);
    const pcieStr = pcieW > 0 ? `Gen ${pcieGMax} x${pcieW}` : "";
    const pcieTip = pcieW > 0
      ? `Slot capability: PCIe Gen ${pcieGMax} x${pcieW} · Active link: Gen ${pcieGCur} x${Number(tel.pcie_width_cur || pcieW)} (drops to Gen 1/2 when idle via PCIe power saving)`
      : "";
    const pwrStr = `${fmtNum(tel.gpu_power_w, 0)}${Number(tel.gpu_power_limit_w || 0) > 0 ? `/${fmtNum(tel.gpu_power_limit_w, 0)}` : ""}W`;
    const clkStr = Number(tel.gpu_clock_mhz || 0) > 0 ? `${Number(tel.gpu_clock_mhz)} MHz` : "—";

    return `
      <div class="hw-head">
        <span class="hw-gpu-name">${esc(gpuName)}</span>
        <span class="hw-pcie" title="${esc(pcieTip)}">${esc(pcieStr)}</span>
      </div>
      <div class="meter">
        <div class="meter-row"><span>VRAM</span><span>${vramUsed.toFixed(1)} / ${vramTotal.toFixed(1)} GB</span></div>
        <div class="meter-track"><div class="meter-fill ${tel.loaded_model ? "active" : ""}" style="width:${vramPct.toFixed(1)}%"></div></div>
      </div>
      <div class="meter">
        <div class="meter-row"><span>RAM</span><span>${ramUsed.toFixed(1)} / ${ramTotal.toFixed(0)} GB</span></div>
        <div class="meter-track"><div class="meter-fill" style="width:${ramPct.toFixed(1)}%"></div></div>
      </div>
      <div class="hw-mini-grid">
        <span>${esc(pwrStr)}</span>
        <span>${esc(clkStr)}</span>
        <span>${Number(tel.gpu_temp_c || 0)}°C</span>
      </div>`;
  }

  function renderRail() {
    const tel = getTelemetry();
    const comp = state.page.component;
    const reqCount = Number(tel.total_requests || 0);
    return `
      <aside class="rail">
        <div class="rail-top">
          <a href="/chat" class="brand" data-inertia-link>
            <img src="/assets/logo.png" alt="llama.goose" class="brand-mark">
            <span class="brand-name">llama.goose</span>
          </a>
          <button type="button" class="btn ghost icon" id="new-chat-btn" title="New thread">${ICONS.plus}</button>
        </div>

        <nav class="rail-nav" aria-label="Workspace">
          <a href="/chat" class="rail-link ${comp === "Chat" ? "active" : ""}" data-inertia-link>
            <span class="rail-link-l">${ICONS.chat}<span>Chat</span></span>
            ${state.chats.length > 0 ? `<span class="rail-count">${state.chats.length}</span>` : ""}
          </a>
          ${state.chats.length > 0 ? `
          <div class="rail-chats" aria-label="Saved chats">
            ${state.chats.map((c) => `
              <div class="rail-chat-item ${comp === "Chat" && state.activeChatId === c.id ? "active" : ""}">
                <button type="button" class="rail-chat-btn" data-open-chat="${esc(c.id)}" title="${esc(c.title)}">${esc(c.title)}</button>
                <button type="button" class="rail-chat-del ${state.confirmDeleteChatId === c.id ? "armed" : ""}" data-del-chat="${esc(c.id)}" title="${state.confirmDeleteChatId === c.id ? "Click again to confirm delete" : "Click twice to delete chat"}">${state.confirmDeleteChatId === c.id ? "✓" : "×"}</button>
              </div>`).join("")}
          </div>` : ""}
          <a href="/console" class="rail-link ${comp === "Console" ? "active" : ""}" data-inertia-link>
            <span class="rail-link-l">${ICONS.console}<span>Console</span></span>
          </a>
          <a href="/requests" class="rail-link ${comp === "Requests" ? "active" : ""}" data-inertia-link>
            <span class="rail-link-l">${ICONS.requests}<span>Requests</span></span>
            ${reqCount > 0 ? `<span class="rail-count">${reqCount}</span>` : ""}
          </a>
        </nav>

        <div class="rail-hw" id="rail-hw">
          ${renderRailHwInner()}
        </div>

        <div class="rail-foot">
          <button type="button" class="theme-toggle" id="theme-toggle-btn" title="Toggle theme">
            ${state.theme === "dark" ? ICONS.sun : ICONS.moon}
            <span>${state.theme === "dark" ? "Light" : "Dark"}</span>
          </button>
          ${tel.loaded_model ? '<button type="button" class="btn sm danger" data-unload-btn>Unload</button>' : '<span class="mono" style="font-size:11px;color:var(--fg-faint)">Idle</span>'}
        </div>
        <div class="resize-handle" id="rail-resize-handle" role="separator" aria-orientation="vertical" aria-label="Resize sidebar" title="Drag to resize · Double-click to reset"></div>
      </aside>`;
  }

  function renderModelPicker(dir) {
    const tel = getTelemetry();
    const models = getModels();
    const loaded = tel.loaded_model;
    const loading = tel.loading_model;
    const sel = currentModelObj();
    const label = loading ? `Loading ${loading}` : (sel ? sel.name : (loaded || "Select model"));
    const pip = loading
      ? '<span class="live-pip loading"></span>'
      : (loaded ? '<span class="live-pip"></span>' : "");

    const loadRecentModelIds = () => {
      try {
        const arr = JSON.parse(localStorage.getItem("lg-recent-models") || "[]");
        return Array.isArray(arr) ? arr : [];
      } catch { return []; }
    };
    const renderModelRow = (m) => {
      const isSel = m.id === state.selectedModel;
      const meta = [m.quant, m.drafter && m.drafter !== "None" ? m.drafter : "", fmtCtx(m.context)].filter(Boolean).join(" · ");
      return `
        <button type="button" class="pop-item ${isSel ? "selected" : ""} ${m.loaded ? "loaded" : ""}" data-pick-model="${esc(m.id)}" ${m.available ? "" : "disabled"}>
          <span class="pop-item-inline">
            <span class="pop-item-title">${esc(m.name)}</span>
            <span class="pop-item-sub">${esc(meta)}</span>
          </span>
          ${m.loaded ? '<span class="pop-live-tag">Loaded</span>' : (m.loading ? '<span class="pop-live-tag warn">Loading</span>' : "")}
        </button>`;
    };

    const q = String(state.modelFilter || "").trim().toLowerCase();
    const filtered = q
      ? models.filter((m) => `${m.name} ${m.id} ${m.quant} ${m.drafter}`.toLowerCase().includes(q))
      : models;
    let listHtml = "";
    if (q) {
      listHtml = filtered.length > 0
        ? filtered.map(renderModelRow).join("")
        : '<div class="pop-empty">No matching models</div>';
    } else {
      const recentIds = loadRecentModelIds();
      const recentModels = recentIds.map((id) => models.find((m) => m.id === id)).filter(Boolean).slice(0, 3);
      const basaltModels = models.filter((m) => /basalt|nvfp4/i.test(String(m.quant || "")));
      const ggufModels = models.filter((m) => !/basalt|nvfp4/i.test(String(m.quant || "")));
      const sections = [];
      if (recentModels.length > 0) {
        sections.push(`<div class="pop-sec-lbl">Recent</div>${recentModels.map(renderModelRow).join("")}`);
      }
      if (basaltModels.length > 0) {
        sections.push(`<div class="pop-sec-lbl">Basalt · NVFP4</div>${basaltModels.map(renderModelRow).join("")}`);
      }
      if (ggufModels.length > 0) {
        sections.push(`<div class="pop-sec-lbl">GGUF</div>${ggufModels.map(renderModelRow).join("")}`);
      }
      listHtml = sections.join("");
    }

    const supportsThink = modelSupportsThinking(sel);
    const curThink = supportsThink ? getThinkingLevel(sel.id) : "";
    const thinkRowHtml = supportsThink ? `
        <div class="pop-think-bar">
          ${["Off", "Low", "Medium", "High"].map((lvl) => `
            <button type="button" class="pop-foot-btn ${curThink === lvl ? "active" : ""}" data-think-level="${lvl}">${lvl}</button>`).join("")}
        </div>` : "";

    const isSelLoaded = Boolean(sel && (sel.loaded || (loaded && loaded === sel.id)));
    const popFootHtml = isSelLoaded
      ? `<button type="button" class="pop-foot-btn danger" id="pop-unload-btn">Unload</button>`
      : (loaded
        ? `<button type="button" class="pop-foot-btn" id="pop-preload-btn" ${sel && !loading ? "" : "disabled"}>Load</button>
           <button type="button" class="pop-foot-btn danger" id="pop-unload-btn">Unload</button>`
        : `<button type="button" class="pop-foot-btn" id="pop-preload-btn" ${sel && !loading ? "" : "disabled"}>Load</button>`);

    const popHtml = state.popoverOpen ? `
      <div class="popover ${dir}" id="model-popover">
        <div class="pop-search-wrap">
          <input type="text" class="pop-search" id="pop-model-search" placeholder="Search models" value="${esc(state.modelFilter || "")}" autocomplete="off">
        </div>
        <div class="pop-list" id="pop-model-list">
          ${listHtml}
        </div>
        ${thinkRowHtml}
        <div class="pop-foot">
          ${popFootHtml}
        </div>
        <div class="pop-detail-card" id="model-detail-card" hidden></div>
      </div>` : "";

    return `
      <div class="model-wrap">
        <button type="button" class="model-trigger" id="model-picker-btn">
          ${pip}
          <span class="model-trigger-name">${esc(label)}</span>
          ${curThink ? `<span class="model-trigger-lvl">${esc(curThink)}</span>` : ""}
          ${ICONS.chev}
        </button>
        ${popHtml}
      </div>`;
  }

  function renderContextRing() {
    const sel = currentModelObj();
    const ctxMax = Math.max(Number((sel && sel.context) || 32768), 1);
    let used = 0;
    for (let i = state.messages.length - 1; i >= 0; i--) {
      const m = state.messages[i];
      if (m.role === "assistant" && m.metrics && m.metrics.usage) {
        used = Number(m.metrics.usage.prompt_tokens || 0) + Number(m.metrics.usage.completion_tokens || 0);
        break;
      }
    }
    const pct = Math.min(100, (used / ctxMax) * 100);
    const r = 6;
    const circ = 2 * Math.PI * r;
    const offset = circ * (1 - pct / 100);
    const cls = pct >= 85 ? "high" : (pct >= 65 ? "warn" : "");
    const tip = `${used.toLocaleString()} / ${ctxMax.toLocaleString()} context tokens (${pct.toFixed(1)}%) — click to inspect`;
    return `
      <button type="button" class="ctx-meter ${state.ctxOpen ? "active" : ""}" id="ctx-meter-btn" title="${esc(tip)}">
        <svg class="ctx-ring" viewBox="0 0 16 16" aria-hidden="true">
          <circle class="ctx-ring-track" cx="8" cy="8" r="${r}" stroke-width="1.6"/>
          <circle class="ctx-ring-fill ${cls}" cx="8" cy="8" r="${r}" stroke-width="1.6" stroke-dasharray="${circ.toFixed(2)}" stroke-dashoffset="${offset.toFixed(2)}"/>
        </svg>
        <span>${fmtCompactTok(used)}</span>
      </button>`;
  }

  async function browserPaneNavigate(rawInput) {
    const bp = state.browserPane;
    const q = String(rawInput || "").trim();
    if (!q) return;
    bp.input = q;
    bp.inspected = null;
    bp.lastClick = null;

    const isUrl = /^https?:\/\//i.test(q) || (/^[a-z0-9.-]+\.[a-z]{2,}(\/|$)/i.test(q) && !/\s/.test(q));
    const targetUrl = isUrl
      ? (/^https?:\/\//i.test(q) ? q : `https://${q}`)
      : `https://search.brave.com/search?q=${encodeURIComponent(q)}`;

    await browserApiCall("navigate", { url: targetUrl, width: bp.viewport.width || 1024, height: bp.viewport.height || 768 }, undefined, true);
  }

  function renderContextDrawer() {
    if (!state.ctxOpen) return "";
    const sel = currentModelObj();
    const ctxMax = Math.max(Number((sel && sel.context) || 32768), 1);
    const estTok = (s) => Math.ceil(String(s || "").length / 4);

    let sysTok = estTok(state.systemPrompt.trim());
    let toolPromptTok = state.browserToolEnabled ? estTok(buildBrowseToolPrompt()) : 0;
    let userTok = 0;
    let asstTok = 0;
    let toolResTok = 0;
    let thinkTok = 0;
    const turns = [];

    for (const m of state.messages) {
      if (m.role === "user") {
        userTok += estTok(m.content);
      } else if (m.role === "assistant") {
        const raw = String(m.content || "");
        const tm = raw.match(/<think>([\s\S]*?)(<\/think>|$)/);
        if (tm) thinkTok += estTok(tm[1]);
        asstTok += estTok(stripToolCallsForDisplay(raw).replace(/<think>[\s\S]*?(<\/think>|$)/, ""));
        if (Array.isArray(m.toolHistory)) {
          for (const h of m.toolHistory) toolResTok += estTok(h.content);
        }
        if (m.metrics && m.metrics.usage) {
          turns.push({
            inTok: Number(m.metrics.usage.prompt_tokens || 0),
            outTok: Number(m.metrics.usage.completion_tokens || 0),
          });
        }
      }
    }

    const lastTurn = turns.length > 0 ? turns[turns.length - 1] : null;
    const actualUsed = lastTurn ? (lastTurn.inTok + lastTurn.outTok) : (sysTok + toolPromptTok + userTok + asstTok + toolResTok);
    const pct = Math.min(100, (actualUsed / ctxMax) * 100);
    const r = 6;
    const circ = 2 * Math.PI * r;
    const offset = circ * (1 - pct / 100);
    const cls = pct >= 85 ? "high" : (pct >= 65 ? "warn" : "");

    const maxBar = Math.max(1, ...turns.map((t) => t.inTok + t.outTok));
    const barsHtml = turns.length === 0
      ? '<div style="font-size:12px;color:var(--fg-faint);padding:12px 0">Send a message to see per-turn token growth.</div>'
      : `
        <div class="ctx-bars">
          ${turns.map((t, idx) => {
            const total = t.inTok + t.outTok;
            const inH = Math.max(2, Math.round((t.inTok / maxBar) * 46));
            const outH = Math.max(2, Math.round((t.outTok / maxBar) * 46));
            return `<div class="ctx-bar-col" title="Turn #${idx + 1}: ${t.inTok} in, ${t.outTok} out (${total} total)"><div class="ctx-bar-out" style="height:${outH}px"></div><div class="ctx-bar-in" style="height:${inH}px"></div></div>`;
          }).join("")}
        </div>
        <div class="ctx-bar-axis">
          <span>#1 · ${fmtCompactTok(turns[0].inTok + turns[0].outTok)}</span>
          <span>peak ${fmtCompactTok(maxBar)}</span>
          <span>#${turns.length} · ${fmtCompactTok(lastTurn.inTok + lastTurn.outTok)}</span>
        </div>`;

    const bp = state.browserPane;
    let paneTop = "";
    let footHtml = "";
    let showIframe = false;

    const contextBodyHtml = `
      <div class="ctx-drawer-body">
        <div class="ctx-summary-row">
          <span class="ctx-summary-pct">${pct.toFixed(1)}%</span>
          <span>·</span>
          <span>${fmtCompactTok(actualUsed)} / ${fmtCompactTok(ctxMax)}</span>
          ${sel ? `<span>· ${esc(sel.id)}</span>` : ""}
        </div>
        <div>
          <div class="ctx-sec-h"><span>Added over time</span><span class="mono">${turns.length} ${turns.length === 1 ? "turn" : "turns"}</span></div>
          ${barsHtml}
        </div>
        <div>
          <div class="ctx-sec-h"><span>Session breakdown (est.)</span><span class="mono">${fmtCompactTok(sysTok + toolPromptTok + userTok + asstTok + toolResTok + thinkTok)}</span></div>
          <div class="ctx-rows">
            <div class="ctx-row"><span class="ctx-row-k">System prompt</span><span class="ctx-row-v">${fmtCompactTok(sysTok)}</span></div>
            ${toolPromptTok > 0 ? `<div class="ctx-row"><span class="ctx-row-k">Browse tool schema</span><span class="ctx-row-v">${fmtCompactTok(toolPromptTok)}</span></div>` : ""}
            <div class="ctx-row"><span class="ctx-row-k">User messages</span><span class="ctx-row-v">${fmtCompactTok(userTok)}</span></div>
            <div class="ctx-row"><span class="ctx-row-k">Assistant replies</span><span class="ctx-row-v">${fmtCompactTok(asstTok)}</span></div>
            ${toolResTok > 0 ? `<div class="ctx-row"><span class="ctx-row-k">Tool calls & results</span><span class="ctx-row-v">${fmtCompactTok(toolResTok)}</span></div>` : ""}
            ${thinkTok > 0 ? `<div class="ctx-row"><span class="ctx-row-k">Thinking</span><span class="ctx-row-v">${fmtCompactTok(thinkTok)}</span></div>` : ""}
          </div>
        </div>
      </div>`;

    if (state.browserOpen) {
      let contentHtml = "";
      if (bp.mode === "error" && !bp.proxyUrl) {
        contentHtml = `<div class="bp-body"><div class="chip err">${esc(bp.error || "Failed to load")}</div></div>`;
      } else if (bp.mode === "page" && bp.viewMode === "visual" && bp.proxyUrl) {
        showIframe = true;
        if (bp.error) contentHtml = `<div style="padding:8px 8px 0"><div class="chip err">${esc(bp.error)}</div></div>`;
      } else if (bp.mode === "page") {
        contentHtml = `<div class="bp-body">
          <div style="min-width:0">
            <div class="bp-title">${esc(bp.title)}</div>
            <div class="bp-meta">${esc(bp.url)}</div>
          </div>
          <div class="bp-text">${esc((bp.text || "").slice(0, 8000))}</div>
          ${Array.isArray(bp.elements) && bp.elements.length > 0 ? `<div class="bp-links"><div class="tool-detail-lbl">Interactive Elements</div>${bp.elements.slice(0, 16).map((el) => `
            <button type="button" class="bp-link" data-bp-click-sel="${esc(el.selector)}">
              <span class="bp-link-t">&lt;${esc(el.tag)}&gt; ${esc(el.text || el.selector)}</span>
              <span class="bp-link-u">${esc(el.href || el.selector)}</span>
            </button>`).join("")}</div>` : ""}
        </div>`;
      } else if (bp.loading) {
        contentHtml = '<div class="bp-body"><div class="live-activity-row"><span class="shimmer-label">Loading page...</span></div></div>';
      } else {
        const recents = loadBrowserRecent();
        contentHtml = `<div class="bp-body bp-newtab">
          <div class="bp-recent-head">Recent</div>
          <div class="bp-recent-list">
            ${recents.map((r) => `
              <button type="button" class="bp-recent-item" data-bp-open-url="${esc(r.url)}" title="${esc(r.url)}">
                <span class="bp-recent-ico">${ICONS.globe}</span>
                <span class="bp-recent-title">${esc(r.title)}</span>
                <span class="bp-recent-sep">-</span>
                <span class="bp-recent-url">${esc(formatShortUrl(r.url))}</span>
              </button>`).join("")}
          </div>
        </div>`;
      }
      const hasPage = bp.mode === "page";
      paneTop = `
        <div class="bp-bar">
          <button type="button" class="bp-icon-btn" id="bp-back-btn" ${bp.canBack ? "" : "disabled"} title="Back">${ICONS.arrowLeft}</button>
          <button type="button" class="bp-icon-btn" id="bp-fwd-btn" ${bp.canForward ? "" : "disabled"} title="Forward">${ICONS.arrowRight}</button>
          <button type="button" class="bp-icon-btn" id="bp-reload-btn" ${hasPage ? "" : "disabled"} title="Reload">${ICONS.reload}</button>
          <div class="bp-url-wrap">
            <span class="bp-url-ico">${ICONS.globe}</span>
            <input type="text" class="bp-url" id="bp-url-input" placeholder="Search or enter address" value="${esc(bp.input)}">
          </div>
          <button type="button" class="bp-icon-btn ${bp.inspectMode ? "active" : ""}" id="bp-inspect-toggle" ${hasPage ? "" : "disabled"} title="Inspect element">${ICONS.inspect}</button>
          <div class="bp-more-wrap">
            <button type="button" class="bp-icon-btn ${bp.moreOpen ? "active" : ""}" id="bp-more-btn" title="More browser actions">${ICONS.more}</button>
            ${bp.moreOpen ? `
              <div class="bp-more-menu" id="bp-more-menu">
                <button type="button" class="bp-more-item" id="bp-view-toggle" ${hasPage ? "" : "disabled"}>${bp.viewMode === "text" ? "Visual page view" : "Reader text view"}</button>
                <button type="button" class="bp-more-item" id="bp-attach-btn" ${hasPage ? "" : "disabled"}>Ask AI about page</button>
                ${hasPage && bp.url ? `<a class="bp-more-item" href="${esc(bp.url)}" target="_blank" rel="noopener noreferrer">Open in browser tab ↗</a>` : ""}
              </div>` : ""}
          </div>
        </div>
        ${contentHtml}`;
    } else {
      paneTop = contextBodyHtml;
    }

    const tabTitle = bp.mode === "page" && (bp.title || bp.url) ? String(bp.title || formatShortUrl(bp.url)).slice(0, 22) : "New tab";
    const mkCtxTab = (active) => `
      <div class="ctx-tab ${active ? "active" : ""}" data-drawer-tab="context" data-drag-pane="context" role="button" tabindex="0" title="Drag tab to reposition Context">
        <svg class="ctx-ring" viewBox="0 0 16 16" aria-hidden="true">
          <circle class="ctx-ring-track" cx="8" cy="8" r="${r}" stroke-width="1.6"/>
          <circle class="ctx-ring-fill ${cls}" cx="8" cy="8" r="${r}" stroke-width="1.6" stroke-dasharray="${circ.toFixed(2)}" stroke-dashoffset="${offset.toFixed(2)}"/>
        </svg>
        <span>Context</span>
        <button type="button" class="ctx-tab-x" data-close-pane="context" title="Close Context">${ICONS.closeSm}</button>
      </div>`;
    const mkBrowserTab = (active) => {
      const tabs = state.browserTabs || [state.browserPane];
      const curIdx = Math.max(0, Math.min(state.activeBrowserTabIdx || 0, tabs.length - 1));
      const tabsHtml = tabs.map((tb, ti) => {
        const lbl = tb.mode === "page" && (tb.title || tb.url) ? String(tb.title || formatShortUrl(tb.url)).slice(0, 22) : "New tab";
        const isAct = active && ti === curIdx;
        return `
          <div class="ctx-tab ${isAct ? "active" : ""}" data-drawer-tab="browser" data-browser-tab-idx="${ti}" data-drag-pane="browser" role="button" tabindex="0" title="Drag tab to reposition Browser">
            ${ICONS.globe}
            <span class="ctx-tab-lbl">${esc(lbl)}</span>
            <button type="button" class="ctx-tab-x" data-close-btab="${ti}" title="Close tab">${ICONS.closeSm}</button>
          </div>`;
      }).join("");
      return `${tabsHtml}<button type="button" class="bp-icon-btn sm" id="bp-new-tab-btn" title="New browser tab">${ICONS.plus}</button>`;
    };

    const cSlot = state.contextOpen ? state.contextDock : null;
    const bSlot = state.browserOpen ? (state.browserDock === "right-split" ? "right" : state.browserDock) : null;
    const slots = { top: null, left: null, right: null, bottom: null };

    for (const slot of ["top", "left", "right", "bottom"]) {
      const hasC = cSlot === slot;
      const hasB = bSlot === slot;
      if (!hasC && !hasB) continue;
      if (hasC && hasB && slot === "right" && state.browserDock === "right-split") {
        const topHtml = `
          <div class="split-ctx-pane">
            <div class="ctx-drawer-head">
              <div class="ctx-drawer-tabs">${mkCtxTab(true)}</div>
              <button type="button" class="bp-icon-btn" data-close-dock="${slot}" title="Hide panel">${ICONS.sidebarRight}</button>
            </div>
            ${contextBodyHtml}
          </div>
          <div class="ctx-drawer-head split-browser-head">
            <div class="ctx-drawer-tabs">${mkBrowserTab(true)}</div>
          </div>
          ${paneTop}`;
        slots[slot] = { topHtml, footHtml };
      } else if (hasC && hasB) {
        const bActive = state.drawerTab === "browser";
        const head = `
          <div class="ctx-drawer-head">
            <div class="ctx-drawer-tabs">${mkCtxTab(!bActive)}${mkBrowserTab(bActive)}</div>
            <button type="button" class="bp-icon-btn" data-close-dock="${slot}" title="Hide panel">${ICONS.sidebarRight}</button>
          </div>`;
        slots[slot] = {
          topHtml: head + (bActive ? paneTop : contextBodyHtml),
          footHtml: bActive ? footHtml : "",
        };
      } else if (hasC) {
        const head = `
          <div class="ctx-drawer-head">
            <div class="ctx-drawer-tabs">${mkCtxTab(true)}</div>
            <button type="button" class="bp-icon-btn" data-close-dock="${slot}" title="Hide panel">${ICONS.sidebarRight}</button>
          </div>`;
        slots[slot] = { topHtml: head + contextBodyHtml, footHtml: "" };
      } else {
        const head = `
          <div class="ctx-drawer-head">
            <div class="ctx-drawer-tabs">${mkBrowserTab(true)}</div>
            <button type="button" class="bp-icon-btn" data-close-dock="${slot}" title="Hide panel">${ICONS.sidebarRight}</button>
          </div>`;
        slots[slot] = { topHtml: head + paneTop, footHtml };
      }
    }
    return slots;
  }

  function renderHeader() {
    const tel = getTelemetry();
    const comp = state.page.component;
    const sub = comp === "Console"
      ? (tel.loaded_model ? `Resident: ${tel.loaded_model}` : "Idle")
      : (comp === "Requests" ? `${Number(tel.total_requests || 0)} requests` : "");
    return `
      <header class="hdr">
        <div class="hdr-left">
          <button type="button" class="btn ghost icon" id="toggle-rail-btn" title="${state.railCollapsed ? "Show sidebar" : "Hide sidebar"}">${ICONS.sidebar}</button>
          <span class="hdr-crumb">llama.goose</span>
          <span class="hdr-sep">/</span>
          <span class="hdr-title">${esc(comp)}</span>
          ${sub ? `<span class="hdr-sub">${esc(sub)}</span>` : ""}
        </div>
        <div class="hdr-right">
          ${comp === "Chat"
            ? `${renderContextRing()}<button type="button" class="btn ghost icon" id="open-browser-pane-btn" title="Open Browser panel">${ICONS.globe}</button>`
            : renderModelPicker("down")}
        </div>
      </header>`;
  }

  function renderActivitySummary(tools) {
    let nSearch = 0;
    let nFetch = 0;
    let nBrowser = 0;
    for (const t of tools) {
      if (t.kind === "search") nSearch++;
      else if (t.kind === "fetch") nFetch++;
      else nBrowser++;
    }
    const parts = [];
    if (nSearch > 0) parts.push(`Searched <strong>${nSearch} ${nSearch === 1 ? "query" : "queries"}</strong>`);
    if (nFetch > 0) parts.push(`Fetched <strong>${nFetch} ${nFetch === 1 ? "page" : "pages"}</strong>`);
    if (nBrowser > 0) parts.push(`Ran <strong>${nBrowser} ${nBrowser === 1 ? "browser action" : "browser actions"}</strong>`);
    return parts.join('<span class="act-sep">·</span>');
  }

  function renderToolParts(tools, isStreaming) {
    if (!Array.isArray(tools) || tools.length === 0) return "";
    const running = tools.find((t) => t.status === "running");
    const hasErr = !running && tools.some((t) => t.status === "error");
    const leadIcon = running
      ? '<span class="act-lead run"></span>'
      : (hasErr
          ? '<span class="act-lead err">×</span>'
          : `<span class="act-lead ok">${ICONS.check}</span>`);
    const summaryHtml = running
      ? `<span class="shimmer-label">${esc(running.live || "Running tool...")}</span>`
      : renderActivitySummary(tools);
    return `
      <details class="activity-group"${isStreaming || running ? " open" : ""}>
        <summary class="activity-summary">
          ${leadIcon}
          <span>${summaryHtml}</span>
          <span class="act-tri">▾</span>
        </summary>
        <div class="activity-timeline">
          ${tools.map((t) => {
            const isRun = t.status === "running";
            const argStr = t.args && Object.keys(t.args).length > 0 ? safeSerialize(t.args, 1500) : "";
            const resStr = t.result != null ? safeSerialize(t.result, 2500) : "";
            return `
              <details class="act-step">
                <summary class="act-step-row">
                  <span class="act-verb ${isRun ? "shimmer-label" : ""}">${esc(t.verb || t.name)}</span>
                  <span class="act-target" title="${esc(t.target || "")}">${esc(t.target || "")}</span>
                  ${formatToolBadge(t)}
                  <span class="act-step-tri">▸</span>
                </summary>
                <div class="tool-detail">
                  ${argStr ? `<div class="tool-detail-lbl">Input</div><pre class="tool-pre">${esc(argStr)}</pre>` : ""}
                  ${resStr ? `<div class="tool-detail-lbl">Output</div><pre class="tool-pre">${esc(resStr)}</pre>` : ""}
                </div>
              </details>`;
          }).join("")}
        </div>
      </details>`;
  }

  function renderChatView() {
    const sel = currentModelObj();
    const tel = getTelemetry();

    const msgsHtml = state.messages.length === 0 ? `
      <div class="empty-state">
        <img src="/assets/logo.png" alt="llama.goose" class="empty-logo">
        <h1 class="empty-title">${sel ? esc(sel.name) : "llama.goose"}</h1>
        <div class="empty-meta">${sel ? `${esc(sel.quant)} / ${esc(sel.drafter)} / ${fmtCtx(sel.context)} ctx` : ""}${tel.loaded_model ? ` / resident` : ""}</div>
      </div>` : state.messages.map((m, idx) => {
        if (m.role === "user") {
          const tsLbl = m.ts ? formatMsgTime(m.ts) : "";
          const imgsHtml = Array.isArray(m.images) && m.images.length > 0
            ? `<div class="msg-user-imgs">${m.images.map((im) => `<img class="msg-user-img" src="${esc(typeof im === "string" ? im : (im.dataUrl || ""))}" alt="${esc((im && im.name) || "image")}">`).join("")}</div>`
            : "";
          return `
            <div class="msg user">
              <div class="msg-user-bubble">${imgsHtml}${m.content ? esc(m.content) : ""}</div>
              <div class="msg-user-actions">
                <button type="button" class="msg-act-btn" data-user-copy="${idx}" title="Copy">${ICONS.copy}</button>
                <button type="button" class="msg-act-btn" data-user-fork="${idx}" title="Fork chat" ${state.streaming ? "disabled" : ""}>${ICONS.fork}</button>
                <button type="button" class="msg-act-btn" data-user-undo="${idx}" title="Undo" ${state.streaming ? "disabled" : ""}>${ICONS.undo}</button>
                ${tsLbl ? `<span class="msg-user-ts">${esc(tsLbl)}</span>` : ""}
              </div>
            </div>`;
        }
        const t = m.metrics && m.metrics.timings ? m.metrics.timings : null;
        const u = m.metrics && m.metrics.usage ? m.metrics.usage : null;
        const wallStr = m.metrics && m.metrics.wallMs ? fmtWallMs(m.metrics.wallMs) : "";
        const inTok = u ? Number(u.prompt_tokens || 0) : 0;
        const outTok = u ? Number(u.completion_tokens || 0) : 0;

        const footParts = [];
        if (m.model) footParts.push(`<span>${esc(m.model)}</span>`);
        if (t && t.backend) footParts.push(`<span>${esc(t.backend)}</span>`);
        if (wallStr) footParts.push(`<span>${esc(wallStr)}</span>`);
        if (t && Number(t.predicted_per_second) > 0) footParts.push(`<span class="hi">${fmtNum(t.predicted_per_second, 1)} tok/s</span>`);
        if (t && Number(t.prompt_ms) > 0) footParts.push(`<span title="Time to first token (prompt prefill)">TTFT ${fmtWallMs(Number(t.prompt_ms))}</span>`);
        if (u) footParts.push(`<span title="${inTok} prompt tokens in, ${outTok} generated tokens out">${inTok} in, ${outTok} out</span>`);

        const footHtml = m.error
          ? `<div class="msg-foot always-show"><span class="chip err">${esc(m.error)}</span></div>`
          : (!m.streaming && (footParts.length > 0 || m.interrupted)
            ? `<div class="msg-foot">
                ${m.content && !m.stopped ? `<button type="button" class="msg-copy-btn" data-copy-msg="${idx}" title="Copy response">${ICONS.copy}</button>` : ""}
                ${m.interrupted ? '<span class="chip">Stopped</span>' : ""}
                ${footParts.join('<span class="msg-foot-sep">·</span>')}
              </div>`
            : "");

        const toolsHtml = renderToolParts(m.tools, m.streaming);
        const hasRunningTool = Array.isArray(m.tools) && m.tools.some((x) => x.status === "running");
        let bodyHtml;
        if (m.stopped && !m.content) {
          bodyHtml = '<span class="msg-stopped">Generation stopped.</span>';
        } else if (m.streaming && !m.content && !hasRunningTool) {
          const waitLabel = tel.loading_model ? `Loading ${esc(tel.loading_model)}...` : "Thinking...";
          bodyHtml = `<div class="live-activity-row"><span class="shimmer-label">${waitLabel}</span></div>`;
        } else {
          bodyHtml = `${renderMarkdown(m.content, m._thinkOpen)}${m.streaming && !hasRunningTool ? '<span class="cursor-blink"></span>' : ""}`;
        }

        return `
          <div class="msg assistant">
            ${toolsHtml}
            <div class="msg-body" ${m.streaming ? 'id="streaming-msg-body"' : ""}>
              ${bodyHtml}
            </div>
            ${footHtml}
          </div>`;
      }).join("");

    const maxOutCap = sel && sel.output ? Number(sel.output) : 4096;
    const settingsHtml = state.settingsOpen ? `
      <div class="settings-drawer">
        <div class="settings-grid">
          <div>
            <div class="field-label"><span>System prompt</span><span>Multi-turn</span></div>
            <textarea class="sys-input" id="sys-prompt-input">${esc(state.systemPrompt)}</textarea>
          </div>
          <div>
            <div class="field-label"><span>Max tokens</span><span class="slider-val-badge" id="max-tok-val">${Number(Math.min(Number(state.maxTokens), maxOutCap))}</span></div>
            <div class="shadcn-slider" id="max-tok-slider" style="--pct:${(((Math.min(Number(state.maxTokens), maxOutCap) - 128) / Math.max(1, maxOutCap - 128)) * 100).toFixed(2)}%">
              <div class="shadcn-slider-track"><div class="shadcn-slider-fill"></div></div>
              <input type="range" class="shadcn-slider-input" id="max-tok-range" min="128" max="${maxOutCap}" step="128" value="${Math.min(Number(state.maxTokens), maxOutCap)}">
            </div>
            <div class="slider-presets">
              ${[512, 2048, 4096, maxOutCap].filter((v, i, a) => v <= maxOutCap && a.indexOf(v) === i).map((v) => `
                <button type="button" class="slider-preset-btn ${Math.min(Number(state.maxTokens), maxOutCap) === v ? "active" : ""}" data-max-tok-preset="${v}">${v >= 1024 ? `${Math.round(v / 1024)}k` : v}</button>`).join("")}
            </div>
          </div>
        </div>
        <label class="settings-opt" data-browser-tool-opt="1">
          <div class="settings-opt-info">
            <div class="settings-opt-title">
              <span>Browse &amp; browser tool</span>
              <span class="chip">Opt-in</span>
            </div>
            <div class="settings-opt-desc">Lets the model search the web, read public pages (via server-side /api/browse), and inspect or control this browser tab.</div>
          </div>
          <input type="checkbox" class="switch-input" id="browser-tool-toggle" ${state.browserToolEnabled ? "checked" : ""}>
        </label>
        ${state.browserToolEnabled ? `
        <label class="settings-opt" data-browser-tool-opt="1">
          <div class="settings-opt-info">
            <div class="settings-opt-title">
              <span>Allow JS eval in this tab</span>
              <span class="chip warn">Advanced</span>
            </div>
            <div class="settings-opt-desc">Permits browser_eval to run JavaScript expressions inside this running browser window.</div>
          </div>
          <input type="checkbox" class="switch-input" id="browser-eval-toggle" ${state.browserEvalEnabled ? "checked" : ""}>
        </label>` : ""}
      </div>` : "";

    const queueHtml = state.queue.length > 0 ? `
      <div class="queue-tray" id="queue-tray">
        <div class="queue-head">
          <div class="queue-head-l">
            <span>Queued (${state.queue.length})</span>
            ${!state.streaming ? '<span class="chip">Paused</span>' : ""}
          </div>
          <div class="queue-head-r">
            ${!state.streaming ? `<button type="button" class="queue-act steer" id="queue-resume-btn">Send next</button>` : ""}
            <button type="button" class="queue-act" id="queue-clear-btn">Clear</button>
          </div>
        </div>
        <div class="queue-list">
          ${state.queue.map((item, idx) => `
            <div class="queue-item" data-queue-id="${item.id}">
              <span class="queue-idx">${idx + 1}</span>
              <div class="queue-text" title="${esc(item.text)}">${esc(item.text)}</div>
              <div class="queue-actions">
                <button type="button" class="queue-act steer" data-queue-send="${item.id}" title="${state.streaming ? "Interrupt and send now" : "Send now"}">${state.streaming ? "Steer" : "Send"}</button>
                <button type="button" class="queue-act" data-queue-edit="${item.id}" title="Move back to input">Edit</button>
                <button type="button" class="queue-act del" data-queue-del="${item.id}" aria-label="Remove queued message" title="Remove">×</button>
              </div>
            </div>`).join("")}
        </div>
      </div>` : "";

    const hasDraft = state.draft.trim().length > 0;
    const placeholder = state.streaming
      ? `Add follow-up — Enter to queue, ${modKeyLabel} to steer...`
      : "Ask anything...";

    return `
      <div class="body">
        <div class="chat-wrap">
          <div class="chat-scroll" id="chat-scroll">
            <div class="chat-lane">${msgsHtml}</div>
          </div>
          <div class="composer-dock">
            <div class="composer-inner">
              ${settingsHtml}
              ${queueHtml}
              <div class="composer">
                ${(state.attachedElements.length > 0 || state.attachedImages.length > 0) ? `
                <div class="composer-attachments">
                  ${state.attachedImages.map((im, ii) => `
                    <div class="attach-img-card" title="${esc(im.name || "image")}">
                      <img src="${esc(im.dataUrl || "")}" alt="${esc(im.name || "image")}">
                      <button type="button" class="attach-del" data-del-img="${ii}" title="Remove image">×</button>
                    </div>`).join("")}
                  ${state.attachedElements.map((a) => `
                    <div class="attach-card" title="${esc(a.selector)}">
                      <button type="button" class="attach-del" data-del-attach="${esc(a.id)}" title="Remove">×</button>
                      <div class="attach-title">${esc(a.comment || `<${a.tag}>`)}</div>
                      <div class="attach-sel">${ICONS.inspect}<span>${esc(a.selector)}</span></div>
                    </div>`).join("")}
                </div>` : ""}
                <textarea id="chat-input" rows="1" placeholder="${esc(placeholder)}"></textarea>
                <div class="composer-bar">
                  <div class="composer-left">
                    <button type="button" class="btn ghost sm ${state.settingsOpen ? "active" : ""}" id="toggle-settings-btn" title="Settings & tools" aria-pressed="${state.settingsOpen ? "true" : "false"}">${ICONS.sliders}</button>
                    ${renderModelPicker("up")}
                    ${state.messages.length ? `<button type="button" class="btn ghost sm" id="clear-chat-btn" ${state.streaming ? "disabled" : ""}>Clear</button>` : ""}
                  </div>
                  <div class="composer-right">
                    ${state.streaming
                      ? `<button type="button" class="btn sm" id="steer-chat-btn" title="Interrupt and send now (${modKeyLabel})" ${hasDraft ? "" : "disabled"}>Steer <kbd class="kbd">${modKeyLabel}</kbd></button>
                         <button type="button" class="btn sm contrast" id="queue-chat-btn" title="Queue after current response (Enter)" ${hasDraft ? "" : "disabled"}>Queue <kbd class="kbd">↵</kbd></button>
                         <button type="button" class="btn icon danger" id="stop-chat-btn" title="Stop generation (Esc)">${ICONS.stop}</button>`
                      : `<button type="button" class="btn icon contrast" id="send-chat-btn" title="Send (Enter)">${ICONS.send}</button>`}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>`;
  }

  function renderConsoleView() {
    const tel = getTelemetry();
    const models = getModels();
    const hw = state.page.props.hardware || {};
    const logs = Array.isArray(state.page.props.logs) ? state.page.props.logs : [];

    const vramUsed = Number(tel.vram_used_mib || 0) / 1024;
    const vramTotal = Math.max(Number(tel.vram_total_mib || 16303) / 1024, 1);
    const vramPct = Math.min(100, (vramUsed / vramTotal) * 100);
    const ramUsed = Number(tel.ram_used_gb || 0);
    const ramTotal = Math.max(Number(tel.ram_total_gb || 60), 1);
    const ramPct = Math.min(100, (ramUsed / ramTotal) * 100);
    const c1 = state.theme === "light" ? "#D16427" : "#FAB283";
    const c2 = state.theme === "light" ? "#3250DF" : "#7698FD";
    const gpuShort = esc(hw.gpu || tel.gpu_name || "GPU");
    const pcieWidthCur = Number(tel.pcie_width_cur || 0);
    const pcieGenCur = Number(tel.pcie_gen_cur || 0);
    const pcieWidthMax = Number(tel.pcie_width_max || 0);
    const pcieGenMax = Number(tel.pcie_gen_max || 0);
    const clkCur = Number(tel.gpu_clock_mhz || 0);
    const clkMax = Number(tel.gpu_clock_max_mhz || 0);
    const memClk = Number(tel.gpu_mem_clock_mhz || 0);
    const gpuTemp = Number(tel.gpu_temp_c || 0);
    const gpuUtil = Number(tel.gpu_util_pct || 0);

    let tabBody = "";
    if (state.consoleTab === "models") {
      tabBody = `
        <table class="tbl">
          <thead>
            <tr>
              <th>Model</th>
              <th>Format</th>
              <th>Drafter</th>
              <th class="num">Context</th>
              <th class="num">Max Out</th>
              <th class="num">Disk</th>
              <th>Status</th>
              <th class="num">Action</th>
            </tr>
          </thead>
          <tbody>
            ${models.map((m) => {
              const isLoaded = Boolean(m.loaded || (tel.loaded_model && tel.loaded_model === m.id));
              const isLoading = Boolean(m.loading || (tel.loading_model && tel.loading_model === m.id));
              return `
              <tr class="${isLoaded ? "loaded-row" : (isLoading ? "loading-row" : "")}">
                <td>
                  <div class="tbl-model-name">${isLoaded ? '<span class="live-pip"></span>' : (isLoading ? '<span class="live-pip loading"></span>' : "")}<span>${esc(m.name)}</span></div>
                  <div class="mono" style="font-size:11px;color:var(--fg-faint)">${esc(m.id)}</div>
                </td>
                <td class="mono">${esc(m.quant)}</td>
                <td class="mono">${esc(m.drafter)}</td>
                <td class="num">${fmtCtx(m.context)}</td>
                <td class="num">${fmtCtx(m.output)}</td>
                <td class="num">${Number(m.size_gb || 0) > 0 ? `${Number(m.size_gb)} GB` : "—"}</td>
                <td>
                  ${isLoading ? '<span class="chip warn">Loading</span>'
                    : (isLoaded ? '<span class="chip ok">Loaded</span>'
                    : (m.available ? '<span class="chip">Idle</span>' : '<span class="chip err">Missing</span>'))}
                </td>
                <td class="num">
                  ${isLoaded
                    ? '<button type="button" class="btn sm danger" data-unload-btn>Unload</button>'
                    : (isLoading
                      ? '<button type="button" class="btn sm" disabled>Loading…</button>'
                      : `<button type="button" class="btn sm" data-load-model="${esc(m.id)}" ${m.available && !tel.loading_model ? "" : "disabled"}>Load</button>`)}
                </td>
              </tr>`;
            }).join("")}
          </tbody>
        </table>`;
    } else if (state.consoleTab === "hardware") {
      const pcieCur = pcieWidthCur ? `PCIe Gen ${pcieGenCur || "?"} x${pcieWidthCur}` : "—";
      const pcieMax = (pcieWidthMax && (pcieWidthMax !== pcieWidthCur || pcieGenMax !== pcieGenCur))
        ? ` (max Gen ${pcieGenMax} x${pcieWidthMax})`
        : "";
      const pwrStr = Number(tel.gpu_power_limit_w || 0) > 0
        ? `${fmtNum(tel.gpu_power_w, 0)} W / ${fmtNum(tel.gpu_power_limit_w, 0)} W max`
        : `${fmtNum(tel.gpu_power_w, 0)} W`;
      const clkStr = clkCur ? `${clkCur}${clkMax ? ` / ${clkMax}` : ""} MHz` : "—";
      const memClkStr = memClk ? `${memClk} MHz` : "—";
      tabBody = `
        <div class="hw-grid">
          <div class="hw-card">
            <div class="hw-card-h">Compute and Memory</div>
            <div class="kv-list">
              <div class="kv-row"><span class="kv-k">GPU</span><span class="kv-v">${gpuShort}</span></div>
              <div class="kv-row"><span class="kv-k">PCIe Link</span><span class="kv-v">${esc(pcieCur + pcieMax)}</span></div>
              <div class="kv-row"><span class="kv-k">VRAM</span><span class="kv-v">${vramUsed.toFixed(2)} / ${vramTotal.toFixed(2)} GB</span></div>
              <div class="kv-row"><span class="kv-k">Power / Limit</span><span class="kv-v">${esc(pwrStr)}</span></div>
              <div class="kv-row"><span class="kv-k">Core Clock</span><span class="kv-v">${esc(clkStr)}</span></div>
              <div class="kv-row"><span class="kv-k">Memory Clock</span><span class="kv-v">${esc(memClkStr)}</span></div>
              <div class="kv-row"><span class="kv-k">Util / Temp</span><span class="kv-v">${gpuUtil}% / ${gpuTemp}°C</span></div>
              <div class="kv-row"><span class="kv-k">CPU</span><span class="kv-v">${esc(hw.cpu || "CPU")} (${Number(hw.threads || 16)}T)</span></div>
              <div class="kv-row"><span class="kv-k">Host RAM</span><span class="kv-v">${ramUsed.toFixed(1)} / ${ramTotal.toFixed(1)} GB</span></div>
            </div>
          </div>
          <div class="hw-card">
            <div class="hw-card-h">Runtime</div>
            <div class="kv-list">
              <div class="kv-row"><span class="kv-k">Engine</span><span class="kv-v">${esc(hw.engine || "llama.goose (Vulkan 1.4)")}</span></div>
              <div class="kv-row"><span class="kv-k">API Endpoint</span><span class="kv-v">http://127.0.0.1:8091/v1</span></div>
              <div class="kv-row"><span class="kv-k">Concurrency</span><span class="kv-v">Single resident model</span></div>
              <div class="kv-row"><span class="kv-k">Idle Auto-Unload</span><span class="kv-v">${Number(tel.idle_unload_sec || 600)}s</span></div>
              <div class="kv-row"><span class="kv-k">Requests Served</span><span class="kv-v">${Number(tel.total_requests || 0)}</span></div>
              <div class="kv-row"><span class="kv-k">Uptime</span><span class="kv-v">${fmtDuration(tel.uptime_sec || 0)}</span></div>
            </div>
          </div>
        </div>`;
    } else {
      const filtered = state.logFilter === "all" ? logs : logs.filter((l) => l.src === state.logFilter);
      tabBody = `
        <div class="log-box">
          ${filtered.length === 0
            ? '<div class="req-empty">No logs recorded yet.</div>'
            : filtered.map((l) => `
              <div class="log-line">
                <span class="log-ts">${esc(l.ts)}</span>
                <span class="log-src ${l.src === "router" ? "router" : ""}">[${esc(l.src)}]</span>
                <span class="log-msg">${esc(l.msg)}</span>
              </div>`).join("")}
        </div>`;
    }

    const gpuSummary = [
      (pcieWidthMax || pcieWidthCur) ? `Gen ${pcieGenMax || pcieGenCur} x${pcieWidthMax || pcieWidthCur}` : "",
      `${fmtNum(tel.gpu_power_w, 0)}${Number(tel.gpu_power_limit_w || 0) > 0 ? `/${fmtNum(tel.gpu_power_limit_w, 0)}` : ""}W`,
      clkCur ? `${clkCur} MHz` : "",
      `${gpuTemp}°C`,
    ].filter(Boolean).join("  ");

    return `
      <div class="body">
        <div class="console-wrap">
          <section class="hero">
            <div class="hero-col">
              <div class="hero-k">
                <span>Decode</span>
                <span>${Number(tel.total_requests || 0)} reqs</span>
              </div>
              <div class="hero-hd">
                <div class="hero-val">${fmtNum(tel.decode_tps, 1)}</div>
                <span class="hero-unit">tok/s</span>
                <span class="hero-sub">${tel.loaded_model ? esc(tel.loaded_model) : "idle"}</span>
              </div>
              <div class="spark-wrap">${renderSparkline(tel.decode_history, c1, "dec")}</div>
            </div>

            <div class="hero-col">
              <div class="hero-k">
                <span>Prefill</span>
                <span>TTFT ${fmtWallMs(Number(tel.last_ttft_ms)) || "0 ms"}</span>
              </div>
              <div class="hero-hd">
                <div class="hero-val">${fmtNum(tel.prefill_tps, 0)}</div>
                <span class="hero-unit">tok/s</span>
              </div>
              <div class="spark-wrap">${renderSparkline(tel.prefill_history, c2, "pre")}</div>
            </div>

            <div class="hero-col">
              <div class="hero-k">
                <span>Memory</span>
                <span>${tel.loaded_model ? `Unload in ${fmtDuration(tel.idle_remaining_sec)}` : "VRAM free"}</span>
              </div>
              <div class="hero-hd">
                <div class="hero-val md">${vramUsed.toFixed(1)}<span class="hero-unit"> / ${vramTotal.toFixed(1)} GB</span></div>
              </div>
              <div class="meter-stack">
                <div class="meter">
                  <div class="meter-row"><span>${esc(gpuSummary)}</span><span>${vramPct.toFixed(0)}%</span></div>
                  <div class="meter-track"><div class="meter-fill ${tel.loaded_model ? "active" : ""}" style="width:${vramPct.toFixed(1)}%"></div></div>
                </div>
                <div class="meter">
                  <div class="meter-row"><span>Host RAM</span><span>${ramUsed.toFixed(1)} / ${ramTotal.toFixed(0)} GB</span></div>
                  <div class="meter-track"><div class="meter-fill" style="width:${ramPct.toFixed(1)}%"></div></div>
                </div>
              </div>
            </div>
          </section>

          <section class="panel">
            <div class="tabbar">
              <div class="tabs">
                <button type="button" class="tab-btn ${state.consoleTab === "models" ? "active" : ""}" data-console-tab="models">Models</button>
                <button type="button" class="tab-btn ${state.consoleTab === "hardware" ? "active" : ""}" data-console-tab="hardware">Hardware</button>
                <button type="button" class="tab-btn ${state.consoleTab === "logs" ? "active" : ""}" data-console-tab="logs">Logs (${logs.length})</button>
              </div>
              <div class="tab-meta">
                ${state.consoleTab === "logs" ? `
                  <button type="button" class="btn sm ${state.logFilter === "all" ? "contrast" : "ghost"}" data-log-filter="all">All</button>
                  <button type="button" class="btn sm ${state.logFilter === "router" ? "contrast" : "ghost"}" data-log-filter="router">Router</button>
                  <button type="button" class="btn sm ${state.logFilter === "worker" ? "contrast" : "ghost"}" data-log-filter="worker">Worker</button>
                ` : `<span>Live 2s</span>`}
              </div>
            </div>
            <div class="panel-body">${tabBody}</div>
          </section>
        </div>
      </div>`;
  }

  function renderRequestsView() {
    const reqs = Array.isArray(state.page.props.requests) ? state.page.props.requests : [];
    const active = reqs.find((r) => r.id === state.selectedReqId) || reqs[0] || null;
    if (active && state.selectedReqId == null) state.selectedReqId = active.id;

    return `
      <div class="body">
        <div class="req-split">
          <div class="req-list-pane">
            ${reqs.length === 0
              ? '<div class="req-empty">No completion requests recorded yet.</div>'
              : `<table class="tbl">
                  <thead>
                    <tr>
                      <th>Time</th>
                      <th>Model</th>
                      <th class="num">In / Out</th>
                      <th class="num">TTFT</th>
                      <th class="num">Decode</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    ${reqs.map((r) => `
                      <tr class="${active && r.id === active.id ? "active-row" : ""}" data-req-id="${Number(r.id)}" style="cursor:pointer">
                        <td class="mono" style="color:var(--fg-faint)">${esc(r.ts)}</td>
                        <td class="mono">${esc(r.model)}</td>
                        <td class="num">${Number(r.prompt_tokens || 0)} in / ${Number(r.completion_tokens || 0)} out</td>
                        <td class="num">${fmtWallMs(Number(r.prompt_ms)) || "0 ms"}</td>
                        <td class="num">${fmtNum(r.decode_tps, 1)} t/s</td>
                        <td><span class="chip ${Number(r.status) === 200 ? "ok" : "err"}">${Number(r.status)}</span></td>
                      </tr>`).join("")}
                  </tbody>
                </table>`}
          </div>
          <div class="req-detail-pane">
            ${!active
              ? '<div class="req-empty">Select a request to inspect its timings and payload.</div>'
              : `
                <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:14px">
                  <div>
                    <div style="font-weight:500;font-size:14px">${esc(active.model)}</div>
                    <div class="mono" style="font-size:11px;color:var(--fg-faint)">#${Number(active.id)}  ${esc(active.ts)}  ${active.stream ? "SSE" : "JSON"}</div>
                  </div>
                  <span class="chip ${Number(active.status) === 200 ? "ok" : "err"}">HTTP ${Number(active.status)}</span>
                </div>
                <div class="hw-card" style="margin-bottom:14px">
                  <div class="hw-card-h">Timings and Usage</div>
                  <div class="kv-list">
                    <div class="kv-row"><span class="kv-k">Prompt tokens</span><span class="kv-v">${Number(active.prompt_tokens || 0)}</span></div>
                    <div class="kv-row"><span class="kv-k">Completion tokens</span><span class="kv-v">${Number(active.completion_tokens || 0)}</span></div>
                    <div class="kv-row"><span class="kv-k">Prefill</span><span class="kv-v">${fmtNum(active.prefill_tps, 1)} tok/s (${fmtWallMs(Number(active.prompt_ms)) || "0 ms"})</span></div>
                    <div class="kv-row"><span class="kv-k">Decode</span><span class="kv-v">${fmtNum(active.decode_tps, 1)} tok/s (${fmtWallMs(Number(active.decode_ms)) || "0 ms"})</span></div>
                  </div>
                </div>
                <div class="hw-card-h">Prompt Preview</div>
                <div class="req-preview">${esc(active.prompt_preview || "(empty)")}</div>
                <div class="hw-card-h" style="margin-top:14px">Response Preview</div>
                <div class="req-preview">${esc(active.response_preview || "(empty)")}</div>
              `}
          </div>
        </div>
      </div>`;
  }

  function renderToast() {
    let el = document.getElementById("app-toast");
    if (!state.toast) {
      if (el) el.remove();
      return;
    }
    if (!el) {
      el = document.createElement("div");
      el.id = "app-toast";
      el.className = "toast";
      document.body.appendChild(el);
    }
    el.textContent = state.toast;
  }

  function patchRailHw() {
    const el = document.getElementById("rail-hw");
    if (el) el.innerHTML = renderRailHwInner();
  }

  function renderApp() {
    const root = document.getElementById("app");
    if (!root) return;
    const comp = state.page.component;

    const prevInput = document.getElementById("chat-input");
    let wasInputFocused = false;
    let selStart = 0;
    let selEnd = 0;
    if (prevInput) {
      state.draft = prevInput.value;
      wasInputFocused = document.activeElement === prevInput;
      selStart = prevInput.selectionStart || 0;
      selEnd = prevInput.selectionEnd || 0;
    }

    const prevScroll = document.getElementById("chat-scroll");
    const prevScrollTop = prevScroll ? prevScroll.scrollTop : null;
    const prevAtBottom = prevScroll ? isNearBottom(prevScroll) : true;

    const viewHtml = comp === "Console"
      ? renderConsoleView()
      : (comp === "Requests" ? renderRequestsView() : renderChatView());

    let shell = document.getElementById("app-shell");
    if (!shell) {
      const mkDock = (slot) => `
        <aside class="ctx-drawer dock-${slot}" id="dock-${slot}" style="display:none">
          <div class="drawer-resize-handle" data-resize-dock="${slot}" role="separator" title="Drag to resize · Double-click to reset"></div>
          <div data-dock-top="${slot}" style="display:contents"></div>
          <div data-dock-iframe="${slot}" style="display:contents"></div>
          <div data-dock-foot="${slot}" style="display:contents"></div>
        </aside>`;
      root.innerHTML = `
        <div class="progress-bar" id="inertia-progress"></div>
        <div class="app-shell" id="app-shell">
          <div id="rail-mount" style="display:contents"></div>
          <main class="workspace" id="workspace-main">
            <div class="dock-shell" id="workspace-body">
              ${mkDock("top")}
              <div class="dock-mid-row">
                ${mkDock("left")}
                <div class="dock-center-col">
                  <div id="header-mount" style="display:contents"></div>
                  <div id="view-mount" style="display:contents"></div>
                </div>
                ${mkDock("right")}
              </div>
              ${mkDock("bottom")}
            </div>
          </main>
        </div>
        <div class="bp-iframe-host" id="bp-iframe-host" style="display:none">
          <iframe id="bp-iframe" class="bp-iframe-embedded" sandbox="allow-same-origin allow-scripts allow-forms" referrerpolicy="no-referrer"></iframe>
        </div>`;
      shell = document.getElementById("app-shell");
    }

    shell.className = `app-shell ${state.railCollapsed ? "rail-collapsed" : ""}`;
    shell.style.setProperty("--rail-width", `${Number(state.railWidth)}px`);

    const railMount = document.getElementById("rail-mount");
    const headerMount = document.getElementById("header-mount");
    const viewMount = document.getElementById("view-mount");
    if (railMount) railMount.innerHTML = renderRail();
    if (headerMount) headerMount.innerHTML = renderHeader();
    if (viewMount) viewMount.innerHTML = viewHtml;

    state.ctxOpen = state.contextOpen || state.browserOpen;
    const dockSlots = (comp === "Chat" && state.ctxOpen) ? renderContextDrawer() : { top: null, left: null, right: null, bottom: null };
    for (const slot of ["top", "left", "right", "bottom"]) {
      const el = document.getElementById(`dock-${slot}`);
      if (!el) continue;
      const data = dockSlots && dockSlots[slot];
      if (data) {
        el.style.display = "flex";
        el.style.setProperty("--drawer-width", `${Number(getEffectiveDrawerWidth())}px`);
        el.style.setProperty("--drawer-height", `${Number(state.drawerHeight || 360)}px`);
        const t = el.querySelector(`[data-dock-top="${slot}"]`);
        const f = el.querySelector(`[data-dock-foot="${slot}"]`);
        if (t) t.innerHTML = data.topHtml;
        if (f) f.innerHTML = data.footHtml;
      } else {
        el.style.display = "none";
      }
    }

    const nextScroll = document.getElementById("chat-scroll");
    if (nextScroll && prevScrollTop != null) {
      nextScroll.scrollTop = prevAtBottom ? nextScroll.scrollHeight : prevScrollTop;
    }

    const nextInput = document.getElementById("chat-input");
    if (nextInput) {
      nextInput.value = state.draft;
      resizeChatInput(nextInput);
      updateComposerActions();
      if (wasInputFocused) {
        nextInput.focus({ preventScroll: true });
        try { nextInput.setSelectionRange(selStart, selEnd); } catch {}
      }
    }
    bindEvents();
    syncBrowserIframe();
    positionModelPopover();
    renderToast();
  }

  function positionModelPopover() {
    if (!state.popoverOpen) return;
    const pop = document.getElementById("model-popover");
    const btn = document.getElementById("model-picker-btn");
    if (!pop || !btn) return;
    const br = btn.getBoundingClientRect();
    const pr = pop.getBoundingClientRect();
    const w = pr.width || 390;
    const h = pr.height || 320;
    const left = Math.max(12, Math.min(window.innerWidth - w - 12, br.left));
    const openUp = pop.classList.contains("up") || (br.bottom + h + 12 > window.innerHeight);
    if (openUp) {
      pop.style.left = `${Math.round(left)}px`;
      pop.style.top = `${Math.round(Math.max(12, br.top - h - 8))}px`;
    } else {
      pop.style.left = `${Math.round(left)}px`;
      pop.style.top = `${Math.round(Math.min(window.innerHeight - h - 12, br.bottom + 6))}px`;
    }
  }

  function bindEvents() {
    document.querySelectorAll("[data-inertia-link]").forEach((a) => {
      a.addEventListener("click", (e) => {
        if (e.metaKey || e.ctrlKey || e.shiftKey) return;
        e.preventDefault();
        state.popoverOpen = false;
        Inertia.visit(a.getAttribute("href"));
      });
    });

    const themeBtn = document.getElementById("theme-toggle-btn");
    if (themeBtn) themeBtn.addEventListener("click", toggleTheme);

    const toggleRailBtn = document.getElementById("toggle-rail-btn");
    if (toggleRailBtn) {
      toggleRailBtn.addEventListener("click", () => setRailCollapsed(!state.railCollapsed));
    }

    const resizeHandle = document.getElementById("rail-resize-handle");
    if (resizeHandle) {
      resizeHandle.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        resizeHandle.setPointerCapture(e.pointerId);
        resizeHandle.dataset.dragging = "true";
        document.body.classList.add("resizing-rail");

        const onMove = (ev) => {
          setRailWidth(ev.clientX, false);
        };
        const onEnd = (ev) => {
          resizeHandle.removeEventListener("pointermove", onMove);
          resizeHandle.removeEventListener("pointerup", onEnd);
          resizeHandle.removeEventListener("pointercancel", onEnd);
          delete resizeHandle.dataset.dragging;
          document.body.classList.remove("resizing-rail");
          setRailWidth(state.railWidth, true);
          try { resizeHandle.releasePointerCapture(ev.pointerId); } catch {}
        };
        resizeHandle.addEventListener("pointermove", onMove);
        resizeHandle.addEventListener("pointerup", onEnd);
        resizeHandle.addEventListener("pointercancel", onEnd);
      });
      resizeHandle.addEventListener("dblclick", () => setRailWidth(RAIL_DEFAULT, true));
    }

    const newBtn = document.getElementById("new-chat-btn");
    if (newBtn) {
      newBtn.addEventListener("click", () => startNewChat());
    }
    document.querySelectorAll("[data-open-chat]").forEach((b) => {
      b.addEventListener("click", () => selectSavedChat(b.getAttribute("data-open-chat")));
    });
    document.querySelectorAll("[data-del-chat]").forEach((b) => {
      b.addEventListener("click", (e) => {
        e.stopPropagation();
        const cid = b.getAttribute("data-del-chat");
        if (state.confirmDeleteChatId === cid) {
          state.confirmDeleteChatId = null;
          if (window.__lgConfirmDelTimer) { clearTimeout(window.__lgConfirmDelTimer); window.__lgConfirmDelTimer = null; }
          deleteSavedChat(cid);
        } else {
          state.confirmDeleteChatId = cid;
          if (window.__lgConfirmDelTimer) clearTimeout(window.__lgConfirmDelTimer);
          window.__lgConfirmDelTimer = setTimeout(() => {
            if (state.confirmDeleteChatId === cid) {
              state.confirmDeleteChatId = null;
              renderApp();
            }
          }, 3000);
          renderApp();
        }
      });
    });

    const pickerBtn = document.getElementById("model-picker-btn");
    if (pickerBtn) {
      pickerBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        state.popoverOpen = !state.popoverOpen;
        if (state.popoverOpen) state.modelFilter = "";
        renderApp();
        if (state.popoverOpen) {
          const ps = document.getElementById("pop-model-search");
          if (ps) ps.focus();
        }
      });
    }

    const popSearch = document.getElementById("pop-model-search");
    if (popSearch) {
      popSearch.addEventListener("click", (e) => e.stopPropagation());
      popSearch.addEventListener("input", () => {
        const pos = popSearch.selectionStart || popSearch.value.length;
        state.modelFilter = popSearch.value;
        renderApp();
        const ps2 = document.getElementById("pop-model-search");
        if (ps2) {
          ps2.focus();
          try { ps2.setSelectionRange(pos, pos); } catch {}
        }
      });
    }

    document.querySelectorAll("[data-think-level]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const sel = currentModelObj();
        if (!sel) return;
        setThinkingLevel(sel.id, btn.getAttribute("data-think-level"));
        renderApp();
      });
    });

    const popEl = document.getElementById("model-popover");
    const detCard = document.getElementById("model-detail-card");
    const showModelDetail = (btn, mid) => {
      if (!popEl || !detCard) return;
      const m = getModels().find((x) => x.id === mid);
      if (!m) { detCard.hidden = true; return; }
      detCard.innerHTML = renderModelDetailCardHtml(m);
      detCard.hidden = false;
      const pr = popEl.getBoundingClientRect();
      const br = btn.getBoundingClientRect();
      const cw = detCard.offsetWidth || 248;
      const ch = detCard.offsetHeight || 220;
      const placeLeft = (pr.right + 8 + cw > window.innerWidth - 8) && (pr.left - 8 - cw >= 8);
      detCard.style.left = placeLeft ? `${-cw - 8}px` : `${pr.width + 8}px`;
      const rawTop = br.top - pr.top - 8;
      const maxTop = Math.max(0, window.innerHeight - pr.top - ch - 12);
      const minTop = 12 - pr.top;
      detCard.style.top = `${Math.round(Math.max(minTop, Math.min(maxTop, rawTop)))}px`;
    };
    if (popEl && detCard) {
      popEl.addEventListener("mouseleave", () => { detCard.hidden = true; });
    }

    document.querySelectorAll("[data-pick-model]").forEach((btn) => {
      btn.addEventListener("mouseenter", () => showModelDetail(btn, btn.getAttribute("data-pick-model")));
      btn.addEventListener("focus", () => showModelDetail(btn, btn.getAttribute("data-pick-model")));
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const mid = btn.getAttribute("data-pick-model");
        state.selectedModel = mid;
        try {
          const prev = JSON.parse(localStorage.getItem("lg-recent-models") || "[]");
          const next = [mid, ...(Array.isArray(prev) ? prev.filter((x) => x !== mid) : [])].slice(0, 6);
          localStorage.setItem("lg-recent-models", JSON.stringify(next));
        } catch {}
        state.popoverOpen = false;
        state.modelFilter = "";
        const m = currentModelObj();
        if (m && state.maxTokens > m.output) state.maxTokens = m.output;
        syncActiveChatMeta();
        renderApp();
      });
    });

    const preBtn = document.getElementById("pop-preload-btn");
    if (preBtn) preBtn.addEventListener("click", () => apiLoadModel(state.selectedModel));
    const unlBtn = document.getElementById("pop-unload-btn");
    if (unlBtn) unlBtn.addEventListener("click", () => apiUnloadModel());

    document.querySelectorAll("[data-load-model]").forEach((b) => {
      b.addEventListener("click", () => apiLoadModel(b.getAttribute("data-load-model")));
    });
    document.querySelectorAll("[data-unload-btn]").forEach((b) => {
      b.addEventListener("click", () => apiUnloadModel());
    });

    document.querySelectorAll("[data-del-img]").forEach((b) => {
      b.addEventListener("click", () => {
        const ii = Number(b.getAttribute("data-del-img"));
        if (isFinite(ii) && ii >= 0 && ii < state.attachedImages.length) {
          state.attachedImages.splice(ii, 1);
          renderApp();
        }
      });
    });
    const chatInput = document.getElementById("chat-input");
    if (chatInput) {
      chatInput.addEventListener("input", () => {
        state.draft = chatInput.value;
        syncActiveChatMeta();
        resizeChatInput(chatInput);
        updateComposerActions();
      });
      chatInput.addEventListener("paste", (e) => {
        const items = e.clipboardData && e.clipboardData.items ? Array.from(e.clipboardData.items) : [];
        const imgItems = items.filter((it) => it.kind === "file" && /^image\//i.test(it.type));
        if (imgItems.length === 0) return;
        e.preventDefault();
        const curM = currentModelObj();
        if (!curM || !curM.vision) {
          showToast("Selected model does not support vision");
          return;
        }
        for (const it of imgItems) {
          const f = it.getAsFile();
          if (!f) continue;
          if (f.size > 6 * 1024 * 1024) {
            showToast("Image too large (max 6 MB)");
            continue;
          }
          const reader = new FileReader();
          reader.onload = () => {
            state.attachedImages.push({
              dataUrl: String(reader.result || ""),
              mime: f.type || "image/png",
              name: f.name || `image-${state.attachedImages.length + 1}.png`,
              size: f.size,
            });
            renderApp();
            focusChatInput(true);
          };
          reader.readAsDataURL(f);
        }
      });
      chatInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
          e.preventDefault();
          if (state.streaming) steerChat();
          else sendChat();
          return;
        }
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          if (state.streaming) queueMessage();
          else sendChat();
          return;
        }
        if (e.key === "Escape" && state.streaming && !state.popoverOpen) {
          e.preventDefault();
          stopChat();
        }
      });
    }
    document.querySelectorAll("[data-del-attach]").forEach((b) => {
      b.addEventListener("click", (e) => {
        e.stopPropagation();
        const aid = b.getAttribute("data-del-attach");
        state.attachedElements = state.attachedElements.filter((x) => x.id !== aid);
        renderApp();
      });
    });
    const sendBtn = document.getElementById("send-chat-btn");
    if (sendBtn) sendBtn.addEventListener("click", () => sendChat());
    const queueBtn = document.getElementById("queue-chat-btn");
    if (queueBtn) queueBtn.addEventListener("click", () => queueMessage());
    const steerBtn = document.getElementById("steer-chat-btn");
    if (steerBtn) steerBtn.addEventListener("click", () => steerChat());
    const stopBtn = document.getElementById("stop-chat-btn");
    if (stopBtn) stopBtn.addEventListener("click", () => stopChat());
    const clearBtn = document.getElementById("clear-chat-btn");
    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        if (state.activeChatId) deleteSavedChat(state.activeChatId);
        else {
          state.messages = [];
          state.queue = [];
          renderApp();
        }
      });
    }
    const qResumeBtn = document.getElementById("queue-resume-btn");
    if (qResumeBtn) {
      qResumeBtn.addEventListener("click", () => {
        if (!state.streaming && state.queue.length > 0) {
          const nextItem = state.queue.shift();
          sendChat(nextItem.text);
        }
      });
    }
    const qClearBtn = document.getElementById("queue-clear-btn");
    if (qClearBtn) qClearBtn.addEventListener("click", () => clearQueue());
    document.querySelectorAll("[data-queue-send]").forEach((b) => {
      b.addEventListener("click", () => sendQueuedNow(Number(b.getAttribute("data-queue-send"))));
    });
    document.querySelectorAll("[data-queue-edit]").forEach((b) => {
      b.addEventListener("click", () => editQueuedItem(Number(b.getAttribute("data-queue-edit"))));
    });
    document.querySelectorAll("[data-queue-del]").forEach((b) => {
      b.addEventListener("click", () => removeQueuedItem(Number(b.getAttribute("data-queue-del"))));
    });
    const ctxBtn = document.getElementById("ctx-meter-btn");
    if (ctxBtn) {
      ctxBtn.addEventListener("click", () => {
        const bSlot = state.browserDock === "right-split" ? "right" : state.browserDock;
        const shared = state.contextOpen && state.browserOpen && state.contextDock === bSlot && state.browserDock !== "right-split";
        if (state.contextOpen && (!shared || state.drawerTab === "context")) {
          state.contextOpen = false;
          if (state.browserOpen) state.drawerTab = "browser";
        } else {
          state.contextOpen = true;
          state.drawerTab = "context";
        }
        state.ctxOpen = state.contextOpen || state.browserOpen;
        renderApp();
      });
    }
    const openBpBtn = document.getElementById("open-browser-pane-btn");
    if (openBpBtn) {
      openBpBtn.addEventListener("click", () => {
        const bSlot = state.browserDock === "right-split" ? "right" : state.browserDock;
        const shared = state.contextOpen && state.browserOpen && state.contextDock === bSlot && state.browserDock !== "right-split";
        if (state.browserOpen && (!shared || state.drawerTab === "browser")) {
          state.browserOpen = false;
          if (state.contextOpen) state.drawerTab = "context";
        } else {
          state.browserOpen = true;
          state.drawerTab = "browser";
        }
        state.ctxOpen = state.contextOpen || state.browserOpen;
        renderApp();
      });
    }
    document.querySelectorAll("[data-close-pane]").forEach((b) => {
      b.addEventListener("click", (e) => {
        e.stopPropagation();
        const pane = b.getAttribute("data-close-pane");
        if (pane === "context") {
          state.contextOpen = false;
          if (state.browserOpen) state.drawerTab = "browser";
        } else if (pane === "browser") {
          state.browserOpen = false;
          if (state.contextOpen) state.drawerTab = "context";
        }
        state.ctxOpen = state.contextOpen || state.browserOpen;
        renderApp();
      });
    });
    document.querySelectorAll("[data-close-dock]").forEach((b) => {
      b.addEventListener("click", (e) => {
        e.stopPropagation();
        const slot = b.getAttribute("data-close-dock");
        if (state.contextOpen && state.contextDock === slot) state.contextOpen = false;
        const bSlot = state.browserDock === "right-split" ? "right" : state.browserDock;
        if (state.browserOpen && bSlot === slot) state.browserOpen = false;
        state.ctxOpen = state.contextOpen || state.browserOpen;
        renderApp();
      });
    });
    document.querySelectorAll("[data-drawer-tab]").forEach((b) => {
      b.addEventListener("click", () => {
        state.drawerTab = b.getAttribute("data-drawer-tab");
        renderApp();
      });
    });
    document.querySelectorAll("[data-resize-dock]").forEach((handle) => {
      if (handle.__lgBound) return;
      handle.__lgBound = true;
      const dock = handle.getAttribute("data-resize-dock");
      handle.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        e.preventDefault();
        handle.setPointerCapture(e.pointerId);
        handle.dataset.dragging = "true";
        document.body.classList.add("resizing-rail");
        if (liveBrowserIframe) liveBrowserIframe.style.pointerEvents = "none";
        const onMove = (ev) => {
          const ws = document.getElementById("workspace-body");
          const wr = ws ? ws.getBoundingClientRect() : { left: 0, top: 0, right: window.innerWidth, bottom: window.innerHeight };
          if (dock === "bottom") setDrawerHeight(wr.bottom - ev.clientY, false);
          else if (dock === "top") setDrawerHeight(ev.clientY - wr.top, false);
          else if (dock === "left") setDrawerWidth(ev.clientX - wr.left, false);
          else setDrawerWidth(wr.right - ev.clientX, false);
        };
        const onEnd = (ev) => {
          handle.removeEventListener("pointermove", onMove);
          handle.removeEventListener("pointerup", onEnd);
          handle.removeEventListener("pointercancel", onEnd);
          delete handle.dataset.dragging;
          document.body.classList.remove("resizing-rail");
          if (liveBrowserIframe) liveBrowserIframe.style.pointerEvents = "";
          if (dock === "bottom" || dock === "top") setDrawerHeight(state.drawerHeight || 360, true);
          else setDrawerWidth(state.drawerWidth || getEffectiveDrawerWidth(), true);
          try { handle.releasePointerCapture(ev.pointerId); } catch {}
        };
        handle.addEventListener("pointermove", onMove);
        handle.addEventListener("pointerup", onEnd);
        handle.addEventListener("pointercancel", onEnd);
      });
      handle.addEventListener("dblclick", () => {
        if (dock === "bottom" || dock === "top") setDrawerHeight(360, true);
        else {
          state.drawerWidth = null;
          try { localStorage.removeItem("lg-drawer-w"); } catch {}
          setDrawerWidth(getEffectiveDrawerWidth(), false);
        }
      });
    });
    document.querySelectorAll("[data-drag-pane]").forEach((tabEl) => {
      tabEl.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 || e.target.closest("[data-close-pane]")) return;
        const pane = tabEl.getAttribute("data-drag-pane");
        const startX = e.clientX;
        const startY = e.clientY;
        let dragging = false;
        let dropZone = pane === "context" ? state.contextDock : state.browserDock;
        let previewEl = null;
        let chipEl = null;

        const computeZone = (cx, cy) => {
          const ws = document.getElementById("workspace-body");
          if (!ws) return { zone: "right", rect: null };
          const wr = ws.getBoundingClientRect();
          const rx = (cx - wr.left) / Math.max(1, wr.width);
          const ry = (cy - wr.top) / Math.max(1, wr.height);
          const rDock = document.getElementById("dock-right");
          const dr = rDock && rDock.style.display !== "none" ? rDock.getBoundingClientRect() : null;

          if (pane === "browser" && dr && state.contextOpen && state.contextDock === "right" &&
              cx >= dr.left && cx <= dr.right && cy >= dr.top + dr.height * 0.42 && cy <= wr.bottom - 18 && ry < 0.86) {
            return {
              zone: "right-split",
              rect: { left: dr.left + 4, top: dr.top + Math.round(dr.height * 0.5), width: dr.width - 8, height: Math.round(dr.height * 0.5) - 4 },
            };
          }
          if (ry >= 0.74) {
            const h = Math.min(Math.round(wr.height * 0.42), 360);
            return { zone: "bottom", rect: { left: wr.left + 4, top: wr.bottom - h, width: wr.width - 8, height: h - 4 } };
          }
          if (ry <= 0.18) {
            const h = Math.min(Math.round(wr.height * 0.38), 320);
            return { zone: "top", rect: { left: wr.left + 4, top: wr.top + 4, width: wr.width - 8, height: h } };
          }
          if (rx <= 0.28) {
            const w = Math.min(Math.round(wr.width * 0.45), getEffectiveDrawerWidth());
            return { zone: "left", rect: { left: wr.left + 4, top: wr.top + 4, width: w, height: wr.height - 8 } };
          }
          const w = Math.min(Math.round(wr.width * 0.5), getEffectiveDrawerWidth());
          return { zone: "right", rect: { left: wr.right - w - 4, top: wr.top + 4, width: w, height: wr.height - 8 } };
        };

        const onMove = (ev) => {
          const dx = ev.clientX - startX;
          const dy = ev.clientY - startY;
          if (!dragging) {
            if (Math.hypot(dx, dy) < 6) return;
            dragging = true;
            document.body.classList.add("resizing-rail");
            if (liveBrowserIframe) liveBrowserIframe.style.pointerEvents = "none";
            previewEl = document.createElement("div");
            previewEl.className = "dock-drop-preview";
            document.body.appendChild(previewEl);
            chipEl = document.createElement("div");
            chipEl.className = "dock-drag-chip";
            chipEl.textContent = pane === "context"
              ? "Context"
              : ((state.browserPane.mode === "page" && state.browserPane.title) ? state.browserPane.title.slice(0, 22) : "New tab");
            document.body.appendChild(chipEl);
          }
          const hit = computeZone(ev.clientX, ev.clientY);
          dropZone = hit.zone;
          if (previewEl && hit.rect) {
            previewEl.style.left = `${Math.round(hit.rect.left)}px`;
            previewEl.style.top = `${Math.round(hit.rect.top)}px`;
            previewEl.style.width = `${Math.round(hit.rect.width)}px`;
            previewEl.style.height = `${Math.round(hit.rect.height)}px`;
          }
          if (chipEl) {
            chipEl.style.left = `${Math.round(ev.clientX + 12)}px`;
            chipEl.style.top = `${Math.round(ev.clientY + 12)}px`;
          }
        };

        const onEnd = () => {
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onEnd);
          window.removeEventListener("pointercancel", onEnd);
          if (previewEl) previewEl.remove();
          if (chipEl) chipEl.remove();
          document.body.classList.remove("resizing-rail");
          if (liveBrowserIframe) liveBrowserIframe.style.pointerEvents = "";
          if (dragging) setPaneDock(pane, dropZone);
        };

        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onEnd);
        window.addEventListener("pointercancel", onEnd);
      });
    });
    const bpUrlInput = document.getElementById("bp-url-input");
    const bpGoBtn = document.getElementById("bp-go-btn");
    if (bpUrlInput) {
      bpUrlInput.addEventListener("input", () => { state.browserPane.input = bpUrlInput.value; });
      bpUrlInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          browserPaneNavigate(bpUrlInput.value);
        }
      });
    }
    if (bpGoBtn) {
      bpGoBtn.addEventListener("click", () => browserPaneNavigate(bpUrlInput ? bpUrlInput.value : state.browserPane.input));
    }
    const bpBack = document.getElementById("bp-back-btn");
    if (bpBack) bpBack.addEventListener("click", () => browserApiCall("nav", { dir: "back" }, undefined, true));
    const bpFwd = document.getElementById("bp-fwd-btn");
    if (bpFwd) bpFwd.addEventListener("click", () => browserApiCall("nav", { dir: "forward" }, undefined, true));
    const bpReload = document.getElementById("bp-reload-btn");
    if (bpReload) bpReload.addEventListener("click", () => browserApiCall("nav", { dir: "reload" }, undefined, true));
    const bpNewTab = document.getElementById("bp-new-tab-btn");
    if (bpNewTab) {
      bpNewTab.addEventListener("click", () => {
        const nt = makeBrowserTabState();
        state.browserTabs.push(nt);
        state.activeBrowserTabIdx = state.browserTabs.length - 1;
        state.browserPane = nt;
        state.drawerTab = "browser";
        renderApp();
        const inp = document.getElementById("bp-url-input");
        if (inp) inp.focus();
      });
    }
    document.querySelectorAll("[data-browser-tab-idx]").forEach((el) => {
      el.addEventListener("click", (e) => {
        if (e.target && e.target.closest("[data-close-btab]")) return;
        const ti = Number(el.getAttribute("data-browser-tab-idx"));
        if (!Number.isNaN(ti) && state.browserTabs[ti]) {
          state.activeBrowserTabIdx = ti;
          state.browserPane = state.browserTabs[ti];
          state.drawerTab = "browser";
          renderApp();
        }
      });
    });
    document.querySelectorAll("[data-close-btab]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        const ti = Number(btn.getAttribute("data-close-btab"));
        if (state.browserTabs.length <= 1) {
          state.browserOpen = false;
          if (state.contextOpen) state.drawerTab = "context";
          renderApp();
          return;
        }
        state.browserTabs.splice(ti, 1);
        if (state.activeBrowserTabIdx >= state.browserTabs.length) {
          state.activeBrowserTabIdx = state.browserTabs.length - 1;
        }
        state.browserPane = state.browserTabs[state.activeBrowserTabIdx];
        renderApp();
      });
    });
    const bpTabReset = document.getElementById("bp-tab-reset-btn");
    if (bpTabReset) {
      bpTabReset.addEventListener("click", (e) => {
        e.stopPropagation();
        resetBrowserNewTab(true);
      });
    }
    const bpMoreBtn = document.getElementById("bp-more-btn");
    if (bpMoreBtn) {
      bpMoreBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        state.browserPane.moreOpen = !state.browserPane.moreOpen;
        renderApp();
      });
    }
    document.querySelectorAll("[data-bp-open-url]").forEach((b) => {
      b.addEventListener("click", () => browserPaneNavigate(b.getAttribute("data-bp-open-url")));
    });
    const bpInspToggle = document.getElementById("bp-inspect-toggle");
    if (bpInspToggle) {
      bpInspToggle.addEventListener("click", () => {
        state.browserPane.inspectMode = !state.browserPane.inspectMode;
        if (!state.browserPane.inspectMode) {
          state.browserPane.inspected = null;
          clearIframeInspectOverlay();
        }
        renderApp();
      });
    }
    const bpViewToggle = document.getElementById("bp-view-toggle");
    if (bpViewToggle) {
      bpViewToggle.addEventListener("click", () => {
        state.browserPane.moreOpen = false;
        state.browserPane.viewMode = state.browserPane.viewMode === "text" ? "visual" : "text";
        renderApp();
      });
    }
    const bpViewportImg = document.getElementById("bp-viewport-img");
    if (bpViewportImg) {
      bpViewportImg.addEventListener("click", (e) => {
        const rect = bpViewportImg.getBoundingClientRect();
        if (rect.width <= 0 || rect.height <= 0) return;
        const bp = state.browserPane;
        const vx = Math.round(((e.clientX - rect.left) / rect.width) * (bp.viewport.width || 1024));
        const vy = Math.round(((e.clientY - rect.top) / rect.height) * (bp.viewport.height || 768));
        if (bp.inspectMode) {
          browserApiCall("inspect", { x: vx, y: vy }, undefined, true);
        } else {
          browserApiCall("click", { x: vx, y: vy }, undefined, true);
        }
      });
      let wheelTimer = null;
      let wheelAcc = 0;
      bpViewportImg.addEventListener("wheel", (e) => {
        e.preventDefault();
        wheelAcc += e.deltaY;
        if (wheelTimer) clearTimeout(wheelTimer);
        wheelTimer = setTimeout(() => {
          const dy = Math.max(-1200, Math.min(1200, Math.round(wheelAcc)));
          wheelAcc = 0;
          wheelTimer = null;
          if (Math.abs(dy) > 4) browserApiCall("scroll", { dx: 0, dy }, undefined, true);
        }, 120);
      }, { passive: false });
    }
    const bpTypeInput = document.getElementById("bp-type-input");
    const bpTypeSend = document.getElementById("bp-type-send-btn");
    const sendBpType = async (submit) => {
      const txt = bpTypeInput ? bpTypeInput.value : state.browserPane.typeDraft;
      if (!txt && !submit) return;
      state.browserPane.typeDraft = "";
      await browserApiCall("type", { text: txt, submit: Boolean(submit) }, undefined, true);
    };
    if (bpTypeInput) {
      bpTypeInput.addEventListener("input", () => { state.browserPane.typeDraft = bpTypeInput.value; });
      bpTypeInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") { e.preventDefault(); sendBpType(true); }
      });
    }
    if (bpTypeSend) bpTypeSend.addEventListener("click", () => sendBpType(false));
    const bpInspClick = document.getElementById("bp-insp-click-btn");
    if (bpInspClick && state.browserPane.inspected) {
      bpInspClick.addEventListener("click", () => {
        const sel = state.browserPane.inspected && state.browserPane.inspected.selector;
        if (sel) browserApiCall("click", { selector: sel }, undefined, true);
      });
    }
    const bpInspClear = document.getElementById("bp-insp-clear-btn");
    if (bpInspClear) {
      bpInspClear.addEventListener("click", () => {
        state.browserPane.inspected = null;
        renderApp();
      });
    }
    document.querySelectorAll("[data-bp-click-sel]").forEach((b) => {
      b.addEventListener("click", () => browserApiCall("click", { selector: b.getAttribute("data-bp-click-sel") }, undefined, true));
    });
    const bpAttach = document.getElementById("bp-attach-btn");
    if (bpAttach) {
      bpAttach.addEventListener("click", () => {
        const bp = state.browserPane;
        const inspNote = bp.inspected
          ? `\nInspected element: <${bp.inspected.tag}> (${bp.inspected.selector}) text="${bp.inspected.text || ""}"${bp.inspected.href ? ` href="${bp.inspected.href}"` : ""}\n`
          : "";
        const snippet = `Page: ${bp.title} (${bp.url})${inspNote}\n${(bp.text || "").slice(0, 1800)}\n\nQuestion: `;
        setDraft(snippet);
        focusChatInput(true);
      });
    }
    const ctxCloseBtn = document.getElementById("ctx-close-btn");
    if (ctxCloseBtn) {
      ctxCloseBtn.addEventListener("click", () => {
        state.ctxOpen = false;
        renderApp();
      });
    }
    const setBtn = document.getElementById("toggle-settings-btn");
    if (setBtn) {
      setBtn.addEventListener("click", () => {
        state.settingsOpen = !state.settingsOpen;
        renderApp();
      });
    }
    const browsePill = document.getElementById("browse-toggle-pill");
    if (browsePill) {
      browsePill.addEventListener("click", () => {
        setBrowserToolEnabled(!state.browserToolEnabled);
      });
    }
    const browserToolToggle = document.getElementById("browser-tool-toggle");
    if (browserToolToggle) {
      browserToolToggle.addEventListener("change", () => {
        setBrowserToolEnabled(browserToolToggle.checked);
      });
    }
    const browserEvalToggle = document.getElementById("browser-eval-toggle");
    if (browserEvalToggle) {
      browserEvalToggle.addEventListener("change", () => {
        setBrowserEvalEnabled(browserEvalToggle.checked);
      });
    }
    document.querySelectorAll("[data-user-copy]").forEach((b) => {
      b.addEventListener("click", () => {
        const i = Number(b.getAttribute("data-user-copy"));
        const m = state.messages[i];
        if (!m) return;
        navigator.clipboard?.writeText(String(m.content || "")).then(() => {
          b.innerHTML = ICONS.check;
          setTimeout(() => { b.innerHTML = ICONS.copy; }, 1200);
        });
      });
    });
    document.querySelectorAll("[data-user-fork]").forEach((b) => {
      b.addEventListener("click", () => {
        if (state.streaming) return;
        const i = Number(b.getAttribute("data-user-fork"));
        if (!isFinite(i) || i < 0 || i >= state.messages.length) return;
        syncActiveChat();
        const endIdx = (i + 1 < state.messages.length && state.messages[i + 1].role === "assistant") ? i + 2 : i + 1;
        const cloned = serializeMessagesForStorage(state.messages.slice(0, endIdx));
        const id = `chat-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
        const entry = {
          id,
          title: makeChatTitle(cloned),
          model: state.selectedModel || "",
          draft: "",
          messages: cloned,
          updatedAt: Date.now(),
        };
        state.chats.unshift(entry);
        state.activeChatId = id;
        state.messages = cloned;
        state.attachedElements = [];
        if (Array.isArray(state.attachedImages)) state.attachedImages = [];
        setDraft("");
        state.queue = [];
        persistChats();
        showToast("Forked chat");
        renderApp();
        focusChatInput(true);
      });
    });
    document.querySelectorAll("[data-user-undo]").forEach((b) => {
      b.addEventListener("click", () => {
        if (state.streaming) return;
        const i = Number(b.getAttribute("data-user-undo"));
        const m = state.messages[i];
        if (!m) return;
        state.messages = state.messages.slice(0, i);
        state.attachedElements = Array.isArray(m.attachments) ? m.attachments.map((a) => ({ ...a })) : [];
        if (Array.isArray(m.images)) {
          state.attachedImages = m.images.map((im) => (typeof im === "string" ? im : { ...im }));
        } else if (Array.isArray(state.attachedImages)) {
          state.attachedImages = [];
        }
        setDraft(m.rawText != null ? String(m.rawText) : String(m.content || ""));
        state.queue = [];
        syncActiveChat();
        renderApp();
        focusChatInput(true);
      });
    });
    document.querySelectorAll("[data-copy-msg]").forEach((b) => {
      b.addEventListener("click", async () => {
        const idx = Number(b.getAttribute("data-copy-msg"));
        const msg = state.messages[idx];
        if (!msg) return;
        try {
          await navigator.clipboard.writeText(stripToolCallsForDisplay(msg.content));
          b.innerHTML = ICONS.check;
          setTimeout(() => { b.innerHTML = ICONS.copy; }, 1200);
        } catch {}
      });
    });
    const sysInput = document.getElementById("sys-prompt-input");
    if (sysInput) {
      sysInput.addEventListener("input", () => { state.systemPrompt = sysInput.value; });
    }
    const maxRange = document.getElementById("max-tok-range");
    const syncMaxTokSlider = (val) => {
      state.maxTokens = Number(val);
      const lbl = document.getElementById("max-tok-val");
      if (lbl) lbl.textContent = String(state.maxTokens);
      const wrap = document.getElementById("max-tok-slider");
      if (wrap && maxRange) {
        const min = Number(maxRange.min || 128);
        const max = Math.max(min + 1, Number(maxRange.max || 4096));
        const pct = Math.max(0, Math.min(100, ((state.maxTokens - min) / (max - min)) * 100));
        wrap.style.setProperty("--pct", `${pct.toFixed(2)}%`);
      }
      document.querySelectorAll("[data-max-tok-preset]").forEach((p) => {
        p.classList.toggle("active", Number(p.getAttribute("data-max-tok-preset")) === state.maxTokens);
      });
    };
    if (maxRange) {
      maxRange.addEventListener("input", () => syncMaxTokSlider(maxRange.value));
    }
    document.querySelectorAll("[data-max-tok-preset]").forEach((b) => {
      b.addEventListener("click", () => {
        const v = Number(b.getAttribute("data-max-tok-preset"));
        if (maxRange) maxRange.value = String(v);
        syncMaxTokSlider(v);
      });
    });
    document.querySelectorAll(".copy-code-btn").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(b.getAttribute("data-code") || "");
          b.textContent = "Copied";
          setTimeout(() => { b.textContent = "Copy"; }, 1200);
        } catch {}
      });
    });

    document.querySelectorAll("[data-console-tab]").forEach((b) => {
      b.addEventListener("click", () => {
        state.consoleTab = b.getAttribute("data-console-tab");
        renderApp();
      });
    });
    document.querySelectorAll("[data-log-filter]").forEach((b) => {
      b.addEventListener("click", () => {
        state.logFilter = b.getAttribute("data-log-filter");
        renderApp();
      });
    });

    document.querySelectorAll("[data-req-id]").forEach((row) => {
      row.addEventListener("click", () => {
        state.selectedReqId = Number(row.getAttribute("data-req-id"));
        renderApp();
      });
    });
  }

  document.addEventListener("click", (e) => {
    let dirty = false;
    if (state.popoverOpen && !e.target.closest(".model-wrap")) {
      state.popoverOpen = false;
      state.modelFilter = "";
      dirty = true;
    }
    if (state.settingsOpen && !e.target.closest(".settings-drawer") && !e.target.closest("#toggle-settings-btn")) {
      state.settingsOpen = false;
      dirty = true;
    }
    if (state.browserPane.moreOpen && !e.target.closest(".bp-more-wrap")) {
      state.browserPane.moreOpen = false;
      dirty = true;
    }
    if (dirty) renderApp();
  });

  setInterval(() => {
    if (document.hidden || state.navBusy) return;
    const comp = state.page.component;
    if (comp === "Console") {
      Inertia.reload(["telemetry", "models", "logs"], true);
    } else if (comp === "Requests") {
      Inertia.reload(["telemetry", "models", "requests"], true);
    } else if (comp === "Chat" && !state.streaming && !state.popoverOpen) {
      Inertia.reload(["telemetry", "models"], true);
    }
  }, 2500);

  document.title = `llama.goose — ${state.page.component}`;
  renderApp();
})();
