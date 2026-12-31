// serve/web/app.js - the Strata web app: Chat, Monitor, About. No framework, no network beyond this server.
// The Monitor tab rebuilds PR #22's dashboard idea (code-martin) on the server's own /metrics.
"use strict";

const $ = (id) => document.getElementById(id);
const SPRITE = "web/sprite.svg";
const icon = (name, cls = "st-icon") => `<svg class="${cls}" aria-hidden="true"><use href="${SPRITE}#i-${name}"/></svg>`;
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const fmt = (n, d = 0) => (n == null || Number.isNaN(n) ? "–" : Number(n).toLocaleString(undefined, {maximumFractionDigits: d, minimumFractionDigits: d}));
const kfmt = (n) => (n == null ? "–" : n >= 1000 ? `${fmt(n / 1000, n >= 10000 ? 0 : 1)}k` : fmt(n));
// a rate readout: one shape for every speed, so the input and the output numbers read as a pair
const ratefmt = (n) => (n == null ? "–" : n >= 1000 ? kfmt(n) : fmt(n, n < 100 ? 1 : 0));
// a context size: 32768 -> "32K" (powers of two), else like kfmt
const ctxfmt = (n) => (n && n % 1024 === 0 ? `${fmt(n / 1024)}K` : kfmt(n));
const gb = (b, d = 1) => (b == null ? "–" : fmt(b / 1073741824, d));   // memory: binary GB, as Windows shows it

const store = {
  get(k, d) { try { const v = localStorage.getItem("strata." + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
  set(k, v) { try { localStorage.setItem("strata." + k, JSON.stringify(v)); return true; } catch (e) { return false; } },
};

// ------------------------------------------------------------------ toasts
function toast(kind, title, text = "", ms = 3500, action = null) {
  const names = {info: "info", success: "check", warn: "warning", error: "error"};
  const el = document.createElement("div");
  el.className = `st-toast st-toast--${kind}`;
  el.innerHTML = `${icon(names[kind] || "info")}<div><div class="st-toast__title"></div><div class="t-text"></div></div>`;
  el.querySelector(".st-toast__title").textContent = title;
  el.querySelector(".t-text").textContent = text;
  if (action) {
    const b = document.createElement("button");
    b.className = "st-btn st-btn--secondary";
    b.style.height = "32px";
    b.style.marginLeft = "auto";
    b.textContent = action.label;
    b.onclick = () => { action.run(); el.remove(); };
    el.appendChild(b);
  }
  $("toasts").appendChild(el);
  setTimeout(() => el.remove(), ms);
}

async function copyText(text, btn) {
  try {
    await navigator.clipboard.writeText(text);
  } catch (e) {                                   // http on another host: no async clipboard
    const ta = document.createElement("textarea");
    ta.value = text; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove();
  }
  if (btn) {
    const use = btn.querySelector("use");
    use.setAttribute("href", `${SPRITE}#i-check`);
    setTimeout(() => use.setAttribute("href", `${SPRITE}#i-copy`), 1500);
  }
  toast("success", tr("toast.copied", "Copied to clipboard"), "", 1800);
}

// ------------------------------------------------------------------ theme and tabs
// the system's theme until the user picks one (only a click is saved)
function setTheme(t, save) {
  document.documentElement.dataset.theme = t;
  if (save) try { localStorage.setItem("strata.theme", t); } catch (e) { /* ignore */ }
  $("theme-icon").setAttribute("href", `${SPRITE}#i-${t === "dark" ? "sun" : "moon"}`);
  $("dark-toggle").setAttribute("aria-checked", String(t === "dark"));
  refreshPreviews();                                  // the preview frames carry the page's colours
}
const flipTheme = () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark", true);
$("theme-btn").onclick = flipTheme;
$("dark-toggle").onclick = flipTheme;
setTheme(document.documentElement.dataset.theme || "light", false);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (e) => {
  let saved = null;
  try { saved = localStorage.getItem("strata.theme"); } catch (err) { /* ignore */ }
  if (!saved && document.documentElement.dataset.ui !== "modern") setTheme(e.matches ? "dark" : "light", false);
});

let tab = "chat";
function showTab(name) {
  tab = ["chat", "images", "monitor", "about"].includes(name) ? name : "chat";
  document.documentElement.dataset.tab = tab;   // the modern skin lifts the Monitor and Settings above the header band
  for (const b of document.querySelectorAll(".st-tab")) b.setAttribute("aria-selected", String(b.dataset.tab === tab));
  for (const v of ["chat", "images", "monitor", "about"]) $(`view-${v}`).hidden = v !== tab;
  if (tab === "images") $("img-prompt").focus();
  if (location.hash.slice(1) !== tab) history.replaceState(null, "", location.pathname + location.search + (tab === "chat" ? "" : `#${tab}`));
  if (tab === "chat") { $("input").focus({preventScroll:true}); scheduleChatLayout(true); }
  else if ($("browser-mcp-card").open) $("browser-mcp-card").close();
  if (tab === "monitor") loadMcp();
  if (tab === "about") loadConfig();
  if (lastMetrics) render(lastMetrics);
}
for (const b of document.querySelectorAll(".st-tab")) b.onclick = () => showTab(b.dataset.tab);
window.addEventListener("hashchange", () => showTab(location.hash.slice(1)));

// ------------------------------------------------------------------ server access
let apiKey = store.get("apikey", "");
function headers(json = false) {
  const h = {};
  if (apiKey) h.Authorization = "Bearer " + apiKey;
  if (json) h["Content-Type"] = "application/json";
  return h;
}
$("api-key").value = apiKey;
function saveApiKey(notify = false) {
  apiKey = $("api-key").value.trim();                // usable even when browser storage is blocked or full
  const saved = store.set("apikey", apiKey);
  if (notify) {
    if (saved) toast("success", tr("apikey.saved", "API key saved"), tr("apikey.savedNote", "Kept in this browser only."));
    else toast("warn", tr("apikey.pageOnly", "API key used for this page only"), tr("apikey.pageOnlyNote", "Browser storage is unavailable. Enter it again after reloading."));
  }
}
$("api-key").oninput = () => saveApiKey();
$("api-key").onchange = () => saveApiKey(true);

let health = {model: "strata", images: false, max_context: 0};
// the texts that depend on what this server offers: the empty chat's line and the attach button's hint
function renderEmptyChat() {
  $("attach-btn").title = health.images ? tr("composer.attachPictures", "Attach a text file or a picture (or drop it here)")
                                        : tr("composer.attach", "Attach a text file (or drop it here)");
  $("chat-empty-sub").textContent = settings.mcp !== false && StrataBrowserMcp.snapshot().tools.length ? tr("bm.externalNote", "{model} runs on this PC. Connected MCP tools may send data to external servers.", {model: health.model}) : tr("chat.emptyModel", "{model} runs on this PC. Nothing leaves it.", {model: health.model});
}
async function loadHealth() {
  try {
    health = await (await fetch("health")).json();
    applySamplingFamily(health.arch);
    applyThinkingLevels(health.efforts);
    document.dispatchEvent(new Event("strata:health"));
    renderEmptyChat();
    $("tab-btn-images").hidden = !health.image_generation;
    if (location.hash === "#images" && health.image_generation) showTab("images");
  } catch (e) {
    setTimeout(loadHealth, 2000);
  }
}

// ------------------------------------------------------------------ Monitor
function metricLabel(label) {
  switch (label) {
    case "Speed": return tr("ui.speed", "Speed");
    case "GPU load": return tr("ui.gpu_load", "GPU load");
    case "GPU temp": return tr("ui.gpu_temp", "GPU temp");
    case "Power": return tr("ui.power", "Power");
    case "Disk read": return tr("ui.disk_read", "Disk read");
    default: return label;
  }
}
const METRICS = [
  {key: "speed", label: "Speed", icon: "gauge", unit: "t/s", series: "tok_s"},
  {key: "gpu", label: "GPU load", icon: "gpu", unit: "%", series: "gpu_util", max: 100, dial: true},
  {key: "vram", label: "VRAM", icon: "layers", unit: "GB", series: "gpu_mem_used", dial: true},
  {key: "temp", label: "GPU temp", icon: "thermometer", unit: "°C", series: "gpu_temp", tone: "warn", dial: true},
  {key: "power", label: "Power", icon: "bolt", unit: "W", series: "gpu_power", dial: true},
  {key: "pcie", label: "PCIe", icon: "link", unit: "", series: "gpu_pcie_rx_mb", tone: "info"},
  {key: "cpu", label: "CPU", icon: "cpu", unit: "%", series: "cpu", max: 100, dial: true},
  {key: "disk", label: "Disk read", icon: "disk", unit: "MB/s", series: "disk_read_mb", tone: "info"},
];
// each card carries a dial and a graph with a toggle; the choice is kept per card (strata.metricView)
const mview = (() => { try { return JSON.parse(localStorage.getItem("strata.metricView") || "{}") || {}; } catch (e) { return {}; } })();
const viewOf = (m) => (mview[m.key] === "dial" || mview[m.key] === "graph" ? mview[m.key] : m.dial ? "dial" : "graph");
$("metrics").innerHTML = METRICS.map((m) => `
  <div class="st-card metric-card${m.key === "speed" ? "" : ` is-${viewOf(m)}`}" data-m="${m.key}"><div class="st-metric">
    ${m.key === "speed" ? "" : `<canvas class="gauge" data-g="${m.key}" role="img" aria-label="${esc(m.label)}"></canvas>
    <button type="button" class="mview" data-m="${m.key}" aria-label="${viewOf(m) === "dial" ? tr("ui.show_as_a_graph", "Show as a graph") : tr("ui.show_as_a_dial", "Show as a dial")}" title="${viewOf(m) === "dial" ? tr("ui.show_as_a_graph", "Show as a graph") : tr("ui.show_as_a_dial", "Show as a dial")}"><svg class="mv-graph" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3.5 18.5l5-6.5 4 3 4-8.5 4 5.5"/></svg><svg class="mv-dial" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4.5 18a8.5 8.5 0 1 1 15 0"/><path d="M12 14.5l3.6-5"/><circle cx="12" cy="14.5" r="1.3" fill="currentColor"/></svg></button>`}
    <span class="st-metric__label">${icon(m.icon, "st-icon st-icon--sm")}<span class="metric-label-text">${esc(metricLabel(m.label))}</span></span>
    ${m.key === "speed" ? `<div class="speed-values">
      <div><span class="st-metric__value" id="mv-speed">-</span><span class="st-metric__sub" id="ms-speed">Decode</span></div>
      <div class="speed-prefill"><span class="st-metric__value" id="mv-prefill">-</span><span class="st-metric__sub" id="ms-prefill">Prefill</span></div>
    </div>` : `<span class="st-metric__value" id="mv-${m.key}">–</span>
    <span class="st-metric__sub" id="ms-${m.key}"></span>`}
    <svg class="st-metric__spark" id="sp-${m.key}" viewBox="0 0 100 32" preserveAspectRatio="none"${m.tone ? ` data-tone="${m.tone}"` : ""}>
      <path class="area" fill="currentColor" opacity=".12"/><path class="line" fill="none" stroke="currentColor"
      stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>
      ${m.key === "speed" ? `<g id="sp-prefill" class="speed-prefill"><path class="area" fill="currentColor" opacity=".12"/>
        <path class="line" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"
        stroke-linecap="round" vector-effect="non-scaling-stroke"/></g>` : ""}</svg>
  </div></div>`).join("");

function spark(id, values, max) {
  const svg = $(id);
  if (window.StrataSpark) return StrataSpark(svg, values, max);
  const v = (values || []).slice(-60).map((x) => (x == null ? 0 : x));
  if (v.length < 2) { svg.querySelector(".line").setAttribute("d", ""); svg.querySelector(".area").setAttribute("d", ""); return; }
  const top = Math.max(max || 0, ...v, 1);
  const pts = v.map((x, i) => [(i / (v.length - 1)) * 100, 30 - (x / top) * 26]);
  const line = pts.map((p, i) => `${i ? "L" : "M"}${p[0].toFixed(2)},${p[1].toFixed(2)}`).join("");
  svg.querySelector(".line").setAttribute("d", line);
  svg.querySelector(".area").setAttribute("d", `${line}L100,32L0,32Z`);
}
function setMetric(key, value, unit, sub) {
  const number = $(`mv-${key}`);
  const html = value == null ? "–" : `${esc(value)}${unit ? `<small>${esc(unit)}</small>` : ""}`;
  if (number._formatted !== html) { number.innerHTML = html; number._formatted = html; }
  const caption = $(`ms-${key}`);
  if (caption.textContent !== (sub || "")) caption.textContent = sub || "";
}

// the poll: the requests table's span, and the timeline rows since the page's newest (tl_after) of this run (tl_base)
function metricsUrl() {
  // The hour of token history is only for the Monitor's throughput chart; another tab
  // asks for the minute and saves the payload.
  const q = [reqShowAll ? "requests=all" : "", tl.after != null && tl.base != null ? `tl_after=${tl.after}&tl_base=${tl.base}` : "",
             tab === "monitor" ? "" : "hist=short"];
  const s = q.filter(Boolean).join("&");
  return s ? `metrics?${s}` : "metrics";
}
let lastMetrics = null, metricsFailures = 0, keyWarned = false, mcpTick = 0;
let metricsEpoch = 0;
// After Load or Unload returns, a poll that started earlier can still say the opposite. Hold the POST's state until a later
// poll agrees, or until the first poll that started after the POST arrives. (PR #3550 by sakuumomo)
let metricsHold = null;
let reqShowAll = false;   // the Monitor's request table: the last 12, or every one the server keeps (issue #35)
function metricsAgree(live, state) {
  const s = (live && live.state) || "";
  if (state === "unloaded") return s === "unloaded";
  return s !== "" && s !== "unloaded";
}
async function poll() {
  const epoch = ++metricsEpoch;
  try {
    const r = await fetch(metricsUrl(), {headers: headers()});
    if (r.status === 401) {
      setPill("error", tr("pill.keyNeeded", "API key needed"));
      if (!keyWarned) { keyWarned = true; toast("warn", tr("pill.keyNeeded", "API key needed"), tr("toast.keyAbout", "This server needs a key: add it under About > Settings."), 6000); }
    } else if (r.ok) {
      const m = await r.json();
      if (metricsHold && epoch <= metricsHold.after && !metricsAgree(m.live, metricsHold.state)) {
        setTimeout(poll, 1000);
        return;
      }
      if (metricsHold && (metricsAgree(m.live, metricsHold.state) || epoch > metricsHold.after)) metricsHold = null;
      lastMetrics = m;
      metricsFailures = 0;
      render(lastMetrics);
    } else {
      throw new Error(`HTTP ${r.status}`);
    }
  } catch (e) {
    if (++metricsFailures === 3) setPill("error", tr("pill.unreachable", "Server not reachable"));
  }
  if (tab === "monitor" && ++mcpTick % 10 === 0) loadMcp();       // server states change rarely: every 10 s
  setTimeout(poll, 1000);
}

function setPill(state, text) {
  $("pill").dataset.state = state === "error" ? "queued" : state;
  $("pill-text").textContent = text;
  // a poll re-sets the sentence every second; refit only when its text changed
  if (text !== lastPillText) { lastPillText = text; fitHeader(); }
}
let lastPillText = null;
// The pill's sentence is the first thing the header row can spare when it runs out of room.
function fitHeader() {
  const header = document.querySelector(".st-header");
  if (!header) return;
  header.classList.remove("st-header--clip");
  if (header.scrollWidth > header.clientWidth) header.classList.add("st-header--clip");
}
window.addEventListener("resize", fitHeader);

// ------------------------------------------------------------------ Load / Unload (POST /load, /unload: the header button)
// Metrics stay "unloaded" until the engine is READY, so a turn or an image job on this page has to paint Loading itself.
// modelOp covers the button's own POST, which returns before the next poll can agree.
let modelOp = null;
let imageBusy = false;
function pageBusy() { return busy != null || imageBusy; }
// "generating an image" is the job a refresh can see. imageBusy is this page's POST before that phase is published. A chat
// phase already on the metrics wins, because Stop still stops that reply.
function imageLive(live) {
  if (live && live.phase === "generating an image") return true;
  const state = live && live.state;
  if (state === "reading" || state === "generating") return false;
  return imageBusy;
}
function paintLive() { if (lastMetrics) render(lastMetrics); }
function turnBlocksUnload(live) {
  const state = (live && live.state) || "";
  return pageBusy() || state === "reading" || state === "generating" || (live && live.queued > 0);
}
function setModelButton(text, title, disabled) {
  const btn = $("unload-btn");
  if (btn.textContent === text && btn.title === title && btn.disabled === disabled) return;
  btn.textContent = text; btn.title = title; btn.disabled = disabled;
  fitHeader();
}
function modelButton(live) {
  if (modelOp === "load") return setModelButton(tr("model.loading", "Loading…"), tr("model.loadingTitle", "The model is loading"), true);
  if (modelOp === "unload") return setModelButton(tr("model.unloading", "Unloading…"), tr("model.unloadingTitle", "The model is unloading"), true);
  const state = (live && live.state) || "";
  const metricsBusy = state === "reading" || state === "generating" || (live && live.queued > 0);
  const imageNow = imageLive(live);
  const unload = tr("model.unload", "Unload");
  if (state === "unloaded") {
    if (imageNow) return setModelButton(tr("model.loading", "Loading…"), tr("model.imageLoading", "An image is already loading the model"), true);
    if (pageBusy()) return setModelButton(tr("model.loading", "Loading…"), tr("model.replyLoading", "A reply is already loading the model"), true);
    return setModelButton(tr("model.load", "Load"), tr("model.loadTitle", "Load the model now. A message also loads it."), false);
  }
  if (imageNow) return setModelButton(unload, tr("model.imageBusy", "An image is generating. It finishes on its own."), true);
  if (!state) return setModelButton("…", tr("model.waiting", "Waiting for the server"), true);
  if (metricsBusy || pageBusy()) return setModelButton(unload, tr("model.stopFirst", "Stop the reply, then unload"), true);
  return setModelButton(unload, tr("model.unloadTitle", "Unload the model and free the GPU"), false);
}
$("unload-btn").onclick = async () => {
  if (modelOp) return;
  const live = (lastMetrics && lastMetrics.live) || {};
  const loading = live.state === "unloaded";
  const busyCopy = (sample, stillLoading) => stillLoading
    ? (imageLive(sample) ? tr("model.imageLoadingDot", "An image is already loading the model.") : tr("model.replyLoadingDot", "A reply is already loading the model."))
    : (imageLive(sample) ? tr("model.imageBusy", "An image is generating. It finishes on its own.") : tr("model.stopFirstDot", "Stop the reply, then unload."));
  if (loading ? pageBusy() : turnBlocksUnload(live)) {
    toast("warn", tr("model.busy", "Model is busy"), busyCopy(live, loading));
    return;
  }
  if (!loading && !confirm(tr("model.confirmUnload", "Unload the model and free the GPU? Load, or the next message, brings it back."))) return;
  // confirm() blocks the poll. Yield so a sample that arrived during the dialog is applied. A confirmed Unload stays an unload.
  if (!loading) {
    modelOp = "unload";
    modelButton(live);
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
  const now = (lastMetrics && lastMetrics.live) || {};
  const loadingNow = loading;
  if (loadingNow ? pageBusy() : turnBlocksUnload(now)) {
    modelOp = null;
    if (lastMetrics) render(lastMetrics); else modelButton(now);
    toast("warn", tr("model.busy", "Model is busy"), busyCopy(now, loadingNow));
    return;
  }
  modelOp = loadingNow ? "load" : "unload";
  modelButton(now);
  if (loadingNow) toast("info", tr("model.loadingToast", "Loading the model"), tr("model.fewMinutes", "This can take a few minutes."));
  const remember = (state) => {
    if (!lastMetrics) lastMetrics = {};
    lastMetrics.live = Object.assign({}, lastMetrics.live, {state, queued: 0});
    metricsHold = {state, after: metricsEpoch};
  };
  try {
    const r = await fetch(loadingNow ? "load" : "unload", {method: "POST", headers: headers(true), body: "{}"});
    let body = {};
    try { body = await r.json(); } catch (e) { /* the connection dropped */ }
    const status = body.status || "";
    const msg = (body.error && body.error.message) ||
                (r.status === 401 ? tr("toast.keyAbout2", "API key needed: add it under About > Settings.") : tr("toast.httpAnswer", "The server answered HTTP {code}.", {code: r.status}));
    const failTitle = loadingNow ? tr("model.loadFailed", "Load failed") : tr("model.unloadFailed", "Unload failed");
    if (loadingNow) {
      if (r.ok && status === "loaded") {
        remember("idle");
        toast("success", tr("model.loaded", "Model loaded"), tr("model.gpuInUse", "The GPU is in use."));
      } else {
        toast("error", failTitle, msg);
      }
    } else if (status === "unloaded" || status === "not loaded") {
      remember("unloaded");
      toast(status === "unloaded" ? "success" : "info",
            status === "unloaded" ? tr("model.unloaded", "Model unloaded") : tr("model.alreadyUnloaded", "Already unloaded"),
            tr("model.gpuFree", "The GPU is free. Load, or the next message, brings it back."));
    } else if (r.status === 409 || status === "busy") {
      let sample = (lastMetrics && lastMetrics.live) || {};
      try {
        const mr = await fetch("metrics", {headers: headers()});
        if (mr.ok) {
          const m = await mr.json();
          if (m && m.live) { sample = m.live; lastMetrics = m; }
        }
      } catch (e) { /* the 409 body has no phase */ }
      toast("warn", tr("model.busy", "Model is busy"), imageLive(sample)
        ? tr("model.imageBusy", "An image is generating. It finishes on its own.") : tr("model.stopFirstDot", "Stop the reply, then unload."));
    } else if (status === "unsupported") {
      toast("error", tr("model.unsupported", "Unload is not available"), "");
    } else {
      toast("error", failTitle, msg);
    }
  } catch (e) {
    toast("error", loadingNow ? tr("model.loadFailed", "Load failed") : tr("model.unloadFailed", "Unload failed"), tr("model.noAnswer", "The server did not answer."));
  } finally {
    modelOp = null;
    if (lastMetrics) render(lastMetrics); else modelButton({});
  }
};

function render(m) {
  const live = m.live || {}, hw = m.hardware || {}, st = m.hardware_static || {}, eng = m.engine || {}, h = m.history || {};
  const last = (m.requests || [])[0];
  // the header pill. modelOp and a local load win over "N queued": with parallel requests, queued stays up through
  // ensure_loaded(), and metrics stay "unloaded" until the engine is READY. An image POST in that window is still a load.
  const localLoad = live.state === "unloaded" && (busy != null || imageBusy);
  if (modelOp === "load") {
    setPill("idle", tr("model.loading", "Loading…"));
  } else if (modelOp === "unload") {
    setPill("idle", tr("model.unloading", "Unloading…"));
  } else if (localLoad) {
    setPill("idle", tr("model.loading", "Loading…"));
  } else if (imageLive(live)) {
    setPill("reading", tr("pill.image", "Generating image…"));
  } else if (live.state === "reading") {
    const pct = live.prompt_total ? Math.round((100 * live.prompt_read) / live.prompt_total) : null;
    setPill("reading", pct != null ? tr("pill.readingPct", "Reading prompt · {pct}%", {pct}) : tr("pill.reading", "Reading prompt"));
  } else if (live.state === "generating") {
    setPill("generating", tr("pill.generating", "Generating · {rate} tok/s", {rate: fmt(live.tok_s, 1)}));
  } else if (live.state === "unloaded") {
    setPill("idle", tr("pill.unloaded", "Unloaded"));
  } else {
    setPill("idle", tr("pill.idle", "Idle"));
  }
  modelButton(live);
  if (!modelOp && !localLoad && live.queued > 0) setPill("queued", tr("pill.queued", "{n} queued", {n: live.queued}));
  if (tab === "monitor") renderMonitor(live, hw, st, eng, h, last, m.requests || [], m.totals, m.requests_kept);
  if (tab === "monitor") renderConvCache(m.conversation_cache);
  if (tab === "monitor") renderResidency(m.residency);
  if (tab === "monitor") renderTimeline(m.timeline);
  if (tab === "about") renderAbout(eng, hw, st);
  // the Monitor's recorder (recorder.js) draws from the same poll: the raw histories, the live state, the numbers the cards just got
  document.dispatchEvent(new CustomEvent("strata:metrics", {detail: {m, live, hw, st, eng, h, last}}));
}

// #596: the conversation cache - the prompt's state the engine keeps between requests (always), and the whole
// conversations it parks in RAM when "--conversation-cache-mib N" is in the run config's args (opt-in)
function since(t) {
  if (!t) return "";
  const s = Math.max(0, Date.now() / 1000 - t);
  return s < 60 ? "just now" : s < 3600 ? `${fmt(s / 60)} min ago` : `${fmt(s / 3600, 1)} h ago`;
}
function renderConvCache(c) {
  $("cc-card").hidden = !c;
  if (!c) return;                                  // an older server
  const pct = (a, b) => (b ? `${Math.min(100, (100 * a) / b)}%` : "0%");
  $("cc-bars").hidden = !c.enabled;
  if (c.enabled) {
    $("cc-slots-text").textContent = `${fmt(c.parked)} / ${fmt(c.slots)}`;
    $("cc-slots-bar").style.width = pct(c.parked, c.slots);
    const budget = c.budget_mib * 1048576;
    $("cc-mem-text").textContent = `${gb(c.bytes)} / ${gb(budget)} GB`;
    $("cc-mem-bar").style.width = pct(c.bytes, budget);
  }
  $("cc-sum").textContent = c.requests ? tr("ui.n_of_total_requests_reused_part_of_their_prompt", "{n} of {total} requests reused part of their prompt", {n: fmt(c.requests_reused), total: fmt(c.requests)}) : "";
  const share = c.prompt_tokens ? ` (${fmt((100 * c.reused_tokens) / c.prompt_tokens)}% of all prompt tokens)` : "";
  const event = c.last_event ? `${c.last_event === "parked" ? "Parked" : "Restored"} ${fmt(c.last_tokens)} tokens, ${since(c.last_at)}` : null;
  facts($("cc-facts"), [
    [tr("ui.last_request", "Last request"), c.last_prompt != null ? `${fmt(c.last_reused || 0)} of ${fmt(c.last_prompt)} prompt tokens reused` : null],
    [tr("ui.reused_since_start", "Reused since start"), c.requests ? `${fmt(c.reused_tokens)} tokens${share}` : null],
    [tr("ui.parked_restored", "Parked / restored"), c.enabled ? `${fmt(c.parks)} / ${fmt(c.restores)}${c.evictions ? ` · ${fmt(c.evictions)} evicted` : ""}` : null],
    [tr("ui.last_switch", "Last switch"), c.enabled ? event : null],
  ]);
  $("cc-note").textContent = c.enabled
    ? "A request that continues a parked conversation gets its state back instead of reading it again; the oldest goes when the slots or the memory are full."
    : "The engine keeps the last conversation's state, so a follow-up reads only what is new. To keep several conversations (agents taking turns), add \"--conversation-cache-mib\", \"8192\" to the run config's args (docs/DETAILS.md).";
}

// the experts held in VRAM, from the engine's swap round: rows[layer][expert] is '0' not resident, '1' resident and idle, '2' used, '3' hot.
// The layers and experts counts come from the data (DeepSeek: 40 x 384, Qwen: 48 x 512), so nothing here is a constant.
function renderResidency(r) {
  const card = $("res-card");
  card.hidden = !r || !Array.isArray(r.rows) || !r.rows.length;
  if (card.hidden) return;                         // an older engine, no swap round yet, or a stale file
  const routed = Array.isArray(r.routed_layers) ? r.routed_layers.filter(l => Number.isInteger(l) && l >= 0 && l < r.rows.length) : null;
  const layerIds = routed && routed.length ? routed : r.rows.map((_, i) => i);
  const canvas = $("res-canvas"), n = r.experts, rows = layerIds.map(l => r.rows[l]), L = rows.length;
  // one layer = a block of bw x bh cells (512 experts: 32 x 16), the blocks tiled bcols across with a 1-cell gap: every expert is a square
  const bw = n % 32 === 0 ? 32 : Math.ceil(Math.sqrt(n)), bh = Math.ceil(n / bw);
  const bcols = routed && L === 28 ? 7 : Math.min(L, 8), brows = Math.ceil(L / bcols);
  const cw = bcols * bw + (bcols - 1), ch = brows * bh + (brows - 1);
  if (canvas.width !== cw || canvas.height !== ch) { canvas.width = cw; canvas.height = ch; }
  const total = routed ? L * n : r.layers * r.experts;
  const capacity = Array.isArray(r.slots) ? layerIds.reduce((sum, l) => sum + (+r.slots[l] || 0), 0) : 0;
  $("res-sum").textContent = `${fmt(r.resident)} of ${fmt(total)} experts · ${fmt(r.swaps)} swaps in ${fmt(r.round)} rounds${r.quality_swaps ? ` (${fmt(r.quality_swaps)} for quality)` : ""}` +
    (routed ? ` · ${L} MoE layers${capacity ? ` · ${fmt(r.resident)}/${fmt(capacity)} slots filled` : ""}` : "");
  const note = $("res-card").querySelector(".res-note");
  if (note) {
    if (routed) {
      if (!note._standardText) note._standardText = note.textContent;
      note.textContent = `Only routed MoE layers are shown (${r.rows.length - L} non-MoE layers omitted). Colors reflect actual GPU selections since the previous snapshot; hover for layer and expert IDs.`;
    } else if (note._standardText) {
      note.textContent = note._standardText;
      delete note._standardText;
    }
  }
  if (!routed) canvas.title = "";
  canvas.onmousemove = routed ? (ev) => {
    const rect = canvas.getBoundingClientRect();
    const x = Math.floor((ev.clientX - rect.left) * cw / rect.width), y = Math.floor((ev.clientY - rect.top) * ch / rect.height);
    const l = Math.floor(y / (bh + 1)) * bcols + Math.floor(x / (bw + 1));
    const ex = (y % (bh + 1)) * bw + x % (bw + 1);
    if (l >= L || x % (bw + 1) >= bw || y % (bh + 1) >= bh || ex >= n) { canvas.title = ""; return; }
    const code = rows[l][ex], state = ({"0":"not in VRAM","1":"resident, idle","2":"resident, used","3":"resident, hot","8":"RAM"})[code] || "VRAM";
    canvas.title = `Layer ${layerIds[l]} · expert ${ex} · ${state}`;
  } : null;
  const root = document.documentElement;
  const signature = [root.dataset.theme, root.dataset.palette, n, ...layerIds, ...rows].join("|");
  if (canvas._signature === signature) return;
  canvas._signature = signature;
  const css = getComputedStyle(root);
  const tone = (name, fallback) => {                // "#rrggbb" of a token, drawn into an ImageData
    const v = css.getPropertyValue(name).trim();
    const m = /^#([0-9a-f]{6})$/i.exec(v) || /^#([0-9a-f]{6})$/i.exec(fallback);
    const x = parseInt(m[1], 16);
    return [(x >> 16) & 255, (x >> 8) & 255, x & 255];
  };
  const bg = tone("--st-surface-2", "#f7f7f7"), acc = tone("--st-accent", "#10b981"), hot = tone("--st-accent-hover", "#0c8a60");
  const surf = tone("--st-surface", "#ffffff");
  const idle = acc.map((c, i) => Math.round(0.28 * c + 0.72 * surf[i]));
  const mix = (a, f) => a.map((c, i) => Math.round(f * c + (1 - f) * surf[i]));
  const info = tone("--st-info", "#0f97ff"), warn = tone("--st-warn", "#e39b0b"), muted = tone("--st-ink-muted", "#6f6f6f");
  // 0 drive only, 1-3 on the card (idle / used / hot), 4 masked, 5 soft-masked by the balance, 6 kept fast by it, 7 in a ring slot,
  // 8 in the RAM store (the DeepSeek engine's states beside the card, 6 Nov; an engine that writes only 0-3 draws as before)
  const colors = [bg, idle, acc, hot, mix(muted, 0.55), mix(warn, 0.45), mix(info, 0.45), info, mix(muted, 0.18)];
  const seen = new Set();
  rows.forEach((row) => { for (let e = 0; e < row.length; e++) seen.add(row.charCodeAt(e) - 48); });
  document.querySelectorAll("#res-card [data-code]").forEach((el) => { el.hidden = !seen.has(Number(el.dataset.code)); });
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(cw, ch);
  const gap = tone("--st-line", "#e5e7eb");           // the 1-cell gaps between the layers' blocks
  for (let i = 0; i < cw * ch; i++) {
    img.data[i * 4] = gap[0]; img.data[i * 4 + 1] = gap[1]; img.data[i * 4 + 2] = gap[2]; img.data[i * 4 + 3] = 255;
  }
  rows.forEach((row, l) => {
    const x0 = (l % bcols) * (bw + 1), y0 = Math.floor(l / bcols) * (bh + 1);
    for (let e = 0; e < n; e++) {
      const c = colors[row.charCodeAt(e) - 48] || bg, o = ((y0 + Math.floor(e / bw)) * cw + x0 + (e % bw)) * 4;
      img.data[o] = c[0]; img.data[o + 1] = c[1]; img.data[o + 2] = c[2]; img.data[o + 3] = 255;
    }
  });
  ctx.putImageData(img, 0, 0);
}

// the decode timeline: a scrolling view of the engine's host times, one buffer a second from /metrics (layers: [window, layer, tokens,
// demand reads, CPU jobs, doorbell, plan published, quantise, reads start, reads done, jobs ready, CPU done] in us after the run's
// base; reads: [I/O thread, layer, demand, start, end]; gaps: [at, windows lost]).  The server keeps the last 15 s.  While following,
// the right edge is the engine's clock (set by each poll, moved every frame); a drag, a wheel or Pause stops following, Live resumes.
const TL_KINDS = [
  ["gpu", "GPU: experts in VRAM, then waiting for the CPU's rows", "--st-info", 0.45],
  ["gpu2", "GPU: combine + next layer (the host waits)", "--st-info", 1],
  ["gpuw", "GPU: commit + draft (window end)", "--st-info", 0.7],
  ["plan", "host: plan + quantise", "--st-ink-muted", 0.55],
  ["read", "host: demand reads (drive)", "--st-danger", 1],
  ["bwait", "host: waits on a read already in flight", "--st-warn", 1],
  ["cpu", "CPU experts", "--st-accent", 1],
  ["guess", "I/O: read-ahead guess", "--st-warn", 0.55],
  ["dread", "I/O: demand read", "--st-danger", 0.7],
];
const TL_IX = Object.fromEntries(TL_KINDS.map((k, i) => [k[0], i]));
const TL_LW = 92, TL_LANE = 22, TL_SPAN = 4000, TL_BUCKET = 250, TL_LAG = 1000, TL_KEEP_US = 15000000;   // ms: the visible span, the index's buckets, and how far
// behind the engine's clock the right edge sits (a window reaches the page at the next 0.5 s write and the next poll)
const tl = {v0: 0, v1: TL_SPAN, width: TL_SPAN, follow: true, anchor: null, drag: null, on: false, busy: false, dirty: true, raf: 0, last: 0};
tlClear();
function renderTimeline(t) {
  if (!t) { $("tl-card").hidden = true; return; }        // an older server
  $("tl-card").hidden = false;
  tl.on = !!t.on;
  if (!tl.busy) { const b = $("tl-engine"); b.setAttribute("aria-pressed", String(tl.on)); b.textContent = tl.on ? tr("composer.stop", "Stop") : tr("ui.record", "Record"); }
  const live = tl.on && !!t.data;
  $("tl-off").hidden = live;
  if (tl.on && !t.data) $("tl-off").textContent = tr("ui.recording_the_first_decode_windows_show_here_within_a_few_seconds_of_a_requ", "Recording: the first decode windows show here within a few seconds of a request.");
  $("tl-body").hidden = !live;
  tlButtons();
  if (!live) { tlClear(); $("tl-sum").textContent = ""; return; }
  tlApply(t.data);
  tl.dirty = true;
  tlKick();
}
function tlButtons() {
  $("tl-btn").textContent = tl.follow ? tr("ui.pause", "Pause") : tr("ui.resume", "Resume");
  $("tl-btn").setAttribute("aria-pressed", String(!tl.follow));
  $("tl-reset").hidden = tl.follow;
}
// the page's own buffer: the server sends the rows since its newest (tl_after) and keeps only what it has; the page keeps the last
// TL_KEEP_US of them, indexed by start time, and appends each poll's rows.  A reset (a first poll, or another run) starts it over.
function tlClear() {
  tl.data = null; tl.layers = []; tl.prev = null; tl.buckets = new Map(); tl.maxLen = 0; tl.gaps = []; tl.ios = new Set();
  tl.used = new Set(); tl.after = null; tl.base = null; tl.bmin = 0; tl.lanes = [["gpu", "GPU (inferred)"], ["host", "host thread"], ["cpu", "CPU pool"]];
  tl.laneIx = Object.fromEntries(tl.lanes.map((l, i) => [l[0], i]));
}
function tlAdd(lane, kind, a, b, label) {
  const s = {l: lane, k: TL_IX[kind], a: a / 1000, b: b / 1000, t: label};
  const key = Math.floor(s.a / TL_BUCKET);
  if (!tl.buckets.has(key)) tl.buckets.set(key, []);
  tl.buckets.get(key).push(s);
  tl.maxLen = Math.max(tl.maxLen, s.b - s.a);
  tl.used.add(s.k);
}
// one layer's segments; the GPU's gap after the previous layer is drawn when this one comes (its window ends there)
function tlAddLayer(r) {
  const [w, l, nt, mis, jobs, t0, tp, t1, t2, tpf, t3, t4] = r;
  if (tl.prev) {
    const p = tl.prev, kind = p[0] !== w ? "gpuw" : "gpu2";
    tlAdd("gpu", kind, p[11], t0, kind === "gpuw" ? `window end after layer ${p[1]}: commit, draft, next window's first layer`
                                                  : `layer ${p[1]} combine, layer ${l} attention + router (host waits)`);
  }
  tl.prev = r;
  tlAdd("host", "plan", t0, Math.max(tp, t2), `layer ${l}: plan + quantise`);
  if (tpf > t2) {   // the CPU experts' blobs: read from the drive (mis of them), the rest from RAM or a landed guess
    tlAdd("host", mis > 0 ? "read" : "plan", t2, tpf, mis > 0 ? `layer ${l}: ${mis} demand read${mis > 1 ? "s" : ""} from the drive`
                                                            : `layer ${l}: CPU experts' blobs from RAM`);
  }
  if (t3 - tpf > 20) tlAdd("host", "bwait", tpf, t3, `layer ${l}: waiting on reads already in flight`);
  if (jobs > 0 && t4 > t3) tlAdd("cpu", "cpu", t3, t4, `layer ${l}: ${jobs} expert${jobs > 1 ? "s" : ""} on the CPU`);
  tlAdd("gpu", "gpu", tp, t4, `layer ${l}: VRAM experts, then the CPU's rows`);
}
function tlApply(d) {
  if (d.reset || d.base_ns !== tl.base) tlClear();
  tl.base = d.base_ns;
  tl.data = d;
  tl.anchor = {eng: d.now_us / 1000, perf: performance.now()};    // the engine's clock at this poll, ms
  let after = tl.after ?? -Infinity;
  for (const r of d.layers) { tl.layers.push(r); tlAddLayer(r); after = Math.max(after, r[11]); }
  for (const r of d.reads) {
    tlAdd(`io${r[0]}`, r[2] ? "dread" : "guess", r[3], r[4], `I/O thread ${r[0]}: ${r[2] ? "demand read" : "guess"} for layer ${r[1]}`);
    after = Math.max(after, r[4]);
  }
  for (const g of d.gaps) tl.gaps.push({at: g[0] / 1000, lost: g[1]});
  if (isFinite(after)) tl.after = after;
  // keep TL_KEEP_US behind the newest row: the rows and the buckets (by start) older than that go
  const cut = (tl.after ?? 0) - TL_KEEP_US;
  let k = 0;
  while (k < tl.layers.length && tl.layers[k][11] < cut) k++;
  if (k) tl.layers.splice(0, k);
  for (const key of [...tl.buckets.keys()]) if (key < Math.floor(cut / 1000 / TL_BUCKET)) tl.buckets.delete(key);
  tl.gaps = tl.gaps.filter(g => g.at * 1000 >= cut);
  tl.bmin = tl.layers.length ? tl.layers[0][5] / 1000 : 0;
  const ids = [...tl.ios, ...((d.reads || []).map(r => r[0]))];
  tl.ios = new Set(ids);
  const ios = [...tl.ios].sort((a, b) => a - b);
  tl.lanes = [["gpu", "GPU (inferred)"], ["host", "host thread"], ["cpu", "CPU pool"], ...ios.map(i => [`io${i}`, `I/O ${i}`])];
  tl.laneIx = Object.fromEntries(tl.lanes.map((l, i) => [l[0], i]));
  tlSummary();
}
// the summary and the legend over the rows the buffer holds
function tlSummary() {
  const L = tl.layers;
  let reads = 0, bwait = 0, cpu = 0, gpuOnly = 0;
  const wins = new Map();
  const ms = (a, b) => (b - a) / 1000;
  L.forEach((r, i) => {
    const [w, , nt, mis, jobs, t0, tp, , t2, tpf, t3, t4] = r;
    if (!wins.has(w)) wins.set(w, nt);
    if (tpf > t2 && mis > 0) reads += ms(t2, tpf);
    if (t3 - tpf > 20) bwait += ms(tpf, t3);
    if (jobs > 0 && t4 > t3) cpu += ms(t3, t4);
    const nx = L[i + 1];
    if (nx && nx[0] === w) gpuOnly += ms(t4, nx[5]);
  });
  const nw = wins.size || 1, tot = (L.length ? (L[L.length - 1][11] - L[0][5]) / 1000 : 0) || 1;
  const toks = [...wins.values()].reduce((a, n) => a + n, 0);
  const part = (v, label) => `<span><b>${fmt(v / nw, 1)} ms</b> ${label} (${fmt((100 * v) / tot)}%)</span>`;
  $("tl-why").innerHTML = part(gpuOnly, "GPU alone, host waiting") + part(reads, "demand reads") + part(bwait, "waits on reads in flight") +
                          part(cpu, "CPU experts");
  $("tl-sum").textContent = `${nw} window${nw > 1 ? "s" : ""} · ${fmt(tot / nw, 1)} ms each · ${fmt(toks / nw, 1)} rows a window`;
  $("tl-legend").innerHTML = TL_KINDS.filter((k, i) => tl.used.has(i))
    .map(k => `<span><i class="res-sw" style="background:${tlColor(k)}"></i>${esc(k[1])}</span>`).join("");
}
function tlColor(k) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(k[2]).trim() || "#888";
  return k[3] >= 1 ? v : `color-mix(in srgb, ${v} ${Math.round(k[3] * 100)}%, transparent)`;
}
// the x of a time (ms) in a canvas W px wide, for the view as it is now
const tlPx = (t, W) => TL_LW + ((t - tl.v0) / (tl.v1 - tl.v0)) * (W - TL_LW - 4);
function drawTimeline() {
  const cv = $("tl-canvas"), ctx = cv.getContext("2d"), LH = TL_LANE, LW = TL_LW;
  const dpr = devicePixelRatio || 1, W = cv.clientWidth || 600, H = tl.lanes.length * LH + 20;
  cv.width = W * dpr; cv.height = H * dpr; cv.style.height = H + "px";
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const css = getComputedStyle(document.documentElement), mut = css.getPropertyValue("--st-ink-muted"), line = css.getPropertyValue("--st-line");
  const colors = TL_KINDS.map(k => tlColor(k));
  ctx.clearRect(0, 0, W, H);
  ctx.font = "11px " + (css.getPropertyValue("--st-font") || "system-ui");
  const span = tl.v1 - tl.v0, x = t => tlPx(t, W);
  tl.lanes.forEach(([id, name], i) => {
    ctx.fillStyle = mut; ctx.fillText(name, 4, i * LH + 15);
    ctx.fillStyle = line; ctx.fillRect(LW, i * LH + LH - 1, W - LW, 1);
  });
  // the short segments (under 2 px) are drawn once per lane, kind and pixel: a 4 s view of 30 ms windows has more of them than pixels
  const drawn = new Set();
  for (let b = Math.floor((tl.v0 - tl.maxLen) / TL_BUCKET), e = Math.floor(tl.v1 / TL_BUCKET); b <= e; b++) {
    for (const s of tl.buckets.get(b) || []) {
      if (s.b < tl.v0 || s.a > tl.v1) continue;
      const i = tl.laneIx[s.l], a = Math.max(LW, x(s.a)), z = Math.max(a + 1, Math.min(W - 4, x(s.b)));
      if (z - a < 2) {
        const key = (Math.floor(a) * 64 + i) * 16 + s.k;
        if (drawn.has(key)) continue;
        drawn.add(key);
      }
      ctx.fillStyle = colors[s.k];
      ctx.fillRect(a, i * LH + 4, z - a, LH - 9);
    }
  }
  // a gap: the engine's ring overwrote windows before a chunk carried them (a thin line and the count)
  ctx.fillStyle = css.getPropertyValue("--st-warn") || "#c80";
  for (const g of tl.gaps) {
    if (g.at < tl.v0 || g.at > tl.v1) continue;
    const gx = x(g.at);
    ctx.fillRect(gx, 0, 1, H - 20);
    ctx.fillText(`${g.lost} lost`, gx + 3, 11);
  }
  // ticks at 1, 2 or 5 x 10^n ms, at least 70 px apart; the labels count back from the right edge (now)
  const want = span / Math.max(1, Math.floor((W - LW) / 70));
  const mag = Math.pow(10, Math.floor(Math.log10(want))), step = [1, 2, 5, 10].map(m => m * mag).find(s => s >= want);
  ctx.fillStyle = mut;
  for (let t = Math.ceil(tl.v0 / step) * step; t <= tl.v1; t += step) {
    const a = x(t);
    ctx.fillRect(a, tl.lanes.length * LH, 1, 4);
    ctx.fillText(`${fmt(t - tl.v1, step < 1 ? 1 : 0)} ms`, a + 2, tl.lanes.length * LH + 15);
  }
  tl.dirty = false;
}
// the segment of a lane under a time (ms), or null
function tlSegAt(lane, t) {
  const b = Math.floor(t / TL_BUCKET);
  for (let k = Math.floor((t - tl.maxLen) / TL_BUCKET); k <= b; k++)
    for (const s of tl.buckets.get(k) || []) if (s.l === lane && s.a <= t && s.b >= t) return s;
  return null;
}
function tlAt(e) {
  const cv = $("tl-canvas"), R = cv.getBoundingClientRect();
  return {t: tl.v0 + ((e.clientX - R.left - TL_LW) / (cv.clientWidth - TL_LW - 4)) * (tl.v1 - tl.v0), lane: Math.floor((e.clientY - R.top) / TL_LANE)};
}
// the engine's clock now (ms): the last poll's, moved on by the time since, less the lag the right edge keeps
function tlNow() { return tl.anchor ? tl.anchor.eng + (performance.now() - tl.anchor.perf) - TL_LAG : tl.v1; }
function tlKick() { if (!tl.raf) tl.raf = requestAnimationFrame(tlFrame); }
// every frame while the view follows the clock; drawn at most 30 times a second, and a view that has stopped moving is drawn once
function tlFrame(ts) {
  tl.raf = 0;
  if (!tl.data || !tl.on || tab !== "monitor") return;
  if (tl.follow) { const now = tlNow(); tl.v1 = now; tl.v0 = now - tl.width; }
  if ((tl.follow || tl.dirty) && ts - tl.last >= 33) { tl.last = ts; drawTimeline(); }
  if (tl.follow || tl.dirty) tlKick();
}
(function initTimeline() {
  const cv = $("tl-canvas"), tip = $("tl-tip");
  cv.addEventListener("mousemove", e => {
    const p = tlAt(e), R = cv.getBoundingClientRect(), W = cv.clientWidth, lane = tl.lanes[p.lane];
    const g = !tl.drag && tl.gaps.find(g => Math.abs(tlPx(g.at, W) - (e.clientX - R.left)) < 4);
    const s = !g && !tl.drag && lane && tlSegAt(lane[0], p.t);
    const text = g ? `${g.lost} window${g.lost > 1 ? "s" : ""} lost here: the engine's ring overwrote them before a chunk carried them`
                   : s ? `${s.t} · ${fmt(s.b - s.a, 2)} ms` : "";
    tip.hidden = !text;
    if (!text) return;
    tip.style.left = e.clientX + 12 + "px"; tip.style.top = e.clientY + 12 + "px";
    tip.textContent = text;
  });
  cv.addEventListener("mouseleave", () => (tip.hidden = true));
  // the view: double-click or the wheel zooms around the pointer, a drag pans; a view moved this way stops following the clock
  const setView = (v0, v1) => {
    const max = Math.max(tl.bmin + 20, tlNow()), w = Math.min(15000, Math.min(max - tl.bmin, Math.max(20, v1 - v0)));
    tl.v0 = Math.min(Math.max(tl.bmin, v0), max - w);
    tl.v1 = tl.v0 + w;
    tl.width = w;
    tl.follow = false;
    tlButtons();
    drawTimeline();
  };
  const zoomAt = (e, factor) => {
    const t = tlAt(e).t, w = (tl.v1 - tl.v0) / factor, f = (t - tl.v0) / (tl.v1 - tl.v0);
    setView(t - f * w, t - f * w + w);
  };
  cv.addEventListener("dblclick", e => { e.preventDefault(); zoomAt(e, e.shiftKey ? 0.5 : 2); });
  cv.addEventListener("wheel", e => {
    if (!tl.data) return;
    e.preventDefault();                               // the wheel zooms the timeline, not the page, while over it
    zoomAt(e, Math.exp(-e.deltaY * 0.0015));
  }, {passive: false});
  cv.addEventListener("mousedown", e => {
    if (e.button !== 0) return;
    e.preventDefault();                               // no text selection while dragging or double-clicking
    tl.drag = {x: e.clientX, v0: tl.v0, v1: tl.v1};
    cv.style.cursor = "grabbing";
    tip.hidden = true;
  });
  addEventListener("mousemove", e => {
    if (!tl.drag) return;
    const dt = ((e.clientX - tl.drag.x) / (cv.clientWidth - TL_LW)) * (tl.drag.v1 - tl.drag.v0);
    setView(tl.drag.v0 - dt, tl.drag.v1 - dt);
  });
  addEventListener("mouseup", () => { if (tl.drag) { tl.drag = null; cv.style.cursor = ""; } });
  // Pause freezes the view (the engine keeps recording and the buffer keeps filling); Resume follows the clock again
  $("tl-btn").addEventListener("click", () => {
    tl.follow = !tl.follow;
    tlButtons();
    tl.dirty = true;
    tlKick();
  });
  // Live: back to the clock at the default span
  $("tl-reset").addEventListener("click", () => {
    tl.follow = true;
    tl.width = TL_SPAN;
    tlButtons();
    tl.dirty = true;
    tlKick();
  });
  addEventListener("resize", () => tl.data && drawTimeline());
  // the engine's switch (POST /v1/monitor/timeline): off stops the stamps, on starts them (the engine starts with the switch on)
  $("tl-engine").addEventListener("click", async () => {
    const want = !tl.on, btn = $("tl-engine");
    tl.busy = true; btn.disabled = true;
    try {
      const r = await fetch("v1/monitor/timeline", {method: "POST", headers: headers(true), body: JSON.stringify({on: want})});
      if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error?.message || `HTTP ${r.status}`);
      tl.on = want;
      if (!want) tlClear();
      btn.setAttribute("aria-pressed", String(want)); btn.textContent = want ? tr("composer.stop", "Stop") : tr("ui.record", "Record");
      $("tl-off").hidden = false;
      $("tl-off").textContent = want ? tr("ui.recording_the_first_decode_windows_show_here_within_a_few_seconds_of_a_requ", "Recording: the first decode windows show here within a few seconds of a request.") : tr("ui.off_while_on_the_default_the_engine_stamps_the_host_s_times_of_each_decode_", "Off. While on (the default), the engine stamps the host's times of each decode layer and each expert read the I/O threads make (a clock read per step, nothing on the GPU), and the last 15 seconds scroll past here.");
      $("tl-body").hidden = true;
    } catch (e) {
      toast("warn", tr("ui.timeline", "Timeline"), String(e.message || e), 5000);
    } finally {
      tl.busy = false; btn.disabled = false;
    }
  });
  $("tl-off").dataset.text = $("tl-off").textContent;
})();

function renderTotals(t) {
  if (!t || !t.requests) return "";
  const since = new Date(t.since * 1000).toLocaleString([], {weekday: "short", hour: "2-digit", minute: "2-digit"});
  const read = t.prompt_tokens - t.reused;
  const pSpeed = t.prompt_ms > 0 && read > 0 ? ` at ${fmt(read / (t.prompt_ms / 1000))} tok/s` : "";
  const oSpeed = t.decode_ms > 0 && t.output_tokens > 0 ? ` at ${fmt(t.output_tokens / (t.decode_ms / 1000), 1)} tok/s` : "";
  return `Since ${since}: ${fmt(t.requests)} requests · ${fmt(read)} prompt tokens read${pSpeed} (${fmt(t.reused)} reused) · ` +
         `${fmt(t.output_tokens)} written${oSpeed}`;
}
function renderMonitor(live, hw, st, eng, h, last, requests, totals, kept) {
  // model state
  // A local turn keeps metrics on "unloaded" for the whole engine start.
  const imageNow = imageLive(live);
  const starting = modelOp === "load" || imageNow || (busy != null && live.state === "unloaded");
  const on = !modelOp && live.queued > 0 ? "queued" : live.state;
  for (const b of document.querySelectorAll("#state-badges .st-badge")) {
    const lit = (b.dataset.s === on || b.dataset.s === live.state) && !(starting && b.dataset.s === "unloaded");
    b.classList.toggle("on", lit);
  }
  const prog = $("state-progress");
  let label = tr("ui.waiting_for_a_request", "Waiting for a request"), detail = "", pct = 0;
  if (modelOp === "load" || (busy != null && live.state === "unloaded" && !imageNow)) {
    label = tr("ui.loading", "Loading");
    delete prog.dataset.tone;
    detail = tr("ui.the_model_is_loading", "The model is loading.");
  } else if (imageNow && (live.state === "unloaded" || live.state === "reading" || live.state === "generating" || live.state === "idle")) {
    label = live.state === "unloaded" ? tr("ui.loading", "Loading") : tr("ui.generating_image", "Generating image");
    delete prog.dataset.tone;
    detail = live.state === "unloaded" ? tr("ui.the_model_is_loading", "The model is loading.") : tr("model.imageBusy", "An image is generating. It finishes on its own.");
  } else if (modelOp === "unload") {
    label = tr("ui.unloading", "Unloading");
    delete prog.dataset.tone;
    detail = tr("ui.freeing_the_gpu", "Freeing the GPU.");
  } else if (live.state === "reading") {
    label = tr("pill.reading", "Reading prompt");
    prog.dataset.tone = "info";
    if (live.prompt_total) {
      pct = (100 * live.prompt_read) / live.prompt_total;
      detail = tr("ui.read_total_tokens_pct", "{read} / {total} tokens · {pct}%", {read: fmt(live.prompt_read), total: fmt(live.prompt_total), pct: fmt(pct)});
    } else {
      detail = tr("chat.tokens", "{n} tokens", {n: fmt(live.prompt_tokens)});
    }
  } else if (live.state === "generating") {
    label = live.phase ? live.phase[0].toUpperCase() + live.phase.slice(1) : tr("ui.generating", "Generating");
    delete prog.dataset.tone;
    // the total is max_tokens (the rest of the context when the client sends no cap); a log scale - fast at first, slower towards
    // the end, full exactly at the total (of 262144: 100 tokens 37%, 1000 55%, 10000 74%, 100000 92%)
    pct = live.max_tokens ? Math.min(100, (100 * Math.log1p(live.generated || 0)) / Math.log1p(live.max_tokens)) : 0;
    detail = tr("ui.n_tokens_rate_tok_s", "{n} tokens · {rate} tok/s", {n: fmt(live.generated), rate: fmt(live.tok_s, 1)});
  } else if (live.state === "unloaded") {
    label = tr("pill.unloaded", "Unloaded");
    delete prog.dataset.tone;
    detail = tr("ui.load_brings_it_back_a_message_does_too", "Load brings it back. A message does too.");
  } else if (last) {
    delete prog.dataset.tone;
    detail = `last: ${fmt(last.output_tokens)} tokens${last.decode_tok_s ? ` at ${fmt(last.decode_tok_s, 1)} tok/s` : ""}`;
  }
  $("state-label").textContent = label;
  $("state-detail").textContent = detail;
  $("state-bar").style.width = `${pct}%`;
  prog.toggleAttribute("data-empty", !pct);

  // the eight cards
  const speed = live.state === "generating" ? live.tok_s : last ? last.decode_tok_s : null;
  setMetric("speed", speed == null ? null : ratefmt(speed), "t/s",
            live.state === "generating" ? tr("ui.decode_now", "Decode now") : last ? tr("ui.decode_last_request", "Decode last request") : tr("ui.decode", "Decode"));
  // while reading, the instant read speed (the same samples the Monitor's chart draws);
  // while generating, the request's mean; when idle, the last request's rate
  const prefill = live.state === "reading" ? (hw.prefill_tok_s_now || live.prefill_tok_s_mean)
                : live.state !== "idle" ? live.prefill_tok_s_mean
                : last && last.prompt_ms > 0 ? Math.max(0, last.prompt_tokens - (last.reused || 0)) / (last.prompt_ms / 1000) : null;
  setMetric("prefill", prefill == null ? null : ratefmt(prefill), "t/s",
            live.state === "reading" ? tr("ui.prefill_now", "Prefill now") : live.state === "generating" ? tr("ui.prefill_this_request", "Prefill this request") : last ? tr("ui.prefill_last_request", "Prefill last request") : tr("ui.prefill", "Prefill"));
  spark("sp-speed", h.tok_s);
  spark("sp-prefill", h.prefill_tok_s_mean);
  // a model split across several cards (issue #112): the cards show their total / mean / hottest, and each card's own
  const per = (f) => (hw.gpus || []).map((g) => `GPU ${g.index} ${f(g)}`).join(" · ");
  const multi = (hw.gpus || []).length > 1;
  setMetric("gpu", hw.gpu_util == null ? null : fmt(hw.gpu_util), "%",
            multi ? per((g) => (g.util == null ? "–" : `${fmt(g.util)}%`)) : st.gpu_name || (st.gpu_note ? tr("ui.not_available", "not available") : ""));
  spark("sp-gpu", h.gpu_util, 100);
  setMetric("vram", hw.gpu_mem_used == null ? null : gb(hw.gpu_mem_used), hw.gpu_mem_total ? `/ ${gb(hw.gpu_mem_total, 0)} GB` : "GB",
            multi ? per((g) => (g.mem_used == null ? "–" : `${gb(g.mem_used)} GB`))
                  : eng.expert_slots ? tr("ui.n_experts_cached", "{n} experts cached", {n: fmt(eng.expert_slots)}) : (st.gpu_note ? "not available on Windows AMD yet" : ""));
  spark("sp-vram", h.gpu_mem_used, hw.gpu_mem_total);
  setMetric("temp", hw.gpu_temp == null ? null : fmt(hw.gpu_temp), "°C",
            multi ? per((g) => (g.temp == null ? "–" : `${fmt(g.temp)}°`)) : "");
  spark("sp-temp", h.gpu_temp, 90);
  setMetric("power", hw.gpu_power == null ? null : fmt(hw.gpu_power), "W", hw.gpu_power_limit ? tr("ui.of_n_w_limit", "of {n} W limit", {n: fmt(hw.gpu_power_limit)}) : "");
  spark("sp-power", h.gpu_power, hw.gpu_power_limit);
  const gen = hw.gpu_pcie_gen_max || hw.gpu_pcie_gen;
  const pcieIdle = hw.gpu_pcie_gen && gen && hw.gpu_pcie_gen < gen ? ` · idle Gen${hw.gpu_pcie_gen}` : "";
  const pcieCard = document.querySelector('.metric-card[data-m="pcie"]');
  if (pcieCard && pcieCard.classList.contains("is-dial")) {   // the dial shows the rate, so its readout is the rate; the link goes to the line under it
    setMetric("pcie", hw.gpu_pcie_rx_mb == null ? null : fmt(hw.gpu_pcie_rx_mb, hw.gpu_pcie_rx_mb < 10 ? 1 : 0), "MB/s",
              gen ? `to GPU · Gen${gen}${hw.gpu_pcie_width ? ` x${hw.gpu_pcie_width}` : ""}${pcieIdle}` : "to GPU");
  } else {
    setMetric("pcie", gen ? `Gen${gen}` : null, hw.gpu_pcie_width ? `x${hw.gpu_pcie_width}` : "",
              hw.gpu_pcie_rx_mb == null ? "" : `to GPU ${fmt(hw.gpu_pcie_rx_mb, hw.gpu_pcie_rx_mb < 10 ? 1 : 0)} MB/s${pcieIdle}`);
  }
  spark("sp-pcie", h.gpu_pcie_rx_mb);
  setMetric("cpu", hw.cpu == null ? null : fmt(hw.cpu), "%", st.threads ? `${st.cores ? `${st.cores} cores · ` : ""}${st.threads} threads` : "");
  spark("sp-cpu", h.cpu, 100);
  if (hw.disk_read_mb == null) {
    setMetric("disk", null, "", st.psutil ? "" : "needs psutil (setup installs it)");
  } else {
    const big = hw.disk_read_mb >= 1000;
    setMetric("disk", big ? fmt(hw.disk_read_mb / 1024, 2) : fmt(hw.disk_read_mb, hw.disk_read_mb < 10 ? 1 : 0), big ? "GB/s" : "MB/s",
              hw.disk_write_mb == null ? "" : `write ${fmt(hw.disk_write_mb, 1)} MB/s`);
  }
  spark("sp-disk", h.disk_read_mb);

  // context fill: the running request, else the last one
  const ctx = eng.max_context || 0;
  let used = 0;
  if (live.state !== "idle") used = (live.prompt_tokens || 0) + (live.generated || 0);
  else if (last) used = (last.prompt_tokens || 0) + (last.output_tokens || 0);
  const frac = ctx ? Math.min(1, used / ctx) : 0;
  $("ctx-fill").setAttribute("stroke-dasharray", `${(235.6 * frac).toFixed(1)} 314.2`);
  $("ctx-fill").style.opacity = 235.6 * frac >= 3 ? "1" : "0";         // a near-zero arc would draw just its round cap
  $("ctx-pct").textContent = `${Math.round(frac * 100)}%`;
  $("ctx-sub").textContent = ctx ? `${kfmt(used)} / ${ctxfmt(ctx)}` : "–";
  // the card's VRAM, whole: expert cache (the engine's figure), what the engine holds besides it, free. The engine does not
  // report its own VRAM total, so "rest" is used minus the cache: it includes any other process on the card. A model split
  // over several cards shows each card in the VRAM card above instead, so no stacked bar there.
  const MIB = 1048576, vramTotal = hw.gpu_mem_total, vramUsed = hw.gpu_mem_used;
  const cacheKnown = eng.expert_cache_mib != null;
  const cache = cacheKnown ? Math.min(eng.expert_cache_mib * MIB, vramUsed || 0) : 0;
  const rest = vramUsed == null ? 0 : Math.max(0, vramUsed - cache);
  const free = vramTotal && vramUsed != null ? Math.max(0, vramTotal - vramUsed) : 0;
  const stacked = !multi && vramTotal && vramUsed != null;
  $("vram-text").textContent = vramUsed == null || !vramTotal ? "–" : `${gb(vramUsed)} / ${gb(vramTotal, 0)} GB`;
  $("vram-stack").hidden = !stacked;
  $("vram-legend").hidden = !stacked;
  if (stacked) {
    const pct = (b) => `${((100 * b) / vramTotal).toFixed(3)}%`;
    $("vram-seg-cache").style.width = pct(cache);
    $("vram-seg-rest").style.width = pct(rest);
    $("vram-seg-free").style.width = pct(free);
    const slots = eng.expert_slots ? `, ${fmt(eng.expert_slots)} experts` : "";
    const cacheText = cacheKnown ? `${gb(cache, 2)} GB` : "–";
    const restText = `${gb(rest, 2)} GB`, freeText = `${gb(free, 2)} GB`;
    $("vram-seg-cache").title = `Expert cache: ${cacheText}${slots}`;
    $("vram-seg-rest").title = `Weights, KV and buffers: ${restText}. Includes any other process on this GPU (the engine does not report its own VRAM total)`;
    $("vram-seg-free").title = `Free: ${freeText} of ${gb(vramTotal, 2)} GB`;
    $("vram-key-cache").title = $("vram-seg-cache").title;
    $("vram-key-rest").title = $("vram-seg-rest").title;
    $("vram-key-free").title = $("vram-seg-free").title;
    $("vram-val-cache").textContent = cacheKnown ? `${gb(cache)} GB` : "–";
    $("vram-val-rest").textContent = `${gb(rest)} GB`;
    $("vram-val-free").textContent = `${gb(free)} GB`;
  }
  $("ram-text").textContent = hw.ram_total ? `${gb(hw.ram_used)} / ${gb(hw.ram_total, 0)} GB` : "–";
  const ramPct = hw.ram_total ? (100 * hw.ram_used) / hw.ram_total : 0;
  $("ram-bar").style.width = `${ramPct}%`;
  if (ramPct > 92) $("ram-progress").dataset.tone = "danger"; else delete $("ram-progress").dataset.tone;
  $("temp-text").textContent = hw.gpu_temp == null ? "–" : `${fmt(hw.gpu_temp)} °C`;
  $("temp-bar").style.width = hw.gpu_temp == null ? "0%" : `${Math.min(100, hw.gpu_temp)}%`;

  // recent requests
  const body = $("req-body");
  const signature = JSON.stringify([StrataI18n.lang, reqShowAll, kept, totals, requests]);
  if (signature === body._signature) return;
  body._signature = signature;
  if (!requests.length) {
    body.innerHTML = `<tr><td colspan="9" class="muted">${esc(tr("ui.no_requests_yet", "No requests yet"))}</td></tr>`;
  } else {
    const badge = {stop: ["", tr("tool.done", "Done")], length: ["", tr("drawer.maxTokens", "Max tokens")], cancel: ["st-badge--queued", tr("chat.stopped", "Stopped")],
                   disconnect: ["st-badge--queued", tr("ui.closed", "Closed")], error: ["st-badge--error", tr("tool.error", "Error")],
                   timeout: ["st-badge--queued", tr("ui.timeout", "Timeout")]};
    body.innerHTML = requests.slice(0, reqShowAll ? requests.length : 12).map((r) => {
      const [cls, text] = badge[r.finish] || ["", r.finish || "–"];
      const t = new Date(r.time * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"});
      const proj = r.projection == null ? "" : ` <span class="st-badge${r.projection ? " st-badge--reading" : ""}" title="experimental speed projection ${r.projection ? "on" : "off"}">${r.projection ? "ESP" : "stock"}</span>`;
      // #588: the VRAM share; the PCIe share (--pcie-frac) beside it when there is one
      const hit = r.hit_rate == null ? "–" : `${(r.hit_rate * 100).toFixed(1)}%` +
        (r.pcie_share ? ` <span class="muted" title="routed experts the GPU read over PCIe (--pcie-frac) or another GPU computed">+${(r.pcie_share * 100).toFixed(1)}% PCIe</span>` : "");
      // Reused tokens are not prefetched again. Match the Monitor's existing Prefill metric.
      const fresh = r.prompt_tokens == null ? null : Math.max(0, r.prompt_tokens - (r.reused || 0));
      const prefillRate = fresh > 0 && r.prompt_ms > 0 ? fresh / (r.prompt_ms / 1000) : null;
      return `<tr><td>${esc(t)}</td><td><span class="st-badge ${cls}">${esc(text)}</span>${proj}</td><td class="num">${fmt(r.prompt_tokens)}</td>
        <td class="num">${fmt(r.reused)}</td><td class="num">${fmt(r.output_tokens)}</td><td class="num">${fmt(prefillRate)}</td><td class="num">${fmt(r.decode_tok_s, 1)}</td>
        <td class="num">${hit}</td><td class="num">${fmt(r.duration_s, 1)} s</td></tr>`;
    }).join("");
  }
  const all = $("req-all");
  kept = kept == null ? requests.length : kept;
  all.hidden = kept <= 12;
  all.textContent = reqShowAll ? tr("ui.show_fewer", "Show fewer") : tr("ui.show_all_n", "Show all ({n})", {n: kept});
  $("req-wrap").classList.toggle("all", reqShowAll);
  $("req-totals").textContent = renderTotals(totals);
}

function facts(el, rows) {
  const html = rows.filter((r) => r[1] != null && r[1] !== "").map(([k, v, copy]) =>
    `<dt>${esc(k)}</dt><dd>${copy ? `<code>${esc(v)}</code><button class="st-btn st-btn--icon" data-copy="${esc(v)}" aria-label="Copy">${icon("copy")}</button>` : esc(v)}</dd>`).join("");
  if (el._facts !== html) { el.innerHTML = html; el._facts = html; }
}
// INFO cvec=project:4-44[:singleL] | add:A-B | 0
function projectionText(c) {
  if (!c || c === "0" || c === 0) return null;
  const [mode, range, single] = String(c).split(":");
  const [a, b] = (range || "").split("-");
  return `${mode === "project" ? "Projection" : "Additive"} control vector on layers ${a}–${b}` +
         `${single ? ` (layer ${single.replace("single", "")}'s direction)` : ""}. Per chat in Sampling. Its package ` +
         "describes the vector as a refusal-direction projection; measure the speed yourself";
}
function renderAbout(eng, hw, st) {
  const kv = {int8: "8-bit", q4_0: "4-bit (Hadamard-rotated)", fp16: "16-bit"}[eng.kv] || eng.kv;
  facts($("facts-engine"), [
    [tr("ui.model", "Model"), eng.model],
    [tr("ui.engine", "Engine"), eng.version ? `v${eng.version}` : tr("ui.built_from_source", "built from source")],
    [tr("ui.context", "Context"), eng.max_context ? `${fmt(eng.max_context)} tokens` : null],
    [tr("ui.kv_cache", "KV cache"), kv ? `${kv}${eng.kv_resident ? `, streamed: ${fmt(eng.kv_resident)} positions per layer in VRAM, the rest in RAM` : ", all in VRAM"}` : null],
    [tr("ui.experts_in_vram", "Experts in VRAM"), eng.expert_slots ? `${fmt(eng.expert_slots)} (${gb((eng.expert_cache_mib || 0) * 1048576)} GB)` : null],
    [tr("ui.speculation", "Speculation"), eng.spec ? `MTP drafts up to ${Math.max(0, (eng.mtp_max || eng.spec) - 1)} tokens${eng.lookup ? ", prompt lookup on" : ""}` : null],
    [tr("tab.images", "Images"), eng.images ? tr("ui.on", "on") : tr("ui.off", "off")],
    [tr("ui.experimental_speed_projection", "Experimental speed projection"), projectionText(eng.cvec)],
  ]);
  facts($("facts-hw"), [
    ["GPU", st.gpu_name ? `${st.gpu_name}${hw.gpu_mem_total ? `, ${gb(hw.gpu_mem_total, 0)} GB` : ""}` : (st.gpu_note || "not readable (NVML)")],
    ["CPU", st.cpu_name ? `${st.cpu_name}${st.threads ? `, ${st.threads} threads` : ""}` : null],
    ["RAM", hw.ram_total ? `${gb(hw.ram_total, 0)} GB` : null],
  ]);
  const base = location.origin;
  facts($("facts-api"), [
    [tr("ui.openai_base_url", "OpenAI base URL"), `${base}/v1`, true],
    [tr("ui.anthropic_base_url", "Anthropic base URL"), base, true],
    [tr("ui.model_name", "Model name"), eng.model, true],
  ]);
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-copy]");
  if (b) copyText(b.dataset.copy, b);
});
$("req-all").addEventListener("click", () => { reqShowAll = !reqShowAll; if (lastMetrics) render(lastMetrics); });

// Browser MCP only: no server-side discovery or execution for the Web UI.
let mcpInfo = {servers: [], tools: 0};
// The consent dialog for one server: Allow once | Allow for this chat | Deny. Resolves to "once", "chat" or "deny"
// (Escape, Stop and closing the dialog count as Deny).
function askToolConsent(server, items, signal) {
  const dlg = $("tool-consent");
  $("tool-consent-body").textContent = tr("consent.body", "The model wants to run these tools on {server} ({host}). The arguments below are sent to {host}:", {server: server.name, host: new URL(server.url).host});
  $("tool-consent-list").textContent = items.map((i) => `${i.tool}  ${i.raw}`).join("\n");
  return new Promise((resolve) => {
    let answer = "deny";
    const pick = (v) => { answer = v; dlg.close(); };
    $("tool-consent-once").onclick = () => pick("once");
    $("tool-consent-chat").onclick = () => pick("chat");
    $("tool-consent-deny").onclick = () => pick("deny");
    const stop = () => dlg.close();
    if (signal) { if (signal.aborted) { resolve("deny"); return; } signal.addEventListener("abort", stop, {once: true}); }
    dlg.addEventListener("close", () => { if (signal) signal.removeEventListener("abort", stop); resolve(answer); }, {once: true});
    dlg.showModal();
    $("tool-consent-once").focus();
  });
}
// The round's answers by server id: "allow" or "deny". A server already allowed for this chat is not asked again.
async function roundConsent(chat, roundCalls, toolMap, controller) {
  const byServer = new Map(), decided = new Map();
  for (const c of roundCalls) {
    const t = toolMap.get(c.function.name);
    if (!t) continue;
    if (!byServer.has(t.sid)) byServer.set(t.sid, {t, items: []});
    byServer.get(t.sid).items.push({tool: t.remote, raw: c.function.arguments || "{}"});
  }
  for (const [sid, group] of byServer) {
    if (StrataBrowserMcp.granted(chat, sid)) { decided.set(sid, "allow"); continue; }
    const server = StrataBrowserMcp.servers.find((x) => x.id === sid);
    if (!server) { decided.set(sid, "deny"); continue; }             // removed while the answer was being written
    const answer = await askToolConsent(server, group.items, controller.signal);
    if (answer === "chat") StrataBrowserMcp.grant(chat, sid);
    decided.set(sid, answer === "deny" ? "deny" : "allow");
  }
  return decided;
}
function loadMcp() {
  const servers = StrataBrowserMcp.servers.map(s => ({name:s.name,status:s.status,transport:"Browser HTTP",error:s.error,tools:s.tools.map(t=>({tool:t.remote,description:t.description}))}));
  mcpInfo = {servers, tools: StrataBrowserMcp.snapshot().tools.length};
  renderMcp();
  renderEmptyChat();
}
function renderBrowserMcp() {
  const list = $("browser-mcp-list"); if (!list) return;
  const n = StrataBrowserMcp.snapshot().tools.length;
  $("browser-mcp-count").textContent = String(n);
  $("browser-mcp-btn").classList.toggle("mcp-enabled", settings.mcp !== false && n > 0);
  $("browser-mcp-enabled").checked = settings.mcp !== false;
  $("browser-mcp-enabled").disabled = !!busy;
  $("browser-mcp-form").querySelectorAll("input, button").forEach(el => { el.disabled = !!busy; });
  list.replaceChildren();
  if (!StrataBrowserMcp.servers.length) {
    const empty = document.createElement("p");
    empty.className = "muted small mcp-empty";
    empty.textContent = tr("bm.empty", "No servers yet. Add one below.");
    list.append(empty);
  }
  for (const s of StrataBrowserMcp.servers) {
    const row = document.createElement("div"); row.className = "mcp-server"; row.dataset.status = s.status;
    const head = document.createElement("div"); head.className = "mcp-server__head";
    const dot = document.createElement("span"); dot.className = "mcp-dot"; dot.dataset.s = s.status;
    const title = document.createElement("strong"); title.textContent = s.name;
    title.dir = "auto";
    const status = document.createElement("span"); status.className = "muted small";
    status.textContent = `${mcpStateLabel((MCP_STATE[s.status] || ["", s.status])[1])} · ${tr("ui.n_tools", "{n} tools", {n: s.tools.length})}`;
    const controls = document.createElement("span"); controls.className = "browser-mcp-actions";
    const button = document.createElement("button"); button.type="button"; button.className="st-btn st-btn--secondary st-btn--sm";
    button.textContent = s.status === "ready" ? tr("bm.disconnect", "Disconnect") : tr("bm.connect", "Connect");
    button.disabled = !!busy || s.status === "starting";
    button.onclick = async () => {
      if (busy) return;
      if (s.status === "ready") { StrataBrowserMcp.disconnect(s); loadMcp(); return; }
      if (s.needsUrl) {                                     // its query string was not saved: ask for the whole address
        const full = prompt(tr("bm.askQuery", "The query string of this address is not saved. Enter the whole address:"), s.url);
        if (!full) return;
        try { StrataBrowserMcp.restoreUrl(s, full); } catch (e) { error.textContent = e.message; return; }
      }
      if (!confirm(tr("bm.consent", "Connect to {server} at {host}? The queries and arguments the model chooses are sent to {host} when it uses these tools. You are asked before each round of tool calls.", {server: s.name, host: new URL(s.url).host}) + "\n" + s.url)) return;
      let extra = {};
      if (!s.builtin) {
        const h = prompt(tr("bm.headers", "Optional HTTP headers (JSON object, session only). Leave empty for none."), "");
        if (h === null) return;
        try { extra = StrataBrowserMcp.parseHeaders(h); } catch (e) { error.textContent=e.message; return; }
      }
      cancelWarm();
      const p = StrataBrowserMcp.connect(s, extra); loadMcp(); await p; loadMcp();
    };
    controls.append(button);
    if (!s.builtin) { const remove=document.createElement("button"); remove.type="button"; remove.className="st-btn st-btn--secondary st-btn--sm"; remove.textContent=tr("bm.remove", "Remove"); remove.disabled=!!busy || s.status==="starting"; remove.onclick=()=>{if(!busy){StrataBrowserMcp.remove(s);loadMcp();}}; controls.append(remove); }
    const url = document.createElement("div"); url.className = "muted small mcp-server__url"; url.dir = "ltr"; url.textContent = s.url;
    const error = document.createElement("div"); error.dir = "auto"; error.className = "muted small mcp-server__error";
    error.textContent = s.error || (s.skipped ? tr("bm.skipped", "{n} tools left out: their schema is over 8 KB", {n: s.skipped}) : "");
    head.append(dot, title, status, controls);
    row.append(head, url, error);
    if (s.tools.length) {
      const tools = document.createElement("details"); tools.className = "mcp-tools"; tools.dir = "ltr";
      const summary = document.createElement("summary");
      summary.textContent = tr("ui.n_tools", "{n} tools", {n: s.tools.length});
      const box = document.createElement("div"); box.className = "mcp-server__tools";
      for (const t of s.tools) {
        const chip = document.createElement("span"); chip.className = "chip"; chip.title = t.description || ""; chip.textContent = t.remote;
        box.append(chip);
      }
      tools.append(summary, box);
      row.append(tools);
    }
    list.append(row);
  }
}
$("browser-mcp-form").onsubmit = ev => {
  ev.preventDefault(); if(busy) return;
  try { StrataBrowserMcp.add($("browser-mcp-name").value,$("browser-mcp-url").value); ev.currentTarget.reset(); $("browser-mcp-error").textContent=""; loadMcp(); }
  catch(e) { $("browser-mcp-error").textContent=e.message; }
};
$("browser-mcp-btn").onclick = () => {
  const dialog = $("browser-mcp-card");
  loadMcp();
  if (!dialog.open) dialog.showModal();
  $("browser-mcp-btn").setAttribute("aria-expanded", "true");
};
$("browser-mcp-close").onclick = () => $("browser-mcp-card").close();
$("browser-mcp-card").addEventListener("close", () => {
  $("browser-mcp-btn").setAttribute("aria-expanded", "false");
  if(tab === "chat") $("browser-mcp-btn").focus({preventScroll:true});
});
$("browser-mcp-enabled").onchange = () => {
  if (busy) { renderBrowserMcp(); return; }
  settings.mcp = $("browser-mcp-enabled").checked;
  persistSettings();
  $("s-mcp").setAttribute("aria-checked", String(settings.mcp));
  cancelWarm();
  loadMcp();
};
const MCP_STATE = {ready: ["st-badge--generating", "Connected"], starting: ["st-badge--reading", "Starting"],
                   failed: ["st-badge--error", "Failed"], stopped: ["st-badge--queued", "Stopped"], idle: ["", "Waiting"]};
function mcpStateLabel(text) {
  switch (text) {
    case "Connected": return tr("ui.connected", "Connected");
    case "Starting": return tr("ui.starting", "Starting");
    case "Failed": return tr("ui.failed", "Failed");
    case "Stopped": return tr("chat.stopped", "Stopped");
    case "Waiting": return tr("ui.waiting", "Waiting");
    default: return text;
  }
}
function renderMcp() {
  const servers = mcpInfo.servers || [];
  $("mcp-card").hidden = !servers.length;
  $("mcp-row").hidden = false;
  renderBrowserMcp();
  const ready = servers.filter((s) => s.status === "ready");
  $("mcp-sum").textContent = servers.length ? tr("ui.n_tools_ready_of_total_servers_connected", "{n} tools · {ready} of {total} servers connected", {n: fmt(mcpInfo.tools), ready: ready.length, total: servers.length}) : "";
  $("mcp-row-sub").textContent = mcpInfo.tools ? tr("ui.n_tools_from_servers_the_model_calls_them_when_it_decides_to", "{n} tools from {servers}; the model calls them when it decides to", {n: fmt(mcpInfo.tools), servers: ready.map((s) => s.name).join(", ")})
                                               : tr("bm.noConnected", "No server connected yet. Open MCP in the chat.");
  $("mcp-list").innerHTML = servers.map((s) => {
    const [, text] = MCP_STATE[s.status] || ["", s.status];
    const info = s.info && s.info.name ? ` · ${s.info.name}${s.info.version ? ` ${s.info.version}` : ""}` : "";
    return `<div class="mcp-server" data-status="${esc(s.status)}"><div class="mcp-server__head"><span class="mcp-dot" data-s="${esc(s.status)}"></span>` +
      `<strong>${esc(s.name)}</strong><span class="muted small">${esc(mcpStateLabel(text))} · ${esc(tr("ui.n_tools", "{n} tools", {n: fmt(s.tools.length)}))}${esc(info)}</span></div>` +
      (s.error ? `<div class="msg-error">${esc(s.error)}</div>` : "") +
      (s.tools.length ? `<details class="mcp-tools" dir="ltr"><summary>${esc(tr("ui.n_tools", "{n} tools", {n: fmt(s.tools.length)}))}</summary>` +
        `<div class="mcp-server__tools">${s.tools.map((t) => `<span class="chip" title="${esc(t.description || "")}">${esc(t.tool)}</span>`).join("")}</div></details>` : "") +
      `</div>`;
  }).join("");
}

// ------------------------------------------------------------------ Model settings (GET / POST /config, #564)
// A few documented keys of the run config (strata-<model>.json), for every client, from the next start on.  The
// server lists them, checks every value and keeps every other key of the file as it is.
let cfgKeys = [];
async function loadConfig() {
  if (window.StrataSettings) return StrataSettings.load();
  let r;
  try { r = await fetch("config", {headers: headers()}); } catch (e) { return; }
  if (!r.ok) { $("cfg-card").hidden = true; $("eng-card").hidden = true; return; }   // no run config, an older server, or no key yet
  const c = await r.json();
  cfgKeys = c.keys || [];
  renderSwitches(c.file || "", c.switches || []);
  setReloadNeeded(c.reload_needed);
  $("cfg-file").textContent = c.file || "";
  $("cfg-form").innerHTML = cfgKeys.map((k, i) => {
    const id = `cfg-${i}`, v = k.value;
    let input;
    if (k.kind === "bool" || k.kind === "enum") {
      const opts = k.kind === "bool" ? [["true", "on"], ["false", "off"]] : k.choices.map((x) => [x, x]);
      const cur = v == null ? "" : String(v);
      input = `<select class="st-input" id="${id}"><option value=""${cur === "" ? " selected" : ""}>default</option>` +
        opts.map(([val, text]) => `<option value="${esc(val)}"${cur === val ? " selected" : ""}>${esc(text)}</option>`).join("") + `</select>`;
    } else {
      const text = v == null ? "" : Array.isArray(v) ? v.join(", ") : String(v);
      input = `<input class="st-input" id="${id}" ${k.kind === "number" ? 'type="number" step="any" min="0"' : 'type="text"'} ` +
        `value="${esc(text)}" placeholder="default" autocomplete="off">`;
    }
    const full = k.restart === "full" ? ` <em class="cfg-full">${esc(tr("ui.needs_a_full_restart", "needs a full restart"))}</em>` : "";
    return `<label for="${id}" title="${esc(k.help)}">${esc(k.help)}${full}<code>${esc(k.key)}</code></label>${input}`;
  }).join("");
  $("cfg-card").hidden = false;
}

// ------------------------------------------------------------------ Engine switches (the About page)
// The kinds the server sends (serve/runconfig.py).  "toggle": a pure on/off, one push key: lit (red, pressed in) when the setting is
// on, its face says ON or OFF, a press flips it.  Every other kind is a rotary selector (controls.js): a choice, the batch, or a
// number (Default, Off where the server allows 0, Custom, and a number field).  A change saves at once (POST /config); a value
// equal to the engine's default is saved as null, which takes the key out of the config.  Reload (POST /reload) is separate.
// Laid out as the Model settings card: a name and its help line, then its control, two settings to a row on a wide page.
let engSwitches = [];
const ENG_PLATE = {kv_grow: "Elastic K/V", parallel: "Requests at once", drafting: "Drafter (Qwen)",
                    dspark: "Drafter (DeepSeek)", pictures: "Pictures", client_dead_s: "Give up on a silent client",
                    client_timeout_s: "Client timeout"};
function sameValue(a, b) { return (a ?? null) === (b ?? null); }
const capital = (t) => t.charAt(0).toUpperCase() + t.slice(1);
// a toggle is on when its effective value (the saved one, or the default) is its first option
function toggleOn(s) { return sameValue(s.value ?? s.default, s.options[0][0]); }
// a setting is a push key when it is a pure on/off, or when it has only two choices (the default and one more): the rule the page
// follows for every setting.  Three or more choices are a rotary selector.  The key is lit when the other choice is in use.
function isPushKey(s) { return s.kind === "toggle" || rotaryPositions(s).length === 2; }
function keyOn(s) { return s.kind === "toggle" ? toggleOn(s) : s.value != null; }
function pushKeyWord(s) {                              // the key's face says the state it is in
  if (isFree(s)) return keyOn(s) ? "Custom" : "Default";
  if (keyOn(s)) return s.options[0][1];
  return s.kind === "count" ? s.options[0][1].replace(String(s.options[0][0]), String(s.default)) : "Default";
}
function isFree(s) { return s.kind === "number" || s.kind === "text"; }
function fieldText(v) { return typeof v === "number" && Math.abs(v) >= 1e9 ? v.toExponential() : String(v); }
function numField(si, s) {
  return `<div class="eng-num"><input class="counter eng-num__in" id="eng-num-${si}" type="${s.kind === "text" ? "text" : "number"}" step="any" ` +
    `value="${esc(fieldText(s.value ?? s.default ?? ""))}" aria-label="${esc(s.title || s.key)}">${s.title ? "" : '<span class="muted small">s</span>'}` +
    `<button class="st-btn st-btn--secondary eng-num__set" type="button" data-s="${si}">${esc(tr("ui.set", "Set"))}</button></div>`;
}
// the push key: lit (in use) it returns the default; white it takes the other choice (a free number: the field takes the value)
function pressKey(si) {
  const s = engSwitches[si];
  if (!s) return;
  if (s.kind === "toggle") return flipToggle(si);
  if (isFree(s)) { engShow(si); const el = $(`eng-num-${si}`); if (el) el.focus(); return; }
  if (keyOn(s)) return chooseSwitch(si, null, "the default");
  const [v, label] = s.options[0];
  chooseSwitch(si, v, label);
}
// the detents of a rotary selector: [value, label]; value null is the default
function rotaryPositions(s) {
  if (isFree(s)) {
    const p = [[null, "Default"]];
    if (s.off) p.push([s.off_value || 0, "Off"]);
    p.push(["custom", "Custom"]);
    return p;
  }
  // the dial's first detent: the short label (the help line keeps the full default text)
  const first = s.kind === "count" ? [null, String(s.default)] : [null, capital(s.default_label || s.default_text)];
  return [first, ...s.options.map(([v, label]) => [v, s.kind === "count" ? String(v) : label])];
}
// the detent the saved value is at
function rotaryLit(s, positions) {
  if (isFree(s)) {
    if (s.value == null) return 0;
    if (s.off && s.value === (s.off_value || 0)) return positions.findIndex(([v]) => v === (s.off_value || 0));
    return positions.length - 1;                       // a free value: Custom
  }
  if (s.value == null) return 0;
  const i = positions.findIndex(([v]) => v !== null && sameValue(v, s.value));
  return i > 0 ? i : 0;
}
function engMsg(text) { $("eng-msg").textContent = text; }
// the page's order: topic by topic (as the server first names them).  Every setting that is a key or a typed value is one
// square key on its topic's panel, its name on the face (red: in use, white: off or the default); the dials have their own
// area below, with the Reload key.  Pointing at a key (or focusing it) shows its explanation in the panel's readout, which
// for a typed value also holds the field.
const ENG_TOPICS = ["speed", "memory", "drafting", "learning", "quality", "serving"];
function engTopic(s) { const i = ENG_TOPICS.indexOf(s.group); return i < 0 ? ENG_TOPICS.length : i; }
function engIsDial(s) { return !isPushKey(s) && !isFree(s) || (isFree(s) && !isPushKey(s)); }
function engArrange(list) { return [...list].sort((a, b) => engTopic(a) - engTopic(b)); }
function engName(s) { return s.title || ENG_PLATE[s.key] || s.key; }
function engState(s) {
  if (s.kind === "toggle") return toggleOn(s) ? "ON" : "OFF";
  if (isFree(s)) {
    if (s.off && s.off_value && s.value === s.off_value) return "OFF";   // a row whose off is a number (Loop passes: 1 = single pass)
    return keyOn(s) ? String(fieldText(s.value)) : "Default";
  }
  return pushKeyWord(s);
}
function engineStateLabel(value) {
  switch (value) {
    case "ON": return tr("ui.on", "on");
    case "OFF": return tr("ui.off", "off");
    case "Default": return tr("ui.default", "Default");
    case "Custom": return tr("ui.custom", "Custom");
    default: return value;
  }
}
function engSquare(s, si) {
  const on = keyOn(s);
  return `<button type="button" class="eng-key eng-key--one eng-sq" ${s.kind === "toggle" ? 'role="switch" aria-checked' : "aria-pressed"}="${on}" ` +
    `aria-describedby="eng-read-all" data-s="${si}"><span class="eng-key__face">` +
    `<span class="eng-sq__name">${esc(engName(s))}</span><span class="eng-sq__state">${esc(engineStateLabel(engState(s)))}</span></span></button>`;
}
function engReadout(s, si) {
  const tag = s.restart === "full" ? ` <span class="eng-tag">${esc(tr("ui.needs_a_full_restart", "needs a full restart"))}</span>` : "";
  return `<p class="eng-label"><span class="eng-name">${esc(engName(s))}</span>. ${esc(s.help)}${tag}<code>${esc(s.key)}</code></p>` +
    (isFree(s) ? `<div class="eng-num"><input class="counter eng-num__in" id="eng-num-${si}" type="${s.kind === "text" ? "text" : "number"}" step="any" ` +
      `value="${esc(fieldText(s.value ?? s.default ?? ""))}" aria-label="${esc(s.title || s.key)}">` +
      `</div>` + (s.kind === "number" ? engFader(slideLabels(s, String(s.value ?? s.default ?? "")), [5],
        `<input class="eng-slide" type="range" min="-80" max="80" step="8" value="${slideRest(s, String(s.value ?? s.default ?? ""))}" data-s="${si}" aria-label="Slide to change ${esc(engName(s))}">`) : "") + (s.rank_max != null ? engRange(s, si) : "") : "");
}
// the dial's one step: whole numbers by 1, others by 0.1, a thousand and more by doubling or halving; never below the
// setting's own lowest value.  It has no end stops: these settings have no natural maximum.
function jogValue(s, text, dir) {
  const low = s.min == null ? -Infinity : s.min;
  let v = text === "" || !Number.isFinite(Number(text)) ? Math.max(0, low) : Number(text);
  if (Math.abs(v) > 1000 || (dir > 0 && Math.abs(v) === 1000)) v = dir > 0 ? v * 2 : v / 2;
  else v += dir * (s.whole || Math.abs(v) >= 100 ? 1 : 0.1);
  v = s.whole ? Math.round(v) : Math.round(v * 100) / 100;
  return Math.max(low, v);
}
// the value `notches` steps from `base` (the same steps whichever way the knob got there, so it always matches the scale)
function slideValue(s, base, notches) {
  let v = base;
  for (let i = 0; i < Math.abs(notches); i++) v = String(jogValue(s, v, Math.sign(notches)));
  return v;
}
// the printed scale: every second notch of the fader's twenty, as the value it gives from `base`
// A value at its lowest (the default of Stand-in edge, 0 for most) has nothing below it: the scale then starts at that value on the
// left end and the knob rests there, so the knob stands at the lowest value instead of the scale printing it five times.
function slideAtFloor(s, base) { return s.min != null && base !== "" && Number.isFinite(Number(base)) && Number(base) <= s.min; }
function slideLabels(s, base) {
  const at = base !== "" && Number.isFinite(Number(base)) ? base : String(Math.max(0, s.min ?? 0));
  const shift = slideAtFloor(s, at) ? 10 : 0;
  const offAt = s.off && s.off_value ? s.off_value : null;   // the printed scale says Off where the setting is off (Loop passes: 1)
  return Array.from({length: 11}, (_, i) => {
    const v = Number(slideValue(s, at, 2 * i - 10 + shift));
    return offAt !== null && v === offAt ? "Off" : scaleText(v);
  });
}
function slideRest(s, base) { return slideAtFloor(s, base) ? "-80" : "0"; }
// a printed number has room for nine characters: a longer one is written to three digits and a power of ten
function scaleText(v) {
  const full = fieldText(v);
  return full.length <= 9 ? full : v.toExponential(2).replace(".00e", "e").replace("e+", "e");
}
function slideRelabel(bar) {
  const si = Number(bar.dataset.s), s = engSwitches[si], el = $(`eng-num-${si}`), face = bar.closest(".eng-fader");
  if (!s || !el || !face) return;
  const labels = slideLabels(s, el.value.trim());
  bar.value = slideRest(s, el.value.trim());
  face.querySelectorAll(".eng-fader__scale span").forEach((span, i) => { span.textContent = labels[i]; });
}
const slideBase = new WeakMap();   // the field's value when the knob left the middle
function slide(bar) {
  const si = Number(bar.dataset.s), s = engSwitches[si], el = $(`eng-num-${si}`);
  if (!s || !el) return;
  if (!slideBase.has(bar)) {
    const now = el.value.trim();
    slideBase.set(bar, now !== "" && Number.isFinite(Number(now)) ? now : String(Math.max(0, s.min ?? 0)));
  }
  const base = slideBase.get(bar), shift = slideAtFloor(s, base) ? 10 : 0;   // from the floor the knob's left end is notch 0
  el.value = fieldText(Number(slideValue(s, base, Number(bar.value) / 8 + shift)));
  engMsg(tr("ui.press_set_to_save_it", "Press Set to save it."));
}
// let go: the knob returns to the middle and the scale is printed again around the new value
function slideEnd(bar) { slideBase.delete(bar); slideRelabel(bar); }
// the face of a fader: the printed scale (red marks at `red`), then the slot with its knob or knobs
function engFader(labels, red, inside) {
  const last = labels.length - 1;
  const scale = labels.map((v, i) => `<span class="${red.includes(i) ? "is-red" : ""}" style="--at:${i / last}">${v}</span>`).join("");
  return `<div class="eng-fader"><div class="eng-fader__scale" aria-hidden="true">${scale}</div><div class="eng-fader__slot">${inside}</div></div>`;
}
// a low-high range: two thumbs on one track.  They cannot cross; the field above holds the text that Set saves
function rankPair(s, text) {
  const [a, b] = String(text).split("-").map(Number), top = s.rank_max;
  const clamp = (v, d) => (Number.isFinite(v) ? Math.max(0, Math.min(top, Math.round(v))) : d);
  const lo = clamp(a, 0), hi = clamp(b, top);
  return [Math.min(lo, hi), Math.max(lo, hi)];
}
function engRange(s, si) {
  const [lo, hi] = rankPair(s, s.value ?? s.default ?? "");
  const thumb = (end, v, word) => `<input class="eng-range__in" type="range" min="0" max="${s.rank_max}" step="1" value="${v}" data-end="${end}" ` +
    `data-s="${si}" aria-label="${esc(engName(s))}: ${word} rank">`;
  return engFader(Array.from({length: s.rank_max + 1}, (_, i) => i), [0, s.rank_max],
    `<div class="eng-range" style="--lo:${lo / s.rank_max};--hi:${hi / s.rank_max}"><i class="eng-range__track"></i>` +
    `${thumb("lo", lo, "lowest")}${thumb("hi", hi, "highest")}</div>`);
}
function rangeMove(bar) {
  const si = Number(bar.dataset.s), s = engSwitches[si], el = $(`eng-num-${si}`), box = bar.closest(".eng-range");
  if (!s || !el || !box) return;
  const [low, high] = box.querySelectorAll(".eng-range__in");
  if (Number(low.value) > Number(high.value)) bar.value = bar.dataset.end === "lo" ? high.value : low.value;
  el.value = `${low.value}-${high.value}`;
  box.style.setProperty("--lo", String(low.value / s.rank_max));
  box.style.setProperty("--hi", String(high.value / s.rank_max));
  engMsg(tr("ui.press_set_to_save_it", "Press Set to save it."));
}
// Set and Default beside the display, always there: Set for a typed setting, Default for one that is not at its default
function engSideKeys(s, si) {
  const key = (cls, word, on) => `<button type="button" class="eng-key eng-sidekey ${cls}" data-s="${si}"${on ? "" : " disabled"}>` +
    `<span class="eng-key__face"><span class="eng-key__word">${word}</span></span></button>`;
  return key("eng-num__set", "Set", s != null && isFree(s)) + key("eng-default", "Default", s != null && s.value != null);
}
let engShown = {};     // per topic, the switch its readout shows (kept across redraws)
let engPinned = {};    // per topic, a typed setting whose key was pressed: its field stays while the pointer crosses other keys
function engShow(si, pressed) {
  const s = engSwitches[si];
  if (!s) return;
  const t = "all", box = $("eng-read-all");   // one display for the whole panel
  if (!box) return;
  if (pressed) engPinned[t] = isFree(s) ? s.key : null;
  else if (engPinned[t] && engPinned[t] !== s.key) return;
  if (box.contains(document.activeElement) && engShown[t] !== s.key) return;   // being typed in: pointing elsewhere keeps it
  engShown[t] = s.key;
  box.innerHTML = engReadout(s, si);
  $("eng-side-keys").innerHTML = engSideKeys(s, si);
}
function engDial(s, si) {
  const tag = s.restart === "full" ? ` <span class="eng-tag">${esc(tr("ui.needs_a_full_restart", "needs a full restart"))}</span>` : "";
  return `<label class="eng-label" id="eng-name-${si}"><span class="eng-name">${esc(engName(s))}</span>. ${esc(s.help)}${tag}` +
    `<code>${esc(s.key)}</code></label><div class="eng-ctrl" data-key="${esc(s.key)}"><div class="eng-rot" data-s="${si}"></div>` +
    `${isFree(s) ? numField(si, s) : ""}</div>`;
}
// the keys fill the panel with no holes, topic after topic.  The rows run in a zigzag (left to right, then right to left),
// so a topic that goes over a row's end carries on directly underneath and stays one piece.  Each cell draws the sticker's
// edge on the sides where its neighbour is another topic (or none), which outlines every topic whatever its shape.
function engPack() {
  const panel = $("eng-list").querySelector(".eng-panel");
  if (!panel || !panel.clientWidth) return;
  const cols = Math.max(3, Math.floor((panel.clientWidth - 8) / 110));
  panel.style.setProperty("--cols", String(cols));
  const cells = [...panel.querySelectorAll(".eng-cell")], at = new Map();
  const rows = Math.ceil(cells.length / cols);
  const place = (i) => { const row = Math.floor(i / cols), k = i % cols; return [row, (rows - 1 - row) % 2 ? cols - 1 - k : k]; };
  cells.forEach((c, i) => {
    const [row, col] = place(i);
    c.style.gridRow = String(row + 1);
    c.style.gridColumn = String(col + 1);
    c.dataset.row = String(row);
    c.dataset.col = String(col);
    c.dataset.span = "1";
    at.set(`${row},${col}`, c.dataset.topic);
  });
  panel.querySelectorAll(".eng-blank").forEach((b) => b.remove());
  for (let i = cells.length; i < rows * cols; i++) {
    const [row, col] = place(i), blank = document.createElement("div");
    blank.className = "eng-blank";
    blank.setAttribute("aria-hidden", "true");
    blank.style.gridRow = String(row + 1);
    blank.style.gridColumn = String(col + 1);
    blank.innerHTML = "<i></i>";
    panel.appendChild(blank);
  }
  cells.forEach((c) => {
    const row = Number(c.dataset.row), col = Number(c.dataset.col), span = Number(c.dataset.span);
    const other = (r, k) => at.get(`${r},${k}`) !== c.dataset.topic;
    const along = (r) => Array.from({length: span}, (_, n) => other(r, col + n)).some(Boolean);
    c.classList.toggle("edge-t", along(row - 1));
    c.classList.toggle("edge-b", along(row + 1));
    c.classList.toggle("edge-l", other(row, col - 1));
    c.classList.toggle("edge-r", other(row, col + span));
  });
}
let engPackWidth = 0;
new ResizeObserver((e) => { const w = Math.round(e[0].contentRect.width); if (w !== engPackWidth) { engPackWidth = w; engPack(); } }).observe($("eng-list"));
function renderSwitches(file, unordered) {
  const list = engArrange(unordered);
  engSwitches = list;
  $("eng-file").textContent = file;
  $("eng-card").hidden = !list.length;
  // the control that had the focus keeps it: its own selector, found again after the list is drawn
  const active = document.activeElement;
  let refocus = null;
  if (active && $("eng-list").contains(active)) {
    if (active.classList.contains("eng-key--one")) refocus = `.eng-key--one[data-s="${active.dataset.s}"]`;
    else if (active.classList.contains("eng-num__in")) refocus = `#${active.id}`;
    else if (active.classList.contains("sel") && active.closest(".eng-rot")) refocus = `.eng-rot[data-s="${active.closest(".eng-rot").dataset.s}"] .sel`;
  }
  const reloadKey = $("eng-reload"), reloadRow = $("eng-msg").closest(".eng-reload-row");   // kept: the same nodes, listener and state
  const topics = [...new Set(list.map(engTopic))];
  const groups = topics.map((t) => {
    const keys = list.map((s, si) => [s, si]).filter(([s]) => engTopic(s) === t && (isPushKey(s) || (isFree(s) && !s.off)));
    return keys.map(([s, si]) => `<div class="eng-cell eng-group--${esc(ENG_TOPICS[t] || "other")}" data-topic="${esc(ENG_TOPICS[t] || "other")}">${engSquare(s, si)}</div>`).join("");
  }).join("");
  const panels = `<div class="eng-block"><div class="eng-head"><div class="eng-read" id="eng-read-all">` +
    `<p class="eng-idle">${esc(tr("ui.point_at_a_key", "POINT AT A KEY"))}</p></div><div class="eng-side" id="eng-side-all"><div class="eng-side__keys" id="eng-side-keys">${engSideKeys(null, -1)}</div></div></div>` +
    `<div class="eng-panel">${groups}</div></div>`;
  const dials = list.map((s, si) => [s, si]).filter(([s]) => !(isPushKey(s) || (isFree(s) && !s.off)));
  $("eng-list").innerHTML = `<div class="eng-panels">${panels}</div><div class="cfg-form eng-dials">${dials.map(([s, si]) => engDial(s, si)).join("")}</div>`;
  $("eng-list").querySelector(".eng-dials").appendChild(reloadRow);   // its message line stays here
  $("eng-side-all").appendChild(reloadKey);   // the third key under Set and Default, the same node every redraw
  engPack();
  dials.forEach(([s, si]) => mountRotary(si, s));
  list.forEach((s, si) => { if (engShown.all === s.key) engShow(si); });
  if (refocus) {
    const again = $("eng-list").querySelector(refocus);
    if (again) again.focus({preventScroll: true});
  }
}
// a rotary selector: a hidden select holds the detents; controls.js draws the knob over it and drives it (arrows, click, wheel)
function mountRotary(si, s) {
  const holder = $("eng-list").querySelector(`.eng-rot[data-s="${si}"]`);
  if (!holder) return;
  const positions = rotaryPositions(s);
  const sel = document.createElement("select");
  sel.setAttribute("aria-label", s.key);
  positions.forEach(([, text], i) => sel.add(new Option(text, String(i))));
  sel.selectedIndex = rotaryLit(s, positions);
  holder.appendChild(sel);
  if (window.StrataControls) window.StrataControls.selector(sel, s.title || ENG_PLATE[s.key] || s.key);
  sel.addEventListener("change", () => pick(si, positions[sel.selectedIndex]));
}
function pick(si, pos) {
  const s = engSwitches[si];
  if (!s || !pos) return;
  if (pos[0] === "custom") { const el = $(`eng-num-${si}`); if (el) el.focus(); return; }   // Custom: type the number, no save yet
  chooseSwitch(si, pos[0], pos[1]);
}
async function chooseSwitch(si, value, label) {
  const s = engSwitches[si];
  if (!s) return;
  if (sameValue(value, s.value)) { engMsg(tr("ui.nothing_changed", "Nothing changed.")); return; }
  try {
    const r = await fetch("config", {method: "POST", headers: headers(true), body: JSON.stringify({set: {[s.key]: value}})});
    const b = await r.json();
    if (!r.ok) throw new Error((b.error || {}).message || `HTTP ${r.status}`);
    const shown = value == null ? "the default" : isFree(s) ? `${value}${s.title ? "" : " s"}` : label;
    engMsg(s.restart === "full" ? `${s.key} is now ${shown}; it takes effect when Strata starts again.`
                                : `${s.key} is now ${shown}. Press Reload to use it.`);
    loadConfig();
  } catch (e) {
    toast("error", tr("ui.not_saved", "Not saved"), String(e.message || e), 6000);
  }
}
// the push key: flips the setting; the default is saved as null
function flipToggle(si) {
  const s = engSwitches[si];
  if (!s) return;
  const on = toggleOn(s);
  const [onVal, onLabel] = s.options[0], [offVal, offLabel] = s.options[1];
  const want = on ? offVal : onVal;
  chooseSwitch(si, sameValue(want, s.default) ? null : want, on ? offLabel : onLabel);
}
// a free number: the server checks it with the same rule as the config (a bad value is refused and nothing changes)
function setNumber(si) {
  const s = engSwitches[si];
  const el = $(`eng-num-${si}`);
  if (!s || !el) return;
  const text = el.value.trim();
  if (s.kind === "text") {
    if (text === "") { toast("error", tr("ui.not_saved", "Not saved"), "type a value", 6000); return; }
    chooseSwitch(si, text, text);
    return;
  }
  if (text === "" || !Number.isFinite(Number(text))) { toast("error", tr("ui.not_saved", "Not saved"), "type a number", 6000); return; }
  chooseSwitch(si, Number(text), "custom");
}
$("eng-list").addEventListener("click", (ev) => {
  const set = ev.target.closest(".eng-num__set");
  if (set) { setNumber(Number(set.dataset.s)); return; }
  const d = ev.target.closest(".eng-default");
  if (d) { chooseSwitch(Number(d.dataset.s), null, "the default"); return; }
  const k = ev.target.closest(".eng-key--one");
  if (k && k.dataset.s !== undefined) { engShow(Number(k.dataset.s), true); pressKey(Number(k.dataset.s)); }
});
$("eng-list").addEventListener("input", (ev) => {
  if (ev.target.matches(".eng-slide")) slide(ev.target);
  else if (ev.target.matches(".eng-range__in")) rangeMove(ev.target);
  else if (ev.target.matches(".eng-num__in")) {   // typed: the scale follows
    const bar = ev.target.closest(".eng-read")?.querySelector(".eng-slide");
    if (bar) slideRelabel(bar);
  }
});
$("eng-list").addEventListener("change", (ev) => { if (ev.target.matches(".eng-slide")) { slide(ev.target); slideEnd(ev.target); } });
$("eng-list").addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && ev.target.matches && ev.target.matches(".eng-slide")) { setNumber(Number(ev.target.dataset.s)); ev.preventDefault(); }
});
for (const type of ["mouseover", "focusin"]) $("eng-list").addEventListener(type, (ev) => {
  const k = ev.target.closest(".eng-sq");
  if (k) engShow(Number(k.dataset.s));
});
$("eng-list").addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && ev.target.matches && ev.target.matches(".eng-num__in")) {
    ev.preventDefault();
    setNumber(Number(ev.target.id.replace("eng-num-", "")));
  }
});
// the Reload key is a momentary push key: it is lit (red, pressed in) while the engine restarts, and back to white after.  It looks
// dimmed (aria-disabled) while a request runs or waits, when the server would refuse with 409 anyway.
let reloading = false;
let reloadNeeded = false, reloadDone = false;     // from GET /config; "done" until the next change that needs a reload
function setReloadNeeded(needed) {
  reloadNeeded = !!needed;
  if (reloadNeeded) reloadDone = false;
  syncReloadKey();
}
function syncReloadKey(live) {
  const btn = $("eng-reload");
  if (!btn) return;
  const blocked = !reloading && (window.StrataSettings?.pending() || pageBusy() || turnBlocksUnload(live || (lastMetrics && lastMetrics.live) || {}));
  const state = reloading ? "working" : reloadNeeded ? "needed" : reloadDone ? "done" : "idle";
  btn.dataset.state = state;
  btn.setAttribute("aria-disabled", state === "idle" || state === "done" || (state === "needed" && blocked) ? "true" : "false");
  btn.title = state === "working" ? tr("eng.reloadWorking", "Restarting the engine") : state === "done" ? tr("eng.reloadDone", "The engine runs with the saved settings")
    : state === "idle" ? tr("eng.reloadIdle", "Nothing to reload")
    : blocked ? tr("eng.reloadBlocked", "A request is running or waiting: reload when it is done") : tr("eng.reloadNow", "Restart the engine with the saved settings");
}
document.addEventListener("strata:metrics", (e) => syncReloadKey(e.detail && e.detail.live));
$("eng-reload").addEventListener("click", async () => {
  const btn = $("eng-reload");
  if (reloading) return;
  if (btn.getAttribute("aria-disabled") === "true") { engMsg(btn.title + "."); return; }
  reloading = true;
  btn.setAttribute("aria-pressed", "true");
  syncReloadKey();
  engMsg("Restarting the engine with the saved settings (a minute or two) ...");
  try {
    const r = await fetch("reload", {method: "POST", headers: headers(true), body: "{}"});
    const b = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error((b.error || {}).message || `HTTP ${r.status}`);
    engMsg(tr("eng.restarted", "The engine restarted with the saved settings."));
    reloadNeeded = false;
    reloadDone = true;
    loadConfig();
  } catch (e) {
    engMsg("");
    toast("error", tr("ui.not_reloaded", "Not reloaded"), String(e.message || e), 8000);
  } finally {
    reloading = false;
    btn.setAttribute("aria-pressed", "false");
    syncReloadKey();
  }
});

function configValue(k, el) {
  const s = el.value.trim();
  if (s === "") return null;
  if (k.kind === "bool") return s === "true";
  if (k.kind === "number") return Number(s);
  return s;                                         // enum, or names (the server splits them at commas)
}
$("cfg-save").addEventListener("click", async () => {
  const set = {};
  cfgKeys.forEach((k, i) => {
    const v = configValue(k, $(`cfg-${i}`));
    const old = Array.isArray(k.value) ? k.value.join(", ") : k.value;
    if (JSON.stringify(v) !== JSON.stringify(old ?? null)) set[k.key] = v;
  });
  if (!Object.keys(set).length) { $("cfg-msg").textContent = tr("ui.nothing_changed", "Nothing changed."); return; }
  try {
    const r = await fetch("config", {method: "POST", headers: headers(true), body: JSON.stringify({set})});
    const b = await r.json();
    if (!r.ok) throw new Error((b.error || {}).message || `HTTP ${r.status}`);
    $("cfg-msg").textContent = b.changed.length
      ? tr("cfg.saved", "Saved ({list}); the earlier file is {file}.bak. Press Reload to use it (a row marked needs a full restart: when Strata starts again).", {list: b.changed.join(", "), file: b.file}) : tr("ui.nothing_changed", "Nothing changed.");
    loadConfig();
  } catch (e) {
    $("cfg-msg").textContent = "";
    toast("error", tr("ui.not_saved", "Not saved"), String(e.message || e), 6000);
  }
});

// ------------------------------------------------------------------ Markdown (escaped first, then formatted)
// A bare address in prose becomes a link too, opened in a new tab like the Markdown
// form above. A match right after href=" or > is already inside a link or an
// attribute, so it is left alone; trailing sentence punctuation stays outside.
function autolink(s) {
  return s.replace(/(^|[^"'>=\w])(https?:\/\/[^\s<>"'\u0000]+)/g, (_, pre, url) => {
    let end = url.length;
    while (end > 1 && /[.,;:!?]$/.test(url.slice(0, end))) end--;
    while (end > 1 && url[end - 1] === ")" &&
           (url.slice(0, end).match(/\(/g) || []).length < (url.slice(0, end).match(/\)/g) || []).length) end--;
    const link = url.slice(0, end);
    return `${pre}<a href="${link}" target="_blank" rel="noopener noreferrer">${link}</a>${url.slice(end)}`;
  });
}
function inline(s) {
  const codes = [];
  s = s.replace(/`([^`\n]+)`/g, (_, c) => { codes.push(c); return `\u0000${codes.length - 1}\u0000`; });
  s = esc(s)
    .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
    .replace(/(^|[^*\w])\*([^*\n]+)\*(?![*\w])/g, "$1<em>$2</em>")
    .replace(/\[([^\]\n]+)\]\((https?:\/\/[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  s = autolink(s);
  return s.replace(/\u0000(\d+)\u0000/g, (_, i) => `<code class="inline" dir="ltr">${esc(codes[+i])}</code>`);
}
// An ```svg or ```html block that is complete gets a Preview button (serve/web/preview.js): the block's own code in a sandboxed
// frame, built when it is first opened and again when the theme changes. The state lives on the box (data-preview), so it
// resets if the answer is rebuilt. A page (html) can also be run WITH scripts, after a warning, one block at a time.
function pageTheme() {
  const root = document.documentElement;
  return {dark: root.dataset.theme === "dark", ink: getComputedStyle(root).getPropertyValue("--st-ink").trim()};
}
function fillPreview(fr, scripts, blank) {
  const box = fr.closest(".st-code");
  const doc = blank ? null : StrataPreview.previewDoc(fr.dataset.lang, box.querySelector("pre").textContent, scripts, pageTheme(), window);
  const nf = StrataPreview.makeFrame(doc, {scripts, title: fr.title, lang: fr.dataset.lang});
  fr.replaceWith(nf);
  box.classList.toggle("st-code--run", !!(doc && scripts));
  const rb = box.querySelector("[data-preview-scripts]");
  if (rb) {
    rb.setAttribute("aria-pressed", String(!!(doc && scripts)));
    rb.setAttribute("aria-label", doc && scripts ? tr("preview.stopScripts", "Stop scripts") : tr("preview.runScripts", "Run scripts"));
  }
}
function refreshPreviews() { for (const fr of document.querySelectorAll("iframe[data-opened]")) fillPreview(fr, fr.dataset.scripts === "1"); }
function codeBlock(lang, code, complete) {
  const ok = complete && StrataPreview.canPreview(lang || "", code);
  const kind = ok ? StrataPreview.kindOf(lang) : null;
  const label = kind === "svg" ? tr("preview.showSvg", "Preview the picture") : tr("preview.showPage", "Preview the page");
  const head = `<div class="st-code__head"><span>${esc(lang || tr("code.label", "code"))}</span><span class="st-code__btns">` +
    (kind === "page" ? `<button class="st-btn st-btn--icon" data-preview-scripts aria-label="${esc(tr("preview.runScripts", "Run scripts"))}" aria-pressed="false" title="${esc(tr("preview.runScripts", "Run scripts"))}">${icon("warning")}</button>` : "") +
    (ok ? `<button class="st-btn st-btn--icon" data-preview-toggle data-preview-label="${esc(label)}" aria-label="${esc(label)}" title="${esc(label)}" aria-pressed="false">${icon("image")}</button>` : "") +
    `<button class="st-btn st-btn--icon" data-code-copy aria-label="${esc(tr("code.copy", "Copy code"))}">${icon("copy")}</button></span></div>`;
  const prev = ok ? `<div class="st-code__preview"><iframe sandbox="" title="${esc(kind === "svg" ? tr("preview.titleSvg", "Picture preview") : tr("preview.titlePage", "Page preview"))}" data-lang="${esc(lang)}"></iframe></div>` : "";
  return `<div class="st-code" dir="ltr">${head}<pre><code>${esc(code)}</code></pre>${prev}</div>`;
}
// Assign direction to each prose block independently of the interface language.
// First strong letter is the Unicode bidi default; also handle a short Latin product name at the start of Persian prose.
// (serve/web/prose-direction.js: a sample of the text, so a long stream is cheap to repaint)
function proseDirection(value) { return StrataProseDirection.direction(value); }
function proseAttrs(text) { return `dir="${proseDirection(text)}"`; }
function setProseLines(el, text) {
  el.replaceChildren();
  for (const line of String(text || "").split("\n")) {
    const row = document.createElement("div"); row.className = "prose-line";
    row.dir = proseDirection(line); row.textContent = line; el.appendChild(row);
  }
}
function blocks(text) {
  const out = [], lines = text.split("\n");
  let para = [], list = null;
  const flushPara = () => { if (para.length) out.push(`<p ${proseAttrs(para.join(" "))}>${para.map(line => `<span class="prose-line" ${proseAttrs(line)}>${inline(line)}</span>`).join("")}</p>`); para = []; };
  const flushList = () => { if (list) out.push(`<${list.tag} ${proseAttrs(list.items.join(" "))}>${list.items.map((i) => `<li ${proseAttrs(i)}>${inline(i)}</li>`).join("")}</${list.tag}>`); list = null; };
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    let m;
    if (!l.trim()) { flushPara(); flushList(); continue; }
    if ((m = l.match(/^(#{1,6})\s+(.*)$/))) { flushPara(); flushList(); out.push(`<${m[1].length <= 2 ? "h3" : "h4"} ${proseAttrs(m[2])}>${inline(m[2])}</${m[1].length <= 2 ? "h3" : "h4"}>`); continue; }
    if (/^\s*([-*_])\s*\1\s*\1[\s\1]*$/.test(l)) { flushPara(); flushList(); out.push("<hr>"); continue; }
    if ((m = l.match(/^>\s?(.*)$/))) { flushPara(); flushList(); out.push(`<blockquote ${proseAttrs(m[1])}>${inline(m[1])}</blockquote>`); continue; }
    if (/^\s*\|.*\|\s*$/.test(l) && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
      flushPara(); flushList();
      const cells = (row) => row.trim().replace(/^\||\|$/g, "").split("|").map((c) => inline(c.trim()));
      let html = `<table ${proseAttrs(l)}><thead><tr>${cells(l).map((c) => `<th dir="auto">${c}</th>`).join("")}</tr></thead><tbody>`;
      i += 2;
      while (i < lines.length && /^\s*\|.*\|\s*$/.test(lines[i])) html += `<tr>${cells(lines[i++]).map((c) => `<td dir="auto">${c}</td>`).join("")}</tr>`;
      i--;
      out.push(html + "</tbody></table>");
      continue;
    }
    if ((m = l.match(/^\s*(?:[-*+]|(\d+)[.)])\s+(.*)$/))) {
      flushPara();
      const tag = m[1] ? "ol" : "ul";
      if (!list || list.tag !== tag) { flushList(); list = {tag, items: []}; }
      list.items.push(m[2]);
      continue;
    }
    if (list && /^\s{2,}\S/.test(l)) { list.items[list.items.length - 1] += " " + l.trim(); continue; }
    flushList();
    para.push(l);
  }
  flushPara(); flushList();
  return out.join("");
}
function markdown(text) {
  let html = "", rest = text;
  for (;;) {
    const m = rest.match(/(^|\n)```([^\n`]*)\n/);
    if (!m) { html += blocks(rest); break; }
    html += blocks(rest.slice(0, m.index));
    rest = rest.slice(m.index + m[0].length);
    const end = rest.match(/(^|\n)```[ \t]*(\n|$)/);
    if (!end) { html += codeBlock(m[2].trim(), rest, false); break; }  // still streaming: no preview of a half-written block
    html += codeBlock(m[2].trim(), rest.slice(0, end.index), true);
    rest = rest.slice(end.index + end[0].length);
  }
  return html;
}

// ------------------------------------------------------------------ Chat
// The sampling shown until the user changes it is the model card's thinking set. Untouched, the page sends NO sampling
// fields: the server picks the card's set for the request's thinking state (thinking 1.0 / 0.95 / 20, not thinking
// 0.7 / 0.8 / 20 with a presence penalty). Before 0.1.45 the page sent 0.6 itself; a stored 0.6 with the other two
// values untouched counts as "not set" too.
const DEFAULTS = {thinking: "high", temperature: 1.0, top_p: 0.95, top_k: 20, max: "", seed: "", show: true, esp: true, mcp: true, math: false,
                  chatList: false, chatEdit: false, chatAutoName: false, whileBusy: "wait"};
const NEMO_DEFAULTS = {...DEFAULTS, temperature: 1.0, top_p: 1.0, top_k: 0, min_p: 0.005};
const OLD_DEFAULT_TEMPERATURE = 0.6;
const UI_PREF_KEYS = ["show", "esp", "mcp", "math", "chatList", "chatEdit", "chatAutoName", "whileBusy"];
let samplingKey = "sampling";
let activeSamplingDefaults = DEFAULTS;
function samplingUntouched(s) {
  const t = +s.temperature, d = activeSamplingDefaults;
  return (t === d.temperature || (d === DEFAULTS && t === OLD_DEFAULT_TEMPERATURE)) &&
    +s.top_p === d.top_p && +s.top_k === d.top_k && (d !== NEMO_DEFAULTS || +s.min_p === d.min_p);
}
let settings = {...DEFAULTS, ...store.get(samplingKey, {})};
if (samplingUntouched(settings)) settings.temperature = DEFAULTS.temperature;
function applySamplingFamily(arch) {
  const nemo = arch === "nemochonk";
  const key = nemo ? "sampling:nemochonk" : "sampling";
  if (key === samplingKey) return;
  // Sampling is model-specific; the presentation and chat controls are not.
  const common = Object.fromEntries(UI_PREF_KEYS.map(k => [k, settings[k]]));
  samplingKey = key;
  activeSamplingDefaults = nemo ? NEMO_DEFAULTS : DEFAULTS;
  settings = {...activeSamplingDefaults, ...store.get(samplingKey, {}), ...common};
  const k = $("s-topk");
  k.type = nemo ? "number" : "range";
  k.min = nemo ? "0" : "1"; k.max = nemo ? "262144" : "64"; k.required = nemo;
  k.className = nemo ? "st-input" : "st-slider";
  $("s-temp").max = nemo ? "2" : "1.5";
  $("s-minp-row").hidden = !nemo;
  loadDrawer();
}
function persistSettings() {
  store.set(samplingKey, settings);
  if (samplingKey !== "sampling") {
    const common = Object.fromEntries(UI_PREF_KEYS.map(k => [k, settings[k]]));
    store.set("sampling", {...store.get("sampling", {}), ...common});
  }
}
function samplingFields(s) {
  return {temperature: +s.temperature, top_p: +s.top_p, top_k: +s.top_k,
          ...(activeSamplingDefaults === NEMO_DEFAULTS ? {min_p: +s.min_p} : {})};
}
let messages = store.get("chat", []);   // the open chat's messages (chats-ui.js: with the saved-chats list on, also that chat's own)
let attachments = [];                 // {name, url}
let busy = null;                      // {controller, msg, cut, cutAfterTool}
let pending = null;                   // a message parked while an answer is written: {text, images, files, mode}
function timeStr(t) { return new Date(t).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}); }

function msgEl(m, i) {
  const el = document.createElement("div");
  el.className = `st-msg st-msg--${m.role}`;
  el.dataset.i = i;
  if (m.role === "user") {
    if (m.files && m.files.length) {
      const wrap = document.createElement("div");
      wrap.className = "msg-images";
      for (const f of m.files) {
        const c = document.createElement("span");
        c.className = "chip";
        c.innerHTML = icon("attach", "st-icon st-icon--sm");
        c.append(f.name);
        wrap.appendChild(c);
      }
      el.appendChild(wrap);
    }
    if (m.images && m.images.length) {
      const wrap = document.createElement("div");
      wrap.className = "msg-images";
      for (const im of m.images) {
        if (im.url) { const img = document.createElement("img"); img.src = im.url; img.alt = im.name || tr("chat.image", "image"); wrap.appendChild(img); }
        else { const c = document.createElement("span"); c.className = "chip"; c.innerHTML = icon("image", "st-icon st-icon--sm"); c.append(im.name || tr("chat.image", "image")); wrap.appendChild(c); }
      }
      el.appendChild(wrap);
    }
    const b = document.createElement("div");
    b.className = "st-bubble";
    b.dir = proseDirection(m.text);
    setProseLines(b, m.text);
    el.appendChild(b);
    const meta = document.createElement("div");
    meta.className = "st-msg__meta";
    meta.textContent = `${tr("chat.you", "You")} · ${timeStr(m.time)}${m.meta ? ` · ${m.meta}` : ""}`;
    el.appendChild(meta);
  } else {
    el.innerHTML = `<details class="st-collapse think" hidden><summary>${icon("thinking", "st-icon st-icon--sm")}<span class="think-title"></span>` +
      `${icon("chevron", "st-icon st-icon--sm st-chev")}</summary><div class="think-last" dir="auto"></div><div class="st-collapse__body thinking" dir="auto"></div></details>` +
      `<div class="st-bubble"></div><div class="st-msg__meta"><span class="meta-text"></span>` +
      `<button class="st-btn st-btn--icon" data-msg-copy aria-label="${esc(tr("chat.copyAnswer", "Copy the answer"))}" title="${esc(tr("chat.copy", "Copy"))}">${icon("copy")}</button></div>`;
    updateAssistant(el, m, false);
  }
  const actions = msgActions(m, i);                 // edit / regenerate / rewind (chats-ui.js), when switched on
  if (actions) el.appendChild(actions);
  return el;
}
// One MCP tool call in the answer: a compact block (name, state, a one-line preview) that opens to the arguments and
// the result as the model read it.  Its body is built only while open: a result can be 20,000 characters.
const TOOL_STATE = {writing: ["st-badge--reading", () => tr("tool.writing", "Writing")], running: ["st-badge--generating", () => tr("tool.running", "Running")],
                    done: ["", () => tr("tool.done", "Done")], error: ["st-badge--error", () => tr("tool.error", "Error")],
                    skipped: ["st-badge--queued", () => tr("tool.skipped", "Not run")]};
function toolHtml(t, k) {
  const [cls, labelOf] = TOOL_STATE[t.state] || ["", () => t.state];
  const label = labelOf();
  const args = t.arguments == null ? "" : JSON.stringify(t.arguments, null, 2);
  const preview = t.result != null ? t.result : args.replace(/\s+/g, " ");
  let body = "";
  if (t.open) {
    body = `<div class="tool-call__label">${esc(tr("tool.arguments", "Arguments"))}</div><pre class="tool-call__pre">${esc(args || tr("tool.beingWritten", "(being written)"))}</pre>`;
    if (t.result != null) {
      body += `<div class="tool-call__label">${esc(t.ok ? tr("tool.result", "Result") : tr("tool.error", "Error"))}${t.chars ? ` · ${esc(tr("tool.chars", "{n} characters", {n: fmt(t.chars)}))}` : ""}` +
              `${t.truncated ? esc(tr("tool.cut", ", cut for the model")) : ""}</div><pre class="tool-call__pre">${esc(t.result)}</pre>`;
    }
  }
  return `<details class="st-collapse tool-call" data-tool="${k}" data-state="${esc(t.state)}"${t.open ? " open" : ""}>` +
    `<summary>${icon("tool", "st-icon st-icon--sm")}<span class="tool-call__name" title="${esc(t.name || "")}">${esc(t.tool || t.name || "tool")}</span>` +
    (t.server ? `<span class="muted small">${esc(t.server)}</span>` : "") +
    `<span class="tool-call__preview muted">${esc(preview.slice(0, 200))}</span>` +
    `<span class="st-badge ${cls}">${esc(label)}</span>${t.ms != null && t.state !== "skipped" ? `<span class="muted small">${fmt(t.ms / 1000, 1)} s</span>` : ""}` +
    `${icon("chevron", "st-icon st-icon--sm st-chev")}</summary><div class="st-collapse__body">${body}</div></details>`;
}
// Raster tool results are same-origin cached files; credentials stay in request headers.
const mediaBlobs = new Map();
let mediaEpoch = 0;
function clearToolMedia() {
  mediaEpoch++;
  for (const pending of mediaBlobs.values()) pending.then((url) => URL.revokeObjectURL(url), () => {});
  mediaBlobs.clear();
}
window.addEventListener("pagehide", clearToolMedia);
window.addEventListener("pageshow", (event) => { if (event.persisted) hydrateToolImages(document); });
function safeToolMedia(url) { return typeof url === "string" && /^tool-media\/[0-9a-f]{64}\.(png|jpg|webp)$/.test(url); }
function toolImages(t) {
  return (t.images || []).filter((im) => safeToolMedia(im.url)).map((im) =>
    `<figure class="tool-image"><img data-tool-image="${esc(im.url)}" alt="${esc(tr("tool.imageAlt", "Tool image"))}" loading="lazy">` +
    `<figcaption><a class="st-btn" data-tool-download="${esc(im.url)}" download="${esc(im.name || "generated-image.png")}">Download image</a></figcaption></figure>`).join("");
}
function hydrateToolImages(root) {
  root.querySelectorAll("[data-tool-image]").forEach((img) => {
    const url = img.dataset.toolImage, epoch = mediaEpoch;
    if (!safeToolMedia(url)) return;
    if (!mediaBlobs.has(url)) mediaBlobs.set(url, fetch(url, {headers: headers()}).then((r) => {
      if (!r.ok) throw new Error("Image unavailable");
      return r.blob();
    }).then((b) => URL.createObjectURL(b)).catch((e) => {if (epoch === mediaEpoch) mediaBlobs.delete(url); throw e;}));
    mediaBlobs.get(url).then((blob) => {
      if (epoch !== mediaEpoch || !img.isConnected) return;
      img.src = blob;
      const a = img.closest("figure").querySelector("[data-tool-download]");
      a.href = blob;
    }).catch(() => { img.alt = tr("tool.imageUnavailable", "Image unavailable; try refreshing"); });
  });
}
// the answer's text with the tool blocks where the model called them
// math (opt-in, serve/web/math.js): formulas become placeholders before the Markdown runs and are drawn after it
function answerMarkdown(text) {
  return settings.math ? StrataMath.markdown(text, markdown) : markdown(text);
}
function answerHtml(m) {
  if (!m.tools || !m.tools.length) return answerMarkdown(m.text || "");
  let html = "", pos = 0;
  m.tools.forEach((t, k) => {
    const at = Math.min(Math.max(t.at || 0, pos), m.text.length);
    if (at > pos) html += answerMarkdown(m.text.slice(pos, at));
    pos = at;
    html += toolHtml(t, k) + toolImages(t);
  });
  return html + answerMarkdown(m.text.slice(pos));
}
// a tool event from the stream (the `strata_mcp` field of a chunk)
function onTool(m, x) {
  if (x.event === "limit") { m.limit = x.max_rounds; return; }
  m.tools = m.tools || [];
  let t = m.tools.find((y) => y.id === x.id);
  if (!t) { t = {id: x.id, name: x.name, at: m.text.length, rat: m.reasoning.length, state: "writing"}; m.tools.push(t); }
  if (x.event === "call") {
    Object.assign(t, {name: x.name, server: x.server, tool: x.tool, arguments: x.arguments, round: x.round, state: "running"});
  } else if (x.event === "result") {
    Object.assign(t, {result: x.text, ok: x.ok, chars: x.chars, truncated: x.truncated, ms: x.ms, images: x.images || [], vision: x.vision === true,
                      state: x.skipped ? "skipped" : x.ok ? "done" : "error"});
  }
}
function updateAssistant(el, m, streaming) {
  const det = el.querySelector("details.think");
  if (m.reasoning) {
    det.hidden = false;
    const thinkingNow = streaming && !m.text;
    el.querySelector(".think-title").textContent = thinkingNow ? tr("think.now", "Thinking…") :
      m.thinkSecs != null ? tr("think.for", "Thought for {s} s", {s: fmt(m.thinkSecs, 1)}) : tr("think.done", "Thoughts");
    const body = el.querySelector(".thinking");
    // the last line stays visible while the box is closed, so closing it never loses the thread
    const lines = m.reasoning.split("\n");
    const lastLine = el.querySelector(".think-last");
    const lastText = lines[lines.length - 1].trim() || lines[lines.length - 2]?.trim() || "";
    if (lastText && lastLine.textContent !== lastText) lastLine.textContent = lastText;
    if (det.open || thinkingNow) {
      // follow the thinking while it streams, unless the reader scrolled up to re-read
      const nearBottom = body.scrollTop + body.clientHeight >= body.scrollHeight - 30;
      body.textContent = m.reasoning; body.dir = proseDirection(m.reasoning);
      if (det.open && (thinkingNow || nearBottom)) body.scrollTop = body.scrollHeight;
    }
    else body.dataset.pending = "1";
    // open while it streams (if wanted), closed once the answer starts - unless the user toggled it themselves
    if (thinkingNow && settings.show && !det.dataset.touched && !det.open) { det._auto = true; det.open = true; }
    if (!thinkingNow && det.open && !det.dataset.touched) { det._auto = true; det.open = false; }
  }
  const bubble = el.querySelector(".st-bubble");
  bubble.classList.toggle("cursor", !!streaming && !m.error && !!m.text);
  if (m.error) {
    bubble._answerHtml = null;
    bubble.innerHTML = `<div class="msg-error" dir="auto"></div>`;
    bubble.firstChild.textContent = m.error;
  } else if (!m.text && streaming && !(m.tools && m.tools.length)) {
    bubble._answerHtml = null;
    bubble.innerHTML = m.reasoning ? `<span class="muted cursor">Writing</span>` : `<span class="cursor"></span>`;
  } else {
    const html = answerHtml(m);
    if (bubble._answerHtml !== html || bubble._math !== settings.math) {
      // Reuse unchanged blocks: do not reload an open preview or already rendered math every token.
      const tpl = document.createElement("template"); tpl.innerHTML = html;
      const next = [...tpl.content.childNodes];
      const old = [...bubble.childNodes];
      for (let i = 0; i < next.length; i++) {
        const node = next[i], source = node.nodeType === 1 ? node.outerHTML : node.textContent;
        node._strataSource = source;
        if (old[i] && old[i]._strataSource === source && old[i].nodeType === node.nodeType) continue;
        if (old[i]) old[i].replaceWith(node); else bubble.appendChild(node);
      }
      for (let i = next.length; i < old.length; i++) old[i].remove();
      bubble._answerHtml = html; bubble._math = settings.math;
      hydrateToolImages(bubble);
      if (settings.math) StrataMath.hydrate(bubble);
    }
    if (streaming) bubble.classList.add("cursor"); else bubble.classList.remove("cursor");
  }
  // Code is coloured while it streams too: a finished block is marked and then
  // skipped, so only the block still growing is re-tokenised per chunk.
  if (window.StrataHighlight) StrataHighlight(bubble);
  el.querySelector(".meta-text").textContent = m.meta || (streaming ? (m.liveMeta || "") : m.stopped ? tr("chat.stopped", "Stopped") : "");
  el.querySelector("[data-msg-copy]").hidden = streaming || !m.text;
}
function renderChat() {
  const chat = $("chat");
  // The streaming loop owns these DOM nodes. Keep them attached when a language change rebuilds history.
  const keep = new Map();
  if (busy && busy.el && busy.el.isConnected) {
    keep.set(busy.msg, busy.el);
    if (busy.userEl && busy.userMsg) keep.set(busy.userMsg, busy.userEl);
  }
  chat.querySelectorAll(".st-msg").forEach(e => { if (![...keep.values()].includes(e)) e.remove(); });
  $("chat-empty").hidden = messages.length > 0;
  messages.forEach((m, i) => {
    const el = keep.get(m) || msgEl(m, i);
    el.dataset.i = i;
    if (m === (busy && busy.msg)) updateAssistant(el, m, true);
    else if (keep.has(m)) el.querySelector(".st-msg__meta").textContent = `${tr("chat.you", "You")} · ${timeStr(m.time)}${m.meta ? ` · ${m.meta}` : ""}`;
    if (!keep.has(m)) {
      const anchor = busy && busy.userEl && busy.userEl.parentNode === chat ? busy.userEl : busy && busy.el && busy.el.parentNode === chat ? busy.el : null;
      chat.insertBefore(el, anchor);
    }
  });
  renderSidebar();
  renderParent();
  renderUndoBar();
  scrollDown(!busy);
  scheduleChatLayout(true);
}
// Follow the answer while the reader has not left (#4014). Asking "am I within 120 px of the bottom?" on every frame pulled
// the view back after every wheel notch (a notch is about 100 px), so scrolling up during a long answer only worked by
// dragging the scrollbar. Now the reader's own input lets go (wheel up, a finger or a key moving up, the scrollbar), and a
// scroll back to the bottom follows again.
let stickToBottom = true, lastReaderInput = 0;
const FOLLOW_SLACK = 24, FAR_AWAY = 400, INPUT_WINDOW_MS = 400;
function followAfterScroll(distance, wasFollowing, msSinceInput) {
  if (distance <= FOLLOW_SLACK) return true;
  if (msSinceInput <= INPUT_WINDOW_MS || distance > FAR_AWAY) return false;
  return wasFollowing;
}
function scrollDown(force) {
  const s = $("chat-scroll");
  if (force) stickToBottom = true;
  if (stickToBottom && !$("view-chat").hidden && s.clientHeight) s.scrollTop = s.scrollHeight;
}
// Reflow after tab visibility, font loading, viewport changes and content growth. Never measure a hidden textarea.
let chatLayoutFrame = 0, needsInputLayout = false;
function scheduleChatLayout(input = false) {
  needsInputLayout ||= input;
  if (chatLayoutFrame) return;
  chatLayoutFrame = requestAnimationFrame(() => {
    chatLayoutFrame = 0;
    if ($("view-chat").hidden || document.hidden) return;
    if (needsInputLayout) { needsInputLayout = false; autosize(); }
    scrollDown();
  });
}
const chatResize = new ResizeObserver(() => scheduleChatLayout());
for (const el of [$("chat"), $("chat-scroll"), document.querySelector(".composer-wrap")]) chatResize.observe(el);
window.addEventListener("resize", () => scheduleChatLayout(true));
window.visualViewport?.addEventListener("resize", () => scheduleChatLayout(true));
document.addEventListener("visibilitychange", () => { if (!document.hidden) scheduleChatLayout(true); });
window.addEventListener("pageshow", () => scheduleChatLayout(true));
if (document.fonts) document.fonts.addEventListener("loadingdone", () => { fitHeader(); scheduleChatLayout(true); });
(function watchReader() {
  const s = $("chat-scroll");
  const touch = () => { lastReaderInput = Date.now(); };
  s.addEventListener("wheel", (e) => { touch(); if (e.deltaY < 0 && s.scrollTop > 0) stickToBottom = false; }, {passive: true});
  s.addEventListener("touchmove", touch, {passive: true});
  s.addEventListener("pointerdown", touch, {passive: true});
  s.addEventListener("keydown", (e) => {
    touch();
    if (["PageUp", "ArrowUp", "Home"].includes(e.key) && e.target === s && s.scrollTop > 0) stickToBottom = false;
  });
  s.addEventListener("scroll", () => {
    if ($("view-chat").hidden || !s.clientHeight) return;
    stickToBottom = followAfterScroll(s.scrollHeight - s.scrollTop - s.clientHeight, stickToBottom, Date.now() - lastReaderInput);
  }, {passive: true});
})();

$("chat").addEventListener("click", (e) => {
  const cc = e.target.closest("[data-code-copy]");
  if (cc) { copyText(cc.closest(".st-code").querySelector("pre").textContent, cc); return; }
  // an svg/html block: flip between its code and its sandboxed preview. Closing the preview also turns scripts off.
  const pv = e.target.closest("[data-preview-toggle]");
  if (pv) {
    const box = pv.closest(".st-code");
    const on = box.dataset.preview === "true";
    if (on) delete box.dataset.preview; else box.dataset.preview = "true";
    pv.setAttribute("aria-pressed", String(!on));
    pv.setAttribute("aria-label", on ? pv.dataset.previewLabel : tr("preview.showCode", "Show the code"));
    const fr = box.querySelector("iframe");
    if (on) fillPreview(fr, false, true);
    else if (!fr.dataset.opened) fillPreview(fr, false);
    return;
  }
  const rs = e.target.closest("[data-preview-scripts]");
  if (rs) {
    const fr = rs.closest(".st-code").querySelector("iframe");
    const run = fr.dataset.scripts !== "1";
    if (run && !confirm(tr("preview.confirm", "Run this code with scripts?\n\nIt runs in your browser, cut off from this chat and from the network, but it can still freeze the tab, and it is code the model wrote.\n\nOnly this block, and only until you close the preview."))) return;
    fillPreview(fr, run);
    return;
  }
  const mc = e.target.closest("[data-msg-copy]");
  if (mc) { const i = +mc.closest(".st-msg").dataset.i; copyText(messages[i].text, mc); return; }
  // a tool block: its open state lives in the message (the answer is rebuilt while it streams), so the click sets it
  const sum = e.target.closest(".tool-call > summary");
  if (sum) {
    e.preventDefault();
    const el = sum.closest(".st-msg"), m = messages[+el.dataset.i], t = m && m.tools && m.tools[+sum.parentElement.dataset.tool];
    if (!t) return;
    t.open = !t.open;
    updateAssistant(el, m, !!busy && busy.msg === m);
  }
});
$("chat").addEventListener("toggle", (e) => {
  const d = e.target;
  if (d.tagName !== "DETAILS" || !d.classList.contains("think")) return;
  if (d._auto) { d._auto = false; return; }          // our own open/close, not the user's
  d.dataset.touched = "1";
  const body = d.querySelector(".thinking");
  if (d.open && body.dataset.pending) {
    body.textContent = messages[+d.closest(".st-msg").dataset.i].reasoning; body.dir = proseDirection(body.textContent);
    delete body.dataset.pending;
    body.scrollTop = body.scrollHeight;          // reopening shows where the thinking ended
  }
}, true);

function apiMessages(draft) {       // draft: a user message not sent yet, read as the last one (the draft warm)
  const out = [], list = draft ? [...messages, draft] : messages;
  // the tool results the request re-sends, over the whole chat: the newest that fit the budget go in full
  const inHistory = (m) => m.role === "user" || !(busy && busy.msg === m);
  const results = list.filter(inHistory).flatMap((m) => ranTools(m));
  const keep = StrataBrowserMcp.historyKeep(results.map((t) => String(t.result).length));
  const kept = new Set(results.filter((_, i) => keep[i]));
  for (const m of list) {
    if (m.role === "user") {
      const imgs = (m.images || []).filter((i) => i.url);
      const text = userText(m);
      out.push({role: "user", content: imgs.length ? [{type: "text", text},
        ...imgs.map((i) => ({type: "image_url", image_url: {url: i.url}}))] : text});
    } else if (!(busy && busy.msg === m)) {            // the answer being asked for now is not history yet
      out.push(...assistantMessages(m, kept));
    }
  }
  return out;
}
// An answer that used MCP tools goes back as the model wrote it: per round the text before the calls, the calls and
// their results (as the model read them), then the rest - so the next question can build on what the tools found.
function ranTools(m) {
  return (m.tools || []).filter((t) => t.round != null && t.result != null && t.state !== "skipped");
}
function assistantMessages(m, kept) {
  const ran = ranTools(m);
  // #1392: a turn with no answer text (only reasoning, a stop before the first content token, or an error) still goes
  // back as an assistant turn, so the history keeps alternating and a reasoning model sees that it already answered.
  // The server leaves such a turn out of the prompt itself (serve/frontend.py, #843); reasoning_content rides along.
  if (!ran.length) {
    const msg = {role: "assistant", content: m.text || ""};
    if (!m.text && m.reasoning) msg.reasoning_content = m.reasoning;
    return [msg];
  }
  const out = [];
  let pos = 0;
  for (const r of [...new Set(ran.map((t) => t.round))]) {
    const calls = ran.filter((t) => t.round === r);
    const at = Math.min(Math.max(pos, calls[0].at || 0), m.text.length);
    out.push({role: "assistant", content: m.text.slice(pos, at).trim(),
              tool_calls: calls.map((t) => ({id: t.id, type: "function", function: {name: t.name, arguments: JSON.stringify(t.arguments || {})}}))});
    for (const t of calls) {
      const full = !kept || kept.has(t);                  // an older result past the chat's budget is a marker now
      const text = full ? t.result : StrataBrowserMcp.droppedMarker(String(t.result).length);
      const pictures = full && t.vision ? (t.images || []).filter((im) => safeToolMedia(im.url)) : [];
      const content = pictures.length ? [{type: "text", text}, ...pictures.map((im) =>
        ({type: "image_url", image_url: {url: "strata-tool-media:" + im.url.split("/").pop()}}))] : text;
      out.push({role: "tool", tool_call_id: t.id, content});
    }
    pos = at;
  }
  const rest = m.text.slice(pos).trim();
  if (rest) out.push({role: "assistant", content: rest});
  return out;
}

function busyHint() {
  const mode = settings.whileBusy;
  return mode === "queue" ? tr("composer.hintQueue", "Enter sends when the answer is done")
       : mode === "interject" ? tr("composer.hintInterject", "Enter stops the answer here and sends now") : "";
}
// While an answer is written, Send is off ("wait", as always) or parks the message ("queue", "interject": Chat settings)
const parksWhileBusy = () => settings.whileBusy === "queue" || settings.whileBusy === "interject";
function setBusy(on) {
  $("stop-btn").hidden = !on;
  $("send-btn").disabled = (on && !parksWhileBusy()) || !!panel;
  $("input").disabled = !!panel;
  $("composer-hint").textContent = panel ? tr("composer.finishOpen", "Save or cancel what is open above to continue")
                                         : on ? busyHint() : tr("composer.newline", "Shift+Enter: new line");
  if (settings.chatEdit) syncActions();                 // the buttons follow the state: none under the answer being written
  $("s-list").disabled = $("s-edit").disabled = !!busy || !!panel;      // they change the messages on the screen
  renderUndoBar();
  renderPending();
}

// A message sent while an answer is being written (#4004). "queue": it waits and goes when the answer is done. "interject": the
// answer stops where it is (what is written stays, marked interrupted) and the message goes at once; if a tool is running, the
// tool finishes first. Only one message waits. Off by default: with "wait" the page does nothing, as before.
function park(p, own) {
  if (!parksWhileBusy()) return;
  if (pending) { toast("warn", tr("pending.one", "A message is already waiting"), tr("pending.oneText", "Take it back or wait until it is sent.")); return; }
  pending = {...p, mode: settings.whileBusy};
  if (own) { attachments = []; renderAttachments(); $("input").value = ""; autosize(); }
  if (pending.mode === "interject") requestCut();
  setBusy(!!busy);
}
function requestCut() {
  if (!busy || busy.cut) return;
  if ((busy.msg.tools || []).some((t) => t.state === "running")) { busy.cutAfterTool = true; return; }   // let the tool finish
  busy.cut = true;
  busy.controller.abort();
}
function renderPending() {
  let el = $("pending");
  if (!pending) { if (el) el.remove(); return; }
  if (!el) {
    el = node("div", "pending");
    el.id = "pending";
    el.setAttribute("role", "status");
    el.innerHTML = "<span class=\"pending__text\"></span><span class=\"pending__actions\"><button type=\"button\" class=\"st-btn st-btn--secondary\" data-pending-now></button>" +
      "<button type=\"button\" class=\"st-btn st-btn--secondary\" data-pending-back></button></span>";
    el.querySelector("[data-pending-now]").onclick = pendingNow;
    el.querySelector("[data-pending-back]").onclick = releasePending;
    $("composer").before(el);
  }
  const quote = (pending.text || (pending.files[0] || pending.images[0] || {}).name || "").replace(/\s+/g, " ").slice(0, 70);
  const text = !busy ? tr("pending.ready", "Not sent yet: “{text}”", {text: quote})
    : pending.mode === "queue" ? tr("pending.queued", "Sends when this answer is done: “{text}”", {text: quote})
    : busy.cutAfterTool ? tr("pending.afterTool", "Waiting for the tool to finish, then sending: “{text}”", {text: quote})
    : tr("pending.cutting", "Stopping the answer, then sending: “{text}”", {text: quote});
  el.querySelector(".pending__text").textContent = text;
  const now = el.querySelector("[data-pending-now]");
  now.textContent = busy ? tr("pending.sendNow", "Send now") : tr("pending.send", "Send");
  now.hidden = !!busy && pending.mode === "interject";            // already on its way
  el.querySelector("[data-pending-back]").textContent = tr("pending.takeBack", "Take back");
}
function pendingNow() {
  if (!pending) return;
  if (busy) { pending.mode = "interject"; requestCut(); setBusy(true); return; }
  const p = pending;
  pending = null;
  setBusy(false);
  send(p);
}
// the waiting message goes back into the message box (a chat switch or a new chat must not lose it)
function releasePending() {
  if (!pending) return;
  const p = pending;
  pending = null;
  if (!$("input").value.trim()) $("input").value = p.text;
  else $("input").value = `${p.text}\n\n${$("input").value}`;
  attachments = [...p.images, ...p.files, ...attachments];
  renderAttachments(); autosize();
  setBusy(!!busy);
}
// after an answer: an interrupted one sends an interjection, a finished one sends a queued message
function settlePending(cut, finished) {
  if (!pending) return;
  if ((pending.mode === "interject" && cut) || (pending.mode === "queue" && finished)) {
    const p = pending;
    pending = null;
    setBusy(false);
    send(p);
  }
}

// the message box (or a parked message, `payload`) becomes a user turn and a reply is asked for
async function send(payload) {
  const own = !payload;
  const p = payload || {text: $("input").value.trim(), images: attachments.filter((a) => a.kind !== "file"),
                        files: attachments.filter((a) => a.kind === "file")};
  if (!p.text && !p.images.length && !p.files.length) return;
  if (panel) return;                                  // something is open above (an edit): finish it first
  if (busy) { park(p, own); return; }
  clearUndo();
  messages.push({role: "user", text: p.text, images: p.images, files: p.files, time: Date.now()});
  if (own) {
    attachments = [];
    renderAttachments();
    $("input").value = "";
    autosize();
  }
  // ChatGPT-style naming: the first question of a chat asks the model for a short name. Posted before
  // the answer, the server's FIFO runs it first, so the title is there within seconds. A chat that is
  // already named (or whose naming failed this visit) is skipped inside nameChat.
  nameChat(namingChat());
  return generateReply();
}
// The body the page posts for the conversation (draft: a user message not sent yet). One function, so a warm (POST
// /v1/prefill) reads the same prompt prefix as the real request.
function requestBody(draft) {
  const body = {model: health.model, messages: apiMessages(draft), stream: true, reasoning_effort: settings.thinking};
  if (!(settings.temperature > 0)) {
    body.temperature = 0;
  } else if (!samplingUntouched(settings)) {
    Object.assign(body, samplingFields(settings));
  }
  if (settings.seed) body.seed = +settings.seed;
  if (settings.max) body.max_tokens = +settings.max;
  if (projectionLoaded()) body.experimental_speed_projection = !!settings.esp;
  if (settings.mcp !== false) { const tools = StrataBrowserMcp.snapshot().tools; if (tools.length) body.tools = tools; }
  return body;
}

// ------------------------------------------------------------ reading the draft while you type (POST /v1/prefill)
// The engine reads the conversation with the draft while you type, so Send reads only what changed. Nothing is shown:
// the answer and the errors of a warm go to the console only.
let warmTimer = null, warmCtl = null, warmKey = null, warmPasted = false;
function cancelWarm() {
  clearTimeout(warmTimer);
  warmTimer = null;
  if (warmCtl) warmCtl.abort();
  warmCtl = null;
}
function warmDraft() {
  warmTimer = null;
  const text = $("input").value.trim();
  // pictures are not warmed: their encodes are not prefix-reusable (the server says the same for them)
  if (settings.mcp !== false && StrataBrowserMcp.snapshot().tools.length) return;
  if (!text || busy || panel || attachments.some((a) => a.kind !== "file")) return;
  const files = attachments.filter((a) => a.kind === "file");
  const key = JSON.stringify([text, files.map((f) => f.name)]);
  if (key === warmKey) return;
  warmKey = key;
  if (warmCtl) warmCtl.abort();
  const controller = new AbortController();
  warmCtl = controller;
  const draft = {role: "user", text, images: [], files, time: Date.now()};
  fetch("v1/prefill", {method: "POST", headers: headers(true), body: JSON.stringify(requestBody(draft)),
                       signal: controller.signal})
    .then((r) => r.json())
    .then((j) => console.debug("prefill", j))
    .catch((e) => console.debug("prefill", e && e.name))
    .finally(() => { if (warmCtl === controller) warmCtl = null; });
}
function scheduleWarm(ms) {
  clearTimeout(warmTimer);
  warmTimer = setTimeout(warmDraft, ms);
}

// an answer for the messages as they are: the last one is a user turn
async function generateReply() {
  cancelWarm();                                      // the server keeps a warm read that the request continues (Service.warm)
  warmKey = null;
  const m = {role: "assistant", text: "", reasoning: "", time: Date.now()};
  messages.push(m);
  renderChat();
  const el = $("chat").lastElementChild;
  const controller = new AbortController();
  busy = {controller, msg: m, el, userEl: el.previousElementSibling, userMsg: messages[messages.indexOf(m)-1], cut: false, cutAfterTool: false};
  setBusy(true);
  renderBrowserMcp();
  paintLive();
  // while it runs: under your message the prompt being read (then its read speed), under the answer the tokens so far and
  // the live decode speed (the server's live numbers, /metrics)
  const userEl = el.previousElementSibling, um0 = messages[messages.indexOf(m) - 1];
  const liveTick = setInterval(() => {
    const lv = (lastMetrics && lastMetrics.live) || {};
    const ue = userEl && userEl.querySelector(".st-msg__meta");
    if (lv.state === "reading") {
      const tot = lv.prompt_total || lv.prompt_tokens;
      if (ue && um0) ue.textContent = `${tr("chat.you", "You")} · ${timeStr(um0.time)} · reading the prompt` +
        (lv.prompt_read != null && tot ? `: ${fmt(lv.prompt_read)} of ${fmt(tot)} tokens` : tot ? ` (${fmt(tot)} tokens)` : "") +
        (lv.elapsed_s ? ` · ${fmt(lv.elapsed_s, 0)} s` : "");
    } else if (lv.state === "generating") {
      if (ue && um0 && lv.prompt_tokens)
        ue.textContent = `${tr("chat.you", "You")} · ${timeStr(um0.time)} · prompt ${fmt(lv.prompt_tokens)} tokens` +
          (lv.prefill_tok_s_mean ? ` read at ${fmt(lv.prefill_tok_s_mean, 1)} tok/s` : "");
      const sp = lv.tok_s != null ? lv.tok_s : lv.tok_s_mean;
      m.liveMeta = `${fmt(lv.generated || 0)} tokens${sp != null ? ` · decode ${fmt(sp, 1)} tok/s` : ""}`;
      const ae = el.querySelector(".meta-text");
      if (ae && !m.meta) ae.textContent = m.liveMeta;
    }
  }, 400);
  const body = requestBody();
  const completionBudget = body.max_tokens > 0 ? body.max_tokens : null;

  let firstAt = null, thinkStart = null, usage = null, timings = null, frame = 0;
  const paint = () => { frame = 0; updateAssistant(el, m, true); scrollDown(); };
  const browserTools = settings.mcp !== false ? StrataBrowserMcp.snapshot() : {map:new Map(),tools:[]};
  if (browserTools.tools.length) body.tools = browserTools.tools; else delete body.tools;
  let totalCompletion = 0, resultBudget = 12000;
  try {
    for (let round = 0; ; round++) {
    const roundStart = m.text.length, reasonStart = m.reasoning.length;
    const calls = new Map(); let finish = null, complete = false, roundUsage = null;
    const r = await fetch("v1/chat/completions", {method: "POST", headers: headers(true), body: JSON.stringify(body),
                                                   signal: controller.signal});
    if (!r.ok) {
      let msg = `HTTP ${r.status}`;
      try { msg = (await r.json()).error.message || msg; } catch (e) { /* not json */ }
      if (r.status === 401) msg = tr("toast.keyNeeded", "This server needs an API key: add it under About > Settings.");
      throw new Error(msg);
    }
    const reader = r.body.getReader(), dec = new TextDecoder();
    let buf = "";
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim();
        buf = buf.slice(nl + 1);
        if (!line.startsWith("data:")) continue;              // ": keep-alive" comments while a long prompt is read
        const data = line.slice(5).trim();
        if (data === "[DONE]") { complete = true; continue; }
        let j;
        try { j = JSON.parse(data); } catch (e) { continue; }
        if (j.error) throw new Error(j.error.message || tr("toast.engineError", "the engine reported an error"));
        if (j.usage) roundUsage = j.usage;
        if (j.timings) timings = j.timings;                  // the engine's own speeds: the prompt read and the decode
        if (j.strata_mcp) {
          onTool(m, j.strata_mcp);
          // an interjection waited for a running tool: it has its result now, so the answer can stop
          if (busy.cutAfterTool && !busy.cut && !(m.tools || []).some((t) => t.state === "running")) { busy.cut = true; controller.abort(); }
        }
        const d = (j.choices && j.choices[0] && j.choices[0].delta) || {};
        const choice = j.choices && j.choices[0];
        if (choice && choice.finish_reason) finish = choice.finish_reason;
        for (const tc of d.tool_calls || []) {
          const idx = tc.index;
          if (!Number.isInteger(idx) || idx < 0 || idx > 31) throw new Error("Invalid tool call index");
          const c = calls.get(idx) || {id:"",type:"function",function:{name:"",arguments:""}};
          if (tc.id) c.id = tc.id;
          if (tc.function) { if (tc.function.name) c.function.name += tc.function.name; if (tc.function.arguments) c.function.arguments += tc.function.arguments; }
          if (c.function.arguments.length > 8192) throw new Error("Tool arguments too large");
          calls.set(idx,c);
        }
        const lastTool = m.tools && m.tools.length ? m.tools[m.tools.length - 1] : null;   // a new round after a tool
        if (d.reasoning_content) {
          if (!firstAt) firstAt = performance.now();
          if (!thinkStart) thinkStart = performance.now();
          if (lastTool && m.reasoning && lastTool.rat === m.reasoning.length) m.reasoning += "\n\n";
          m.reasoning += d.reasoning_content;
        }
        if (d.content) {
          if (!firstAt) firstAt = performance.now();
          if (thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - thinkStart) / 1000;
          if (lastTool && m.text && lastTool.at === m.text.length) m.text += "\n\n";
          m.text += d.content;
        }
        if (!frame) frame = requestAnimationFrame(paint);
      }
    }
    if (roundUsage) { totalCompletion += roundUsage.completion_tokens || 0; usage = {...roundUsage, completion_tokens:totalCompletion}; }
    if (finish !== "tool_calls") break;
    if (completionBudget != null && totalCompletion >= completionBudget) break;
    if (completionBudget != null) body.max_tokens = completionBudget - totalCompletion;
    if (!complete || !calls.size || !body.tools || controller.signal.aborted) { if(controller.signal.aborted) throw new DOMException("Aborted","AbortError"); throw new Error("Incomplete or unexpected tool response"); }
    const roundCalls = [...calls.entries()].sort((a,b)=>a[0]-b[0]).map(x=>x[1]);
    if (roundCalls.some(c=>!c.id || !c.function.name) || new Set(roundCalls.map(c=>c.id)).size!==roundCalls.length) throw new Error("Invalid tool call response");
    const turn = {role:"assistant",content:m.text.slice(roundStart),tool_calls:roundCalls};
    if (m.reasoning.length > reasonStart) turn.reasoning_content = m.reasoning.slice(reasonStart);
    body.messages.push(turn);
    // Consent: one question per server for this round, before anything is sent (built-in Exa included). A round's
    // calls to one server share the answer, so a round does not ask again for each call.
    const decided = await roundConsent(chatId, roundCalls, browserTools.map, controller);
    for (const [i,c] of roundCalls.entries()) {
      if (controller.signal.aborted) throw new DOMException("Aborted","AbortError");
      const t=browserTools.map.get(c.function.name); let args, result, started=performance.now();
      try { args=JSON.parse(c.function.arguments || "{}"); if (!args || typeof args!=="object" || Array.isArray(args)) throw new Error("Invalid arguments"); }
      catch (_) { args=null; }
      onTool(m,{event:"call",id:c.id,name:c.function.name,server:t?t.server:"Browser MCP",tool:t?t.remote:c.function.name,arguments:args||{},round:round+1});
      if(frame) cancelAnimationFrame(frame); paint();
      try {
        if (!args) throw new Error("Invalid JSON tool arguments");
        if (!t) throw new Error("Unknown or disabled browser tool");
        if (i>=2) throw new Error("Browser tool limit: two executions per round");
        if (resultBudget <= 0) throw new Error("Browser MCP result budget reached");
        if (decided.get(t.sid) !== "allow") throw new Error("Tool call declined by user");
        result=await StrataBrowserMcp.call(t,args,controller.signal);
        if (result.text.length > resultBudget) { result.text=result.text.slice(0,resultBudget); result.truncated=true; }
        resultBudget -= result.text.length;
      } catch(e) { if(controller.signal.aborted) throw new DOMException("Aborted","AbortError"); const text=String(e.message || e); result={ok:false,text,chars:text.length,truncated:false}; }
      onTool(m,{event:"result",id:c.id,...result,ms:performance.now()-started});
      body.messages.push({role:"tool",tool_call_id:c.id,content:result.text});
      if(frame) cancelAnimationFrame(frame); paint();
      if(busy.cutAfterTool && !busy.cut) { busy.cut=true; controller.abort(); throw new DOMException("Aborted","AbortError"); }
    }
    // At most three tool rounds, then a final answer without tools.
    if(round>=2) { delete body.tools; body.tool_choice="none"; }
    }
  } catch (e) {
    if (e.name === "AbortError") m.stopped = true;
    else { m.error = e.message || String(e); toast("error", tr("toast.requestFailed", "The request failed"), m.error, 6000); }
  }
  clearInterval(liveTick);
  m.liveMeta = "";
  const ue0 = userEl && userEl.querySelector(".st-msg__meta");
  if (ue0 && um0) ue0.textContent = `${tr("chat.you", "You")} · ${timeStr(um0.time)}`;
  const cut = busy.cut;                                      // an interjection ended it: kept as written, marked interrupted
  if (cut) m.interrupted = true;
  if (thinkStart && m.thinkSecs == null) m.thinkSecs = (performance.now() - thinkStart) / 1000;
  const n = usage ? usage.completion_tokens : null;
  const ended = cut ? tr("chat.interruptedLower", "interrupted") : tr("chat.stoppedLower", "stopped");
  if (n && firstAt) {
    const secs = (performance.now() - firstAt) / 1000;
    // the speed the engine measured for decoding, else this page's own average from the first token
    const wr = timings && timings.predicted_per_second;
    const speeds = wr ? ` · ${tr("chat.decodeRate", "decode {r} tok/s", {r: fmt(wr, 1)})}` : secs > 0.25 ? ` · ${fmt(n / secs, 1)} tok/s` : "";
    m.meta = tr("chat.tokens", "{n} tokens", {n: fmt(n)}) + speeds + (m.stopped ? ` · ${ended}` : "") +
             (projectionLoaded() ? (settings.esp ? ` · ${tr("chat.projectionOn", "projection on")}` : ` · ${tr("chat.projectionOff", "projection off")}`) : "");
  } else if (m.stopped) {
    m.meta = cut ? tr("chat.interrupted", "Interrupted") : tr("chat.stopped", "Stopped");
  }
  for (const t of m.tools || []) if (t.state === "writing" || t.state === "running") { t.state = "skipped"; t.ms = null; }
  const ran = (m.tools || []).filter((t) => t.state === "done" || t.state === "error").length;
  if (ran) m.meta = `${m.meta ? `${m.meta} · ` : ""}${tr("chat.toolCalls", {one: "{n} tool call", other: "{n} tool calls"}, {n: ran})}`;
  if (m.limit) m.meta = `${m.meta || ""} · ${tr("chat.toolLimit", "stopped at the limit of {n} tool rounds (mcp.max_rounds)", {n: m.limit})}`;
  // under YOUR message: the prompt the engine read for it and how fast (the conversation cache's share is not read again)
  if (timings && um0 && um0.role === "user" && (timings.prompt_n || timings.cache_n)) {
    const read = timings.prompt_n || 0, held = timings.cache_n || 0;
    um0.meta = (read ? tr("chat.promptRead", "prompt {n} tokens read", {n: fmt(read)}) + (timings.prompt_per_second ? ` ${tr("chat.atRate", "at {r} tok/s", {r: fmt(timings.prompt_per_second, 1)})}` : "")
                     : tr("chat.promptNotReread", "prompt not re-read")) + (held ? ` · ${tr("chat.reusedTokens", "{n} tokens reused", {n: fmt(held)})}` : "");
    if (ue0) ue0.textContent = `${tr("chat.you", "You")} · ${timeStr(um0.time)} · ${um0.meta}`;
  }
  busy = null;
  renderBrowserMcp();
  setBusy(false);
  paintLive();
  if (frame) cancelAnimationFrame(frame);
  updateAssistant(el, m, false);
  saveChat();
  scrollDown();
  settlePending(cut, !m.stopped && !m.error);
  // a draft typed while the answer ran was not read (warmDraft skips while busy): read it now, the answer just ended
  if ($("input").value.trim()) scheduleWarm(0);
}

$("composer").onsubmit = (e) => { e.preventDefault(); send(); };
$("stop-btn").onclick = () => { if (busy) busy.controller.abort(); };
$("input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); }
});
function autosize() {
  const t = $("input");
  t.dir = t.value.trim() ? proseDirection(t.value) : (StrataI18n.lang === "fa" ? "rtl" : "ltr");
  if ($("view-chat").hidden || !t.clientWidth) return;
  t.style.height = "auto";
  t.style.height = `${Math.min(t.scrollHeight, (window.visualViewport?.height || innerHeight) * 0.4)}px`;
}
$("input").addEventListener("input", autosize);
// the draft is read while it is typed: 1.2 s after the last keystroke, 0.3 s after a paste (its input event comes in the same
// task, so it does not restart the timer)
$("input").addEventListener("input", () => { if (!warmPasted) scheduleWarm(1200); });
$("input").addEventListener("paste", () => {
  warmPasted = true;
  setTimeout(() => { warmPasted = false; }, 0);
  scheduleWarm(300);
});

// one chat, as before: New chat clears it, with an Undo (with the saved-chats list on, its own New chat button does this job)
$("new-btn").onclick = () => {
  if (busy) { stillWriting(); return; }
  if (panel) { closePanel(); }
  clearUndo();
  releasePending();
  if (!messages.length) return;
  const backup = messages;
  const nameBackup = store.get("chatName", "");     // the single chat's name goes with the cleared chat
  clearToolMedia();
  messages = [];
  store.set("chatName", "");
  forgetSingleName();                               // a fresh chat may be named again, even if the last call failed
  saveChat();
  renderChat();
  toast("info", tr("chat.newToast", "New chat"), tr("chat.clearedToast", "The last one was cleared."), 6000, {label: tr("undo", "Undo"), run: () => {
    if (busy || messages.length) return;                         // a new question since: the cleared chat is not put back over it
    messages = backup; store.set("chatName", nameBackup); saveChat(); renderChat();
  }});
};
$("export-btn").onclick = () => {
  if (!messages.length) { toast("info", tr("export.nothing", "Nothing to save yet")); return; }
  const tools = (m) => (m.tools || []).filter((t) => t.result != null).map((t) =>
    `<details><summary>Tool ${t.server ? `${t.server} / ` : ""}${t.tool || t.name}${t.ok ? "" : " (error)"}</summary>\n\n` +
    `\`\`\`json\n${JSON.stringify(t.arguments || {}, null, 2)}\n\`\`\`\n\n\`\`\`\n${t.result}\n\`\`\`\n\n</details>\n\n`).join("");
  const md = messages.map((m) => m.role === "user" ? `## You\n\n${m.text}\n` :
    `## ${health.model}\n\n${m.reasoning ? `<details><summary>Thinking</summary>\n\n${m.reasoning}\n\n</details>\n\n` : ""}${tools(m)}${m.text || m.error || ""}\n`).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([md], {type: "text/markdown"}));
  a.download = `strata-chat-${new Date().toISOString().slice(0, 16).replace(/[:T]/g, "-")}.md`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
};

// pictures and text files: the attach button, dropping them on the chat, or pasting a picture (issue #30)
const TEXT_EXT = /\.(txt|md|markdown|rst|tex|py|pyi|ipynb|js|mjs|cjs|ts|tsx|jsx|vue|svelte|json|jsonl|csv|tsv|log|ya?ml|toml|ini|cfg|conf|env|xml|html?|css|scss|less|c|cc|cpp|cxx|h|hh|hpp|cu|cuh|rs|go|java|kt|kts|swift|rb|php|pl|lua|r|jl|scala|sql|sh|bash|zsh|fish|ps1|psm1|bat|cmd|diff|patch|gradle|cmake|mk|dockerfile|gitignore|proto|graphql)$/i;
const MAX_TEXT_FILE = 512 * 1024;
function isTextFile(f) {
  return f.type.startsWith("text/") || /json|xml|javascript|yaml|toml|x-sh|x-python/.test(f.type) ||
         TEXT_EXT.test(f.name) || /(^|[\\/])(makefile|dockerfile|readme|license)$/i.test(f.name);
}
function addFiles(files) {
  for (const f of files) {
    if (f.type.startsWith("image/")) {
      if (!health.images) { toast("warn", tr("file.picturesOff", "Pictures are off"), tr("file.picturesOffText", "This model was set up for text only.")); continue; }
      if (f.size > 20e6) { toast("warn", tr("file.pictureBig", "Picture too large"), tr("file.pictureBigText", "{name} is over 20 MB.", {name: f.name})); continue; }
      const r = new FileReader();
      r.onload = () => { attachments.push({kind: "image", name: f.name || tr("file.pasted", "pasted image"), url: r.result}); renderAttachments(); };
      r.readAsDataURL(f);
      continue;
    }
    if (!isTextFile(f)) { toast("warn", tr("file.notText", "Not a text file"), health.images ? tr("file.notTextPictures", "{name}: attach text files (code, notes, logs, data) or pictures.", {name: f.name})
                                                              : tr("file.notTextOnly", "{name}: attach text files (code, notes, logs, data).", {name: f.name})); continue; }
    if (f.size > MAX_TEXT_FILE) { toast("warn", tr("file.big", "File too large"), tr("file.bigText", "{name} is over 512 KB.", {name: f.name})); continue; }
    const r = new FileReader();
    r.onload = () => {
      const text = String(r.result);
      if (text.includes("\u0000")) { toast("warn", tr("file.notText", "Not a text file"), tr("file.binaryText", "{name} looks like a binary file.", {name: f.name})); return; }
      attachments.push({kind: "file", name: f.name, text});
      renderAttachments();
    };
    r.readAsText(f);
  }
}
// a file's text in the message, fenced with more backticks than it contains itself
function fileBlock(f) {
  const longest = Math.max(2, ...(f.text.match(/`+/g) || []).map((s) => s.length));
  const fence = "`".repeat(longest + 1);
  return `File: ${f.name}\n${fence}\n${f.text}\n${fence}`;
}
function userText(m) {
  const files = (m.files || []).filter((f) => f.text != null);
  return [m.text, ...files.map(fileBlock)].filter((s) => s).join("\n\n");
}
function renderAttachments() {
  const box = $("attachments");
  box.hidden = !attachments.length;
  box.innerHTML = "";
  attachments.forEach((a, i) => {
    const c = document.createElement("span");
    c.className = "chip";
    c.innerHTML = icon(a.kind === "file" ? "attach" : "image", "st-icon st-icon--sm");
    c.append(a.name);
    const x = document.createElement("button");
    x.type = "button"; x.className = "st-btn st-btn--icon"; x.setAttribute("aria-label", tr("file.remove", "Remove"));
    x.innerHTML = icon("trash");
    x.onclick = () => { attachments.splice(i, 1); renderAttachments(); };
    c.appendChild(x);
    box.appendChild(c);
  });
}
$("attach-btn").onclick = () => $("file").click();
// drop files on the chat or the message box
for (const id of ["chat", "composer"]) {
  const el = $(id);
  el.addEventListener("dragover", (e) => {
    if (![...(e.dataTransfer || {}).types || []].includes("Files")) return;
    e.preventDefault();
    $("composer").classList.add("dragging");
  });
  el.addEventListener("dragleave", () => $("composer").classList.remove("dragging"));
  el.addEventListener("drop", (e) => {
    $("composer").classList.remove("dragging");
    if (!e.dataTransfer || !e.dataTransfer.files.length) return;
    e.preventDefault();
    addFiles(e.dataTransfer.files);
    $("input").focus();
  });
}
$("file").onchange = () => { addFiles($("file").files); $("file").value = ""; };
$("input").addEventListener("paste", (e) => {
  if (!health.images) return;
  const files = [...(e.clipboardData || {}).files || []].filter((f) => f.type.startsWith("image/"));
  if (files.length) { e.preventDefault(); addFiles(files); }
});

// ------------------------------------------------------------------ the chat settings drawer
function openDrawer(open) {
  $("drawer").dataset.open = String(open);
  $("drawer").setAttribute("aria-hidden", String(!open));
  $("scrim").hidden = !open;
  if (open) { loadDrawer(); loadShared(); loadMcp(); }
  document.dispatchEvent(new CustomEvent("strata:drawer", {detail: open}));
}
const checked = (id) => $(id).getAttribute("aria-checked") === "true";
const segValue = (id) => { const b = [...$(id).children].find((x) => x.getAttribute("aria-checked") === "true"); return b ? b.dataset.v : null; };
function loadDrawer(s = settings) {
  for (const b of $("s-thinking").children) b.setAttribute("aria-checked", String(b.dataset.v === s.thinking));
  $("s-temp").value = s.temperature; $("s-topp").value = s.top_p; $("s-topk").value = s.top_k;
  $("s-minp").value = s.min_p ?? 0;
  $("s-max").value = s.max; $("s-seed").value = s.seed;
  $("s-math").setAttribute("aria-checked", String(!!s.math));
  $("s-show").setAttribute("aria-checked", String(!!s.show));
  $("s-esp").setAttribute("aria-checked", String(s.esp !== false));
  $("esp-row").hidden = !projectionLoaded();
  $("s-mcp").setAttribute("aria-checked", String(s.mcp !== false));
  $("s-share").setAttribute("aria-checked", String(sharedOn));
  $("s-list").setAttribute("aria-checked", String(!!s.chatList));
  $("s-edit").setAttribute("aria-checked", String(!!s.chatEdit));
  $("s-autoname").setAttribute("aria-checked", String(s.chatAutoName !== false));
  for (const b of $("s-busy").children) b.setAttribute("aria-checked", String(b.dataset.v === (s.whileBusy || "wait")));
  outputs();
}
// "Use for other apps too": the server keeps these settings as every client's defaults (GET/POST /settings)
let sharedOn = false;
async function loadShared() {
  try {
    const r = await fetch("settings", {headers: headers()});
    if (r.ok) sharedOn = !!(await r.json()).shared;
  } catch (e) { /* an older server: the switch just stays off */ }
  $("s-share").setAttribute("aria-checked", String(sharedOn));
}
function sharedDefaults(s) {
  const d = {reasoning_effort: s.thinking};
  if (!(+s.temperature > 0)) d.temperature = 0;
  else if (!samplingUntouched(s)) Object.assign(d, samplingFields(s));
  if (s.seed) d.seed = +s.seed;
  if (s.max) d.max_tokens = +s.max;
  if (projectionLoaded()) d.experimental_speed_projection = s.esp !== false;
  return d;
}
async function saveShared(on, s) {
  const r = await fetch("settings", {method: "POST", headers: headers(true),
                                      body: JSON.stringify({defaults: on ? sharedDefaults(s) : null})});
  if (!r.ok) {
    let msg = `HTTP ${r.status}`;
    try { msg = (await r.json()).error.message || msg; } catch (e) { /* not json */ }
    throw new Error(msg);
  }
  sharedOn = !!(await r.json()).shared;
}
// the engine was started with the experimental-speed-projection control vector (INFO cvec=...)
function projectionLoaded() {
  const c = lastMetrics && lastMetrics.engine ? lastMetrics.engine.cvec : 0;
  return !!c && c !== "0";
}
function outputs() {
  const t = +$("s-temp").value;
  $("o-temp").textContent = t === 0 ? tr("drawer.greedy", "0 · greedy") : t.toFixed(2);
  $("o-topp").textContent = (+$("s-topp").value).toFixed(2);
  $("o-topk").textContent = activeSamplingDefaults === NEMO_DEFAULTS && +$("s-topk").value === 0 ? "0 · off" : $("s-topk").value;
  const sel = segValue("s-thinking");
  $("o-thinking").textContent = sel ? {none: tr("drawer.thinkNone", "answers right away"), low: tr("drawer.thinkLow", "short"),
    medium: tr("drawer.thinkMedium", "medium"), high: tr("drawer.thinkHigh", "thorough (default)"), max: "maximum"}[sel] : "";
  const busyMode = segValue("s-busy");
  $("o-busy").textContent = {wait: tr("drawer.busyWaitNote", "Send is off until the answer is done, as before."),
    queue: tr("drawer.busyQueueNote", "Your message waits and goes as soon as the answer is done."),
    interject: tr("drawer.busyInterjectNote", "The answer stops where it is (what is written stays) and your message goes at once. A tool that is running finishes first.")}[busyMode] || "";
  for (const id of ["s-topp", "s-topk", "s-minp"]) $(id).disabled = t === 0;
}
// Thinking applies on the click, the way the modern effort pill does: closing the drawer without Apply used to
// drop the choice silently (the pill and the next request kept the old level), so the slider was the only
// control that worked.  The warm prompt carries the level, so a change re-reads the draft.
function wireThinking() {
  for (const b of $("s-thinking").children) b.onclick = () => {
    for (const x of $("s-thinking").children) x.setAttribute("aria-checked", String(x === b));
    if (settings.thinking !== b.dataset.v) {
      settings.thinking = b.dataset.v;
      persistSettings();
      cancelWarm();
      warmKey = null;
      if ($("input").value.trim()) scheduleWarm(300);
    }
    outputs();
  };
}
// The levels the model's chat template takes (GET /health "efforts": none, low, medium, high or max): rebuild
// the buttons when the server names another set (NemoChonk: off/low/high/max; Qwen: off/low/medium/high).
function applyThinkingLevels(levels) {
  if (!Array.isArray(levels) || !levels.length) return;
  const box = $("s-thinking");
  if (!box || box.dataset.levels === levels.join(",")) return;
  box.dataset.levels = levels.join(",");
  const label = {none: tr("drawer.off", "Off"), low: tr("drawer.low", "Low"), medium: tr("drawer.medium", "Medium"),
                 high: tr("drawer.high", "High"), max: "Max"};
  box.replaceChildren(...levels.map((v) => {
    const b = document.createElement("button");
    b.type = "button"; b.setAttribute("role", "radio"); b.dataset.v = v;
    b.textContent = label[v] || (v.charAt(0).toUpperCase() + v.slice(1));
    return b;
  }));
  if (!levels.includes(settings.thinking)) {
    settings.thinking = levels.includes("high") ? "high" : levels[levels.length - 1];
    persistSettings();
  }
  wireThinking();
  for (const b of box.children) b.setAttribute("aria-checked", String(b.dataset.v === settings.thinking));
  outputs();
}
wireThinking();
for (const b of $("s-busy").children) b.onclick = () => { for (const x of $("s-busy").children) x.setAttribute("aria-checked", String(x === b)); outputs(); };
for (const id of ["s-temp", "s-topp", "s-topk", "s-minp"]) $(id).oninput = outputs;
for (const id of ["s-math", "s-show", "s-esp", "s-mcp", "s-share", "s-list", "s-edit", "s-autoname"]) {
  $(id).onclick = () => $(id).setAttribute("aria-checked", String($(id).getAttribute("aria-checked") !== "true"));
}
$("s-reset").onclick = () => loadDrawer(activeSamplingDefaults);
$("s-apply").onclick = async () => {
  const prev = settings;
  if (activeSamplingDefaults === NEMO_DEFAULTS &&
      (!$("s-topk").checkValidity() || !$("s-minp").checkValidity())) {
    toast("error", "Invalid sampling settings", "Top-k: 0–262144; min-p: 0–1.");
    return;
  }
  // the list and the edit controls change the messages on the screen: not while an answer is written or something is open
  const locked = !!busy || !!panel;
  settings = {thinking: segValue("s-thinking") || "high", temperature: +$("s-temp").value, top_p: +$("s-topp").value,
              top_k: +$("s-topk").value,
              ...(activeSamplingDefaults === NEMO_DEFAULTS ? {min_p: +$("s-minp").value} : {}),
              max: $("s-max").value.trim(), seed: $("s-seed").value.trim(),
              math: checked("s-math"), show: checked("s-show"), esp: checked("s-esp"), mcp: checked("s-mcp"),
              chatList: locked ? !!prev.chatList : checked("s-list"), chatEdit: locked ? !!prev.chatEdit : checked("s-edit"),
              chatAutoName: checked("s-autoname"),
              whileBusy: segValue("s-busy") || "wait"};
  persistSettings();
  renderBrowserMcp();
  StrataMath.reset();                                  // math on or off: every answer is drawn again
  if (settings.chatList !== !!prev.chatList) await setChatList(settings.chatList, true);
  if (settings.chatEdit !== !!prev.chatEdit) { clearUndo(); syncActions(); }
  if (settings.whileBusy === "wait" && pending) releasePending();    // "wait" parks nothing: a waiting message goes back to the box
  setBusy(!!busy);
  for (const el of $("chat").querySelectorAll(".st-msg--assistant")) {
    const m = messages[+el.dataset.i];
    updateAssistant(el, m, !!busy && busy.msg === m);  // the element send() holds stays the same while an answer streams
  }
  const share = checked("s-share");
  openDrawer(false);
  if (share || sharedOn) {
    try {
      await saveShared(share, settings);
      toast("success", tr("drawer.saved", "Chat settings saved"), share ? tr("drawer.savedShared", "Other apps (omp, API clients) use these settings from their next request.")
                                                                         : tr("drawer.savedOwn", "Other apps use their own settings again."));
    } catch (e) {
      toast("error", tr("drawer.savedHere", "Saved here, but not for other apps"), e.message, 6000);
    }
    return;
  }
  toast("success", tr("drawer.saved", "Chat settings saved"), settings.temperature === 0 ? tr("drawer.savedGreedy", "Greedy: the same question gives the same answer.") : "");
};
$("sampling-btn").onclick = () => openDrawer(true);
$("drawer-close").onclick = () => openDrawer(false);
$("scrim").onclick = () => openDrawer(false);
document.addEventListener("keydown", (e) => { if (e.key === "Escape" && $("drawer").dataset.open === "true") openDrawer(false); });

// ------------------------------------------------------------------ language (serve/web/i18n.js)
// The user's own choice, kept in this browser: English until they pick another. /?lang=de shows one for this visit only.
const urlLang = new URLSearchParams(location.search).get("lang");
$("lang").innerHTML = StrataI18n.LANGUAGES.map(([code, name]) => `<option value="${esc(code)}">${esc(name)}</option>`).join("");
function showMetricLanguage() {
  for (const m of METRICS) {
    const card = document.querySelector(`.metric-card[data-m="${m.key}"]`);
    if (!card) continue;
    card.querySelector(".metric-label-text").textContent = metricLabel(m.label);
    const toggle = card.querySelector(".mview");
    if (toggle) { const text = card.classList.contains("is-dial") ? tr("ui.show_as_a_graph", "Show as a graph") : tr("ui.show_as_a_dial", "Show as a dial"); toggle.title = text; toggle.setAttribute("aria-label", text); }
    const canvas = card.querySelector("canvas");
    if (canvas) canvas.setAttribute("aria-label", metricLabel(m.label));
  }
}
function showLanguage() {
  document.dispatchEvent(new Event("strata:language"));
  showMetricLanguage();
  renderMcp();
  $("lang").value = StrataI18n.lang;
  renderEmptyChat();
  setSidebar(sidebarOpen, false);
  outputs();
  renderChat();
  setBusy(!!busy);
  if (lastMetrics) render(lastMetrics);
  fitHeader(); scheduleChatLayout(true);
}
$("lang").onchange = async () => {
  store.set("lang", $("lang").value);
  await StrataI18n.setLanguage($("lang").value);
  showLanguage();
};

// ------------------------------------------------------------------ start
async function start() {
  await StrataI18n.setLanguage(urlLang || store.get("lang", "en"));
  document.dispatchEvent(new Event("strata:language"));
  showMetricLanguage();
  $("lang").value = StrataI18n.lang;
  renderEmptyChat();
  initChats();
  if (settings.chatList) await setChatList(true, false);       // the saved-chats list is read before the first draw
  setBusy(false);
  renderChat();
  const startQuestion = new URLSearchParams(location.search).get("q");   // /?q=... starts a chat (a shortcut)
  if (startQuestion) {
    const clean = new URL(location.href);
    clean.searchParams.delete("q");
    history.replaceState(null, "", clean);
  }
  loadMcp();
  loadHealth().then(() => { if (startQuestion) { $("input").value = startQuestion; send(); } });
  showTab(location.hash.slice(1) || "chat");
  poll();
  requestAnimationFrame(fitHeader);
}
// start() runs from index.html once the selected interface is ready.

// ------------------------------------------------------------------ images (POST /v1/images/generations)
$("img-form").onsubmit = async (ev) => {
  ev.preventDefault();
  const prompt = $("img-prompt").value.trim();
  if (!prompt) return;
  const body = {prompt, size: $("img-size").value, response_format: "b64_json"};
  if ($("img-seed").value !== "") body.seed = Number($("img-seed").value);
  imageBusy = true;
  $("img-go").disabled = true;
  paintLive();
  const t0 = performance.now();
  $("img-hint").textContent = tr("ui.generating_a_minute_or_more_on_a_small_gpu", "Generating… (a minute or more on a small GPU)");
  try {
    const r = await fetch("v1/images/generations", {method: "POST", headers: headers(true), body: JSON.stringify(body)});
    const j = await r.json();
    if (!r.ok) throw new Error((j.error && j.error.message) || r.statusText);
    for (const d of j.data) {
      const fig = document.createElement("figure");
      const img = document.createElement("img");
      img.src = "data:image/png;base64," + d.b64_json;
      img.alt = prompt;
      const cap = document.createElement("figcaption");
      cap.textContent = `${j.size}, seed ${d.seed}, ${((performance.now() - t0) / 1000).toFixed(0)} s: ${prompt}`;
      fig.append(img, cap);
      $("img-results").prepend(fig);
    }
    $("img-hint").textContent = tr("ui.done_right_click_an_image_to_save_it", "Done. Right-click an image to save it.");
  } catch (e) {
    $("img-hint").textContent = "";
    toast("error", tr("ui.no_image", "No image"), String(e.message || e), 8000);
  } finally {
    imageBusy = false;
    $("img-go").disabled = false;
    paintLive();
  }
};
