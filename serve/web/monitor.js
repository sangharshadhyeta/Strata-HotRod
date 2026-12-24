"use strict";
const $ = id => document.getElementById(id);
let selected = null, detail = null, pane = "input", records = [], state = null, operating = false, stamp = "", actionError = "";
let apiKey = sessionStorage.getItem("strata.monitor.key") || "";
try { document.documentElement.dataset.theme = localStorage.getItem("strata.theme") || "dark"; } catch (_) {}
const seconds = n => typeof n === "number" ? `${n.toFixed(2)} s` : "—";
const speed = n => typeof n === "number" ? n.toFixed(1) : "—";
const active = r => !["completed", "error", "disconnected"].includes(r.state);
function text(id, value) { const el = $(id); if (el.textContent !== String(value)) el.textContent = value; }
async function api(path, body) {
  const response = await fetch(path, {cache:"no-store", headers:{...(apiKey ? {Authorization:`Bearer ${apiKey}`} : {}), ...(body !== undefined ? {"Content-Type":"application/json"} : {})}, ...(body !== undefined ? {method:"POST", body:JSON.stringify(body)} : {})});
  const value = await response.json();
  if (!response.ok) {
    if (response.status === 401) $("auth").hidden = false;
    throw new Error(value.error?.message || `HTTP ${response.status}`);
  }
  return value;
}
function notice(message) { $("error").hidden = !message; text("error", message || ""); }
function requestState(value) {
  switch (value) {
    case "completed": return tr("ui.completed", "Completed");
    case "error": return tr("tool.error", "Error");
    case "disconnected": return tr("ui.disconnected_retrying", "Disconnected · retrying");
    case "loading": return tr("ui.loading", "Loading");
    case "generating": return tr("ui.generating", "Generating");
    case "queued": return tr("ui.queued", "Queued");
    case "reading": return tr("ui.reading", "Reading");
    case "idle": return tr("pill.idle", "Idle");
    case "unloaded": return tr("pill.unloaded", "Unloaded");
    default: return value;
  }
}
function list() {
  const query = $("search").value.toLowerCase(), filter = $("filter").value;
  const visible = records.filter(r => `${r.id} ${r.path} ${r.model}`.toLowerCase().includes(query) && (filter === "all" || (filter === "active" ? active(r) : r.state === filter)));
  const nextStamp = JSON.stringify([visible, selected]);
  if (stamp === nextStamp) return;
  stamp = nextStamp;
  const focusId = document.activeElement?.dataset.request;
  $("requests").replaceChildren();
  if (!visible.length) {
    const empty = document.createElement("div"); empty.className = "empty";
    empty.textContent = records.length ? tr("ui.no_matching_requests", "No matching requests.") : tr("ui.no_requests_yet_api_calls_will_appear_here_automatically", "No requests yet. API calls will appear here automatically.");
    $("requests").append(empty);
  }
  for (const r of visible) {
    const button = document.createElement("button"); button.className = `request${selected === r.id ? " selected" : ""}`;
    button.dataset.request = r.id; button.setAttribute("aria-label", tr("ui.request_id", "Request {id}", {id: r.id})); button.setAttribute("aria-pressed", String(selected === r.id));
    const row = document.createElement("div"); row.className = "row";
    const time = document.createElement("span"); time.textContent = new Date(r.started_at * 1000).toLocaleTimeString();
    const tag = document.createElement("span"); tag.className = `tag ${r.state}`; tag.textContent = requestState(r.state);
    row.append(time, tag);
    const endpoint = document.createElement("div"); endpoint.className = "endpoint"; endpoint.textContent = `POST ${r.path}`;
    const meta = document.createElement("div"); meta.className = "small";
    meta.textContent = `${r.id} · ${seconds(r.wallclock_s)} · ${r.stream ? tr("ui.stream", "stream") : tr("ui.json_response", "JSON response")}${r.http_status ? ` · HTTP ${r.http_status}` : ""}`;
    button.append(row, endpoint, meta);
    button.onclick = async () => { selected = r.id; detail = null; list(); await showDetail(); };
    $("requests").append(button);
    if (focusId === r.id) button.focus({preventScroll:true});
  }
}
function content() {
  if (!detail) return;
  let value = detail[pane] || (pane === "response" && detail.stream ? tr("ui.streaming_response_see_output_and_the_request_error_if_any", "Streaming response: see Output and the request error, if any.") : tr("ui.no_content", "No content."));
  if (pane === "output") { try { value = JSON.stringify(JSON.parse(value), null, 2); } catch (_) {} }
  text("content", value);
  const note = pane === "output" && detail.error ? tr("ui.raw_model_output_retained_for_diagnosis_the_api_returned_an_error", "Raw model output retained for diagnosis. The API returned an error.") : pane === "input" ? tr("ui.original_request_body", "Original request body.") : pane === "output" ? tr("ui.model_answer_json_is_formatted_here_for_readability", "Model answer. JSON is formatted here for readability.") : pane === "reasoning" ? tr("ui.separate_reasoning_content_when_enabled", "Separate reasoning content, when enabled.") : tr("ui.api_response_body", "API response body.");
  text("content-note", note + (detail[`${pane}_truncated`] ? (" " + tr("ui.monitor_capture_truncated_at_256k_characters_the_api_response_was_not_short", "Monitor capture truncated at 256K characters; the API response was not shortened.")) : ""));
}
async function showDetail() {
  if (!selected) return;
  const id = selected;
  const value = await api(`/api/requests?id=${encodeURIComponent(id)}`);
  if (selected !== id) return;
  detail = value; $("selection").hidden = false; $("no-selection").hidden = true;
  text("detail-title", `${value.id} · ${value.path}`);
  text("detail-status", requestState(value.state)); $("detail-status").className = `tag ${value.state}`;
  text("detail-time", new Date(value.started_at * 1000).toLocaleString());
  text("detail-wall", seconds(value.wallclock_s ?? ((Date.now() / 1000) - value.started_at)));
  text("detail-load", seconds(value.load_s)); text("detail-queue", seconds(value.queue_s)); text("detail-first", seconds(value.first_token_s));
  text("detail-prompt", value.usage?.prompt_tokens ?? value.usage?.input_tokens ?? "—");
  text("detail-tokens", value.usage?.completion_tokens ?? value.usage?.output_tokens ?? "—");
  text("detail-speed", speed(value.timings?.predicted_per_second)); text("detail-format", value.response_format || "text");
  $("detail-error").hidden = !value.error; text("detail-error", value.error?.message || ""); content();
}
async function refresh() {
  try {
    const [status, history] = await Promise.all([api("/v1/status"), api("/api/requests")]);
    state = status; records = history.requests;
    status.loaded = history.loaded; status.auto_load = history.auto_load;
    if (selected && !records.some(r => r.id === selected)) {
      selected = detail = null; $("selection").hidden = true; $("no-selection").hidden = false;
    }
    const inflight = Math.max(status.activity.in_flight, records.filter(active).length);
    const loading = records.some(r => r.state === "loading");
    text("loaded", loading ? tr("model.loading", "Loading…") : inflight ? tr("ui.in_use", "In use") : status.loaded ? tr("ui.loaded", "Loaded") : tr("pill.unloaded", "Unloaded"));
    $("model-state").className = `value ${inflight || loading ? "busy" : status.loaded ? "loaded" : ""}`;
    text("model", status.model); text("count", records.length);
    text("active", inflight ? tr("ui.n_active_queued", "{n} active / queued", {n: inflight}) : status.auto_load ? tr("ui.loads_automatically_on_the_next_request", "Loads automatically on the next request") : tr("ui.no_active_requests", "No active requests"));
    const last = records.find(r => !active(r));
    text("wall", last ? seconds(last.wallclock_s) : "—"); text("speed", speed(last?.timings?.predicted_per_second));
    $("load").disabled = operating || Boolean(inflight) || status.loaded; $("unload").disabled = operating || Boolean(inflight) || !status.loaded;
    list(); if (selected) await showDetail();
    text("updated", tr("ui.live_updated_time", "Live · updated {time}", {time: new Date().toLocaleTimeString(StrataI18n.lang)}));
    if (!operating) notice(actionError);
  } catch (error) { notice(error.message); text("updated", tr("ui.disconnected_retrying", "Disconnected · retrying")); $("load").disabled = $("unload").disabled = true; }
}
async function control(load) {
  actionError = "";
  operating = true; $("load").disabled = $("unload").disabled = true;
  text("loaded", load ? tr("model.loading", "Loading…") : tr("model.unloading", "Unloading…"));
  try { await api(load ? "/load" : "/unload", {}); notice(""); }
  catch (error) { actionError = error.message; notice(actionError); }
  finally { operating = false; await refresh(); }
}
$("load").onclick = () => control(true); $("unload").onclick = () => control(false);
$("key").onclick = () => { $("auth").hidden = !$("auth").hidden; if (!$("auth").hidden) $("api-key").focus(); };
$("auth").onsubmit = async event => { event.preventDefault(); apiKey = $("api-key").value.trim(); sessionStorage.setItem("strata.monitor.key", apiKey); $("auth").hidden = true; await refresh(); };
$("theme").onclick = () => { const theme = document.documentElement.dataset.theme === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = theme; localStorage.setItem("strata.theme", theme); };
$("search").oninput = list; $("filter").onchange = list;
document.querySelectorAll("[data-pane]").forEach(button => { button.onclick = () => { pane = button.dataset.pane; document.querySelectorAll("[data-pane]").forEach(b => b.setAttribute("aria-selected", String(b === button))); content(); }; });
$("copy").onclick = async () => { try { await navigator.clipboard.writeText($("content").textContent); text("copy", tr("ui.copied", "Copied")); setTimeout(() => text("copy", tr("chat.copy", "Copy")), 1500); } catch (_) { notice(tr("ui.clipboard_unavailable_select_the_text_to_copy_it", "Clipboard unavailable; select the text to copy it.")); } };
async function poll() { await refresh(); setTimeout(poll, 2000); }
const languageSelect = $("monitor-lang");
for (const [code, name] of StrataI18n.LANGUAGES) languageSelect.add(new Option(name, code));
function savedLanguage() { try { return JSON.parse(localStorage.getItem("strata.lang")) || "en"; } catch (_) { return "en"; } }
async function changeLanguage(code) {
  await StrataI18n.setLanguage(code);
  languageSelect.value = StrataI18n.lang;
  stamp = "";
}
languageSelect.onchange = async () => {
  await changeLanguage(languageSelect.value);
  try { localStorage.setItem("strata.lang", JSON.stringify(StrataI18n.lang)); } catch (_) {}
  await refresh();
};
window.addEventListener("storage", async event => {
  if (event.key === "strata.lang") { await changeLanguage(savedLanguage()); await refresh(); }
});
(async () => { await changeLanguage(new URLSearchParams(location.search).get("lang") || savedLanguage()); poll(); })();
