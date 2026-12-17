// Browser-only MCP transport and registry. No Strata API keys or cookies are sent to remote servers.
"use strict";
(function (root) {
  const EXA = "https://mcp.exa.ai/mcp?tools=web_search_exa";
  const STORE = "strata.browser-mcp.servers.v1";
  const LIMIT = 6000, MAX_RESPONSE = 1024 * 1024, MAX_TOOLS = 16;
  // a remote tool's inputSchema is sent with every chat request, so one oversized schema would grow every prompt.
  // Tools over this size (as JSON) are left out and counted in server.skipped.
  const MAX_SCHEMA = 8 * 1024;
  const schemaSize = (schema) => { try { return JSON.stringify(schema).length; } catch (_) { return Infinity; } };
  const abortError = () => new DOMException("Aborted", "AbortError");
  // https only, because a tool call carries the conversation: plain http would send it in clear text on the network.
  // http is kept for a server on this PC (localhost, 127.0.0.1, [::1]), which never leaves the machine.
  const LOCAL_HOST = /^(localhost|127\.0\.0\.1|\[::1\])$/;
  function urlOf(value) {
    let u;
    // one message per rule: a full URL; no username, password or # fragment; https (http only for this PC)
    try { u = new URL(String(value).trim()); } catch (_) { throw new Error(tr("bm.urlFull", "Enter a full URL that starts with https://")); }
    if (u.username || u.password) throw new Error(tr("bm.urlCredentials", "The address must not contain a username or password."));
    if (u.hash) throw new Error(tr("bm.urlFragment", "The address must not contain a # fragment."));
    if (u.protocol !== "https:" && !(u.protocol === "http:" && LOCAL_HOST.test(u.hostname)))
      throw new Error(tr("bm.urlScheme", "Use an https:// URL. Plain http would send your conversation unencrypted over the network; http:// is only accepted for localhost, 127.0.0.1 and [::1] (this PC)."));
    return u.href;
  }
  // redirect:"manual" makes a redirect an opaque answer, so it can be told from a network failure and named as one
  function refuseRedirect(r) {
    if (r.type === "opaqueredirect") throw new Error(tr("bm.redirected", "The server answered with a redirect, which is refused. Enter the final address itself."));
  }
  function scopedSignal(parent, ms = 30000) {
    const c = new AbortController();
    const abort = () => c.abort(parent.reason || abortError());
    if (parent) { if (parent.aborted) abort(); else parent.addEventListener("abort", abort, {once:true}); }
    const timer = setTimeout(() => c.abort(new Error("MCP request timed out")), ms);
    return {signal:c.signal, close() { clearTimeout(timer); if (parent) parent.removeEventListener("abort", abort); }};
  }
  async function responseMessage(r, id) {
    const reader = r.body && r.body.getReader();
    if (!reader) throw new Error("Empty MCP response");
    const decoder = new TextDecoder();
    let buffer = "", size = 0;
    const sse = (r.headers.get("content-type") || "").includes("text/event-stream");
    try {
      for (;;) {
        const {value, done} = await reader.read();
        if (value) { size += value.byteLength; if (size > MAX_RESPONSE) throw new Error("MCP response too large"); buffer += decoder.decode(value, {stream:true}); }
        if (done) buffer += decoder.decode();
        if (sse) {
          let match;
          while ((match = /\r?\n\r?\n/.exec(buffer))) {
            const event = buffer.slice(0, match.index); buffer = buffer.slice(match.index + match[0].length);
            const data = event.split(/\r?\n/).filter(x => x.startsWith("data:")).map(x => x.slice(5).trimStart()).join("\n");
            // an answer has an id and no method; a request or notification from the server does not answer us
            if (data) { const j = JSON.parse(data); if (j.id === id && !Object.hasOwn(j, "method")) return j; }
          }
        }
        if (done) break;
      }
      if (!sse) { const j = JSON.parse(buffer); if (j.id === id && !Object.hasOwn(j, "method")) return j; }
      throw new Error("MCP response ID not found");
    } finally { reader.cancel().catch(() => {}); }
  }
  const VERSIONS = ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"];
  // the MCP handshake and the tool list, over any transport with rpc(method, params, signal, notify)
  async function handshake(t, signal) {
    const init = await t.rpc("initialize", {protocolVersion:"2025-06-18", capabilities:{}, clientInfo:{name:"Strata Web", version:"1.0.0"}}, signal);
    if (!VERSIONS.includes(init.protocolVersion)) throw new Error("Unsupported MCP protocol version");
    t.version = init.protocolVersion;
    await t.rpc("notifications/initialized", null, signal, true);
    const tools = []; let cursor;
    for (let i = 0; i < 8; i++) {
      const result = await t.rpc("tools/list", cursor ? {cursor} : {}, signal);
      if (!Array.isArray(result.tools)) throw new Error("Invalid MCP tools list");
      tools.push(...result.tools); cursor = result.nextCursor;
      if (!cursor || tools.length >= 100) break;
    }
    return tools;
  }
  class Transport {
    constructor(url, extra = {}) { this.url = urlOf(url); this.extra = {...extra}; this.id = 0; this.session = null; this.version = null; }
    async rpc(method, params, signal, notify = false) {
      const id = ++this.id, deadline = scopedSignal(signal);
      try {
        const headers = new Headers(this.extra);
        headers.set("Content-Type", "application/json"); headers.set("Accept", "application/json, text/event-stream");
        if (this.session) headers.set("Mcp-Session-Id", this.session);
        if (this.version) headers.set("MCP-Protocol-Version", this.version);
        const payload = {jsonrpc:"2.0", method, ...(params ? {params} : {}), ...(!notify ? {id} : {})};
        const r = await fetch(this.url, {method:"POST", headers, body:JSON.stringify(payload), signal:deadline.signal, credentials:"omit", redirect:"manual", cache:"no-store", referrerPolicy:"no-referrer"});
        refuseRedirect(r);
        if (!r.ok) {
          if (r.body) r.body.cancel().catch(() => {});
          const err = new Error(`MCP HTTP ${r.status}${r.status === 404 ? " — reconnect if the session expired" : ""}`);
          // the old HTTP+SSE transport has no POST to the address (it answers 400, 404 or 405): try it
          if (method === "initialize" && [400, 404, 405].includes(r.status)) err.legacyHint = true;
          throw err;
        }
        const session = r.headers.get("Mcp-Session-Id"); if (session) this.session = session;
        if (notify) { if (r.body) r.body.cancel().catch(() => {}); return; }
        const j = await responseMessage(r, id);
        if (j.jsonrpc !== "2.0") throw new Error("Invalid JSON-RPC response");
        if (j.error) throw new Error(String(j.error.message || "MCP error"));
        if (!Object.hasOwn(j, "result")) throw new Error("Missing MCP result");
        return j.result;
      } catch (e) {
        if ((signal && signal.aborted) || deadline.signal.aborted) {
          if (!notify && method !== "initialize") { const h = new Headers(this.extra); if (this.session) h.set("Mcp-Session-Id", this.session); if (this.version) h.set("MCP-Protocol-Version", this.version); sendCancel(this.url, h, id); }
          if (signal && signal.aborted) throw abortError();
          throw new Error("MCP request timed out");
        }
        if (e instanceof TypeError) throw new Error(tr("bm.connectFailed", "MCP connection failed (network, CORS or mixed content). Check the remote server's browser access."));
        throw e;
      } finally { deadline.close(); }
    }
    connect(signal) { return handshake(this, signal); }
    async close() {
      if (!this.session) return;
      const deadline = scopedSignal(null, 3000);
      try { const h = new Headers(this.extra); h.set("Mcp-Session-Id", this.session); if (this.version) h.set("MCP-Protocol-Version", this.version); const r = await fetch(this.url, {method:"DELETE",headers:h,signal:deadline.signal,credentials:"omit",redirect:"error",referrerPolicy:"no-referrer"}); if(r.body) r.body.cancel().catch(()=>{}); } catch (_) {} finally { deadline.close(); this.session = null; }
    }
  }
  // The old HTTP+SSE transport (MCP 2024-11-05): a GET opens an event stream, whose first event `endpoint` names the
  // address to POST requests to; the answers come back on the stream. Same safety as the Streamable transport: the
  // endpoint must be on the same origin as the server's address, and the stream and every answer are size-capped.
  // Stop (or the 30-second limit) on a request the server may still be working on: tell it, as serve/mcp.py does.
  // Fire and forget; an error here changes nothing for the page.
  function sendCancel(url, headers, id) {
    const h = new Headers(headers);
    h.set("Content-Type", "application/json"); h.set("Accept", "application/json, text/event-stream");
    const dl = scopedSignal(null, 3000);
    fetch(url, {method:"POST", headers:h, body:JSON.stringify({jsonrpc:"2.0", method:"notifications/cancelled", params:{requestId:id, reason:"stopped in the page"}}),
                signal:dl.signal, credentials:"omit", redirect:"error", cache:"no-store", referrerPolicy:"no-referrer"})
      .then((r) => { if (r.body) r.body.cancel().catch(() => {}); }, () => {})
      .finally(() => dl.close());
  }
  function withDeadline(promise, signal) {
    return new Promise((resolve, reject) => {
      const stop = () => reject(signal.aborted && signal.reason instanceof Error ? signal.reason : new Error("MCP request timed out"));
      if (signal.aborted) return stop();
      signal.addEventListener("abort", stop, {once:true});
      promise.then((v) => { signal.removeEventListener("abort", stop); resolve(v); }, (e) => { signal.removeEventListener("abort", stop); reject(e); });
    });
  }
  class LegacyTransport {
    constructor(url, extra = {}) {
      this.url = urlOf(url); this.extra = {...extra}; this.id = 0; this.version = null;
      this.post = null; this.pending = new Map(); this.ac = null; this.endpointPromise = null;
    }
    async connect(signal) {
      const deadline = scopedSignal(signal, 30000);
      this.endpointPromise = new Promise((res, rej) => { this.resolveEndpoint = res; this.rejectEndpoint = rej; });
      this.endpointPromise.catch(() => {});
      try {
        this.ac = new AbortController();
        const headers = new Headers(this.extra); headers.set("Accept", "text/event-stream");
        const r = await fetch(this.url, {method:"GET", headers, signal:this.ac.signal, credentials:"omit", redirect:"manual", cache:"no-store", referrerPolicy:"no-referrer"});
        refuseRedirect(r);
        if (!r.ok) { if (r.body) r.body.cancel().catch(() => {}); throw new Error(`MCP HTTP ${r.status} from the address: not a Streamable HTTP or an HTTP+SSE MCP server`); }
        if (!(r.headers.get("content-type") || "").includes("text/event-stream")) { if (r.body) r.body.cancel().catch(() => {}); throw new Error("The address did not open an MCP event stream"); }
        this.pump(r.body.getReader());
        this.post = await withDeadline(this.endpointPromise, deadline.signal);
        return await handshake(this, signal);
      } catch (e) {
        await this.close();
        if (signal && signal.aborted) throw abortError();
        if (deadline.signal.aborted && !(e instanceof Error && /timed out/.test(e.message))) throw new Error("MCP request timed out");
        if (e instanceof TypeError) throw new Error(tr("bm.connectFailed", "MCP connection failed (network, CORS or mixed content). Check the remote server's browser access."));
        throw e;
      } finally { deadline.close(); }
    }
    async pump(reader) {
      const dec = new TextDecoder();
      let buf = "", failure = new Error("The MCP event stream closed");
      try {
        for (;;) {
          const {value, done} = await reader.read();
          if (value) buf += dec.decode(value, {stream:true});
          if (done) buf += dec.decode();
          let m;
          while ((m = /\r?\n\r?\n/.exec(buf))) { const raw = buf.slice(0, m.index); buf = buf.slice(m.index + m[0].length); this.dispatch(raw); }
          if (buf.length > MAX_RESPONSE) throw new Error("MCP event too large");
          if (done) break;
        }
      } catch (e) { failure = e; }
      this.rejectEndpoint(failure);
      for (const p of this.pending.values()) p.rej(failure);
      this.pending.clear();
    }
    dispatch(raw) {
      let name = "message"; const data = [];
      for (const line of raw.split(/\r?\n/)) {
        if (line.startsWith("event:")) name = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).replace(/^ /, ""));
      }
      const text = data.join("\n");
      if (name === "endpoint") {
        const ep = new URL(text, this.url);
        if (ep.origin !== new URL(this.url).origin) this.rejectEndpoint(new Error("The server's message address is on another site; refused."));
        else this.resolveEndpoint(ep.href);
        return;
      }
      if (name !== "message" || !text) return;
      let j; try { j = JSON.parse(text); } catch (_) { return; }
      const p = j && j.id !== undefined ? this.pending.get(j.id) : null;
      if (p) { this.pending.delete(j.id); p.res(j); }
    }
    async rpc(method, params, signal, notify = false) {
      if (!this.post) throw new Error("MCP event stream not open");
      const id = ++this.id, deadline = scopedSignal(signal);
      let answer = null;
      if (!notify) answer = new Promise((res, rej) => this.pending.set(id, {res, rej}));
      try {
        const headers = new Headers(this.extra);
        headers.set("Content-Type", "application/json");
        if (this.version) headers.set("MCP-Protocol-Version", this.version);
        const payload = {jsonrpc:"2.0", method, ...(params ? {params} : {}), ...(!notify ? {id} : {})};
        const r = await fetch(this.post, {method:"POST", headers, body:JSON.stringify(payload), signal:deadline.signal, credentials:"omit", redirect:"manual", cache:"no-store", referrerPolicy:"no-referrer"});
        refuseRedirect(r);
        if (r.body) r.body.cancel().catch(() => {});
        if (!r.ok) throw new Error(`MCP HTTP ${r.status}`);
        if (notify) return;
        const j = await withDeadline(answer, deadline.signal);
        if (j.jsonrpc !== "2.0") throw new Error("Invalid JSON-RPC response");
        if (j.error) throw new Error(String(j.error.message || "MCP error"));
        if (!Object.hasOwn(j, "result")) throw new Error("Missing MCP result");
        return j.result;
      } catch (e) {
        if ((signal && signal.aborted) || deadline.signal.aborted) {
          if (!notify && method !== "initialize" && this.post) { const h = new Headers(this.extra); if (this.version) h.set("MCP-Protocol-Version", this.version); sendCancel(this.post, h, id); }
          if (signal && signal.aborted) throw abortError();
          throw new Error("MCP request timed out");
        }
        if (e instanceof TypeError) throw new Error(tr("bm.connectFailed", "MCP connection failed (network, CORS or mixed content). Check the remote server's browser access."));
        throw e;
      } finally { this.pending.delete(id); deadline.close(); }
    }
    async close() {
      if (this.ac) { this.ac.abort(); this.ac = null; }
      this.post = null;
      for (const p of this.pending.values()) p.rej(abortError());
      this.pending.clear();
    }
  }
  function parseHeaders(text) {
    const v = text.trim() ? JSON.parse(text) : {};
    if (!v || typeof v !== "object" || Array.isArray(v)) throw new Error("Headers must be a JSON object.");
    for (const [k, value] of Object.entries(v)) {
      if (typeof value !== "string" || /^(cookie|host|origin|referer|content-type|accept|mcp-session-id|mcp-protocol-version)$/i.test(k)) throw new Error("Invalid or reserved header: " + k);
    }
    return Object.fromEntries(new Headers(v));
  }
  let saved = [];
  try { const x = JSON.parse(root.localStorage.getItem(STORE) || "[]"); if (Array.isArray(x)) saved = x; } catch (_) {}
  const servers = [{id:"exa", name:"Exa", url:EXA, builtin:true, status:"idle", tools:[]}];
  // The query string is never saved: a ?key=... address may hold a secret. What is saved is origin + path, and a
  // server that had a query asks for the whole address again when it is connected (restoreUrl).
  const hasQuery = (u) => u.search !== "";
  for (const s of saved.slice(0, 10)) {
    try {
      if (!/^[a-z0-9]{1,16}$/.test(s.id) || s.id === "exa" || servers.some(x=>x.id===s.id)) continue;
      const u = new URL(urlOf(s.url));
      servers.push({id:s.id, name:String(s.name).slice(0,60), url:u.origin + u.pathname, needsUrl:!!s.q || hasQuery(u), status:"idle", tools:[]});
    } catch (_) {}
  }
  function save() {
    try {
      root.localStorage.setItem(STORE, JSON.stringify(servers.filter(s=>!s.builtin).map(s=>{
        const u = new URL(s.url);
        return {id:s.id, name:s.name, url:u.origin + u.pathname, q:(s.needsUrl || hasQuery(u)) ? 1 : 0};
      })));
    } catch (_) {}
  }
  if (saved.length) save();                    // rewrites what was saved: an address saved with a query loses it here
  // the whole address of a server that needs its query string again; origin and path must be the saved ones
  function restoreUrl(s, full) {
    const u = new URL(urlOf(full)), base = new URL(s.url);
    if (u.origin + u.pathname !== base.origin + base.pathname) throw new Error("Enter the saved address again, with its query string added.");
    s.url = u.href; s.needsUrl = false;
    return s;
  }
  function add(name, url) {
    if (servers.length >= 11) throw new Error("Maximum 10 custom MCP servers.");
    const id = Array.from(root.crypto.getRandomValues(new Uint8Array(8)), x=>x.toString(16).padStart(2,"0")).join("");
    const s = {id, name:String(name).trim().slice(0,60) || "MCP", url:urlOf(url), status:"idle", tools:[]};
    servers.push(s); save(); return s;
  }
  function alias(s, name, index) { return `bm_${s.id}_${index}_${name.replace(/[^a-zA-Z0-9_-]/g,"_")}`.slice(0,64); }
  async function connect(s, extra = {}) {
    if (s.status === "starting" || s.status === "ready") return;
    if (s.needsUrl) { s.status = "failed"; s.error = "Enter the full address, with its query string, to connect."; return; }
    let t = new Transport(s.url, extra); s.transport = t; s.status = "starting"; s.error = ""; s.tools = []; s.skipped = 0;
    try {
      let raw;
      try { raw = await t.connect(); }
      catch (e) {
        // an old server (HTTP+SSE) answers the Streamable start with 400/404/405: try its transport, once
        if (!e.legacyHint || s.transport !== t) throw e;
        await t.close();
        t = new LegacyTransport(s.url, extra); s.transport = t;
        raw = await t.connect();
      }
      if (s.transport !== t) { await t.close(); return; }
      const usable = raw.filter(x=>x && typeof x.name === "string" && x.name && x.inputSchema && x.inputSchema.type === "object" && (!s.builtin || x.name === "web_search_exa"));
      const fit = usable.filter(x=>schemaSize(x.inputSchema) <= MAX_SCHEMA);
      s.skipped = usable.length - fit.length;
      s.tools = fit.slice(0,MAX_TOOLS).map((x,i)=>({name:alias(s,x.name,i), remote:x.name, description:String(x.description || x.name).slice(0,2000), schema:x.inputSchema}));
      if (!s.tools.length) throw new Error(s.skipped ? `No supported tools found (${s.skipped} left out: schema over 8 KB)` : "No supported tools found");
      s.status = "ready";
    } catch (e) { if (s.transport === t) { s.status = "failed"; s.error = e.message; s.tools = []; s.transport = null; } await t.close(); }
  }
  function disconnect(s) { const t=s.transport; s.transport=null; s.status="idle"; s.tools=[]; s.error=""; if(t) t.close(); }
  function remove(s) { if(s.builtin) return; disconnect(s); const i=servers.indexOf(s); if(i>=0) servers.splice(i,1); save(); }
  // "Allow for this chat": kept in memory only, so a reload forgets it. chat = the chat's id, sid = the server's id.
  const grants = new Map();
  function grant(chat, sid) { if (!grants.has(chat)) grants.set(chat, new Set()); grants.get(chat).add(sid); }
  function granted(chat, sid) { const g = grants.get(chat); return !!g && g.has(sid); }
  function snapshot() {
    const map = new Map();
    for (const s of servers) if (s.status === "ready") for(const t of s.tools) { if(map.size>=MAX_TOOLS) break; map.set(t.name,{...t, sid:s.id, server:s.name, builtin:s.builtin, transport:s.transport}); }
    return {map, tools:Array.from(map.values(),t=>({type:"function",function:{name:t.name,description:t.description,parameters:t.schema}}))};
  }
  async function call(t, args, signal) {
    if (!t || !t.transport) throw new Error("Unknown browser MCP tool");
    if (!args || typeof args !== "object" || Array.isArray(args)) throw new Error("Tool arguments must be a JSON object");
    if (signal && signal.aborted) throw abortError();
    const r = await t.transport.rpc("tools/call", {name:t.remote, arguments:args}, signal);
    const content = Array.isArray(r.content) ? r.content.filter(x=>x && x.type === "text").map(x=>String(x.text || "")).join("\n") : "";
    const text = content || (r.structuredContent !== undefined ? JSON.stringify(r.structuredContent) : "No text result (binary content is not forwarded).");
    return {ok:!r.isError, text:text.slice(0,LIMIT), chars:text.length, truncated:text.length>LIMIT};
  }
  // Tool text kept in the chat's history, over the whole chat. Each result is still capped (LIMIT) and a message
  // gets at most 12,000 characters of results; this is what every later request re-sends. Newest results win:
  // the older ones are replaced by a marker, so the context stops growing with every tool-using turn.
  const HISTORY_LIMIT = 24000;
  function historyKeep(lengths, budget = HISTORY_LIMIT) {
    const keep = new Array(lengths.length).fill(false);
    let left = budget;
    for (let i = lengths.length - 1; i >= 0; i--) {
      if (lengths[i] > left) break;
      keep[i] = true; left -= lengths[i];
    }
    return keep;
  }
  function droppedMarker(chars) {
    return `[Tool output dropped from this chat's history to save context (${chars} characters). Call the tool again if the answer needs it.]`;
  }
  root.StrataBrowserMcp = {servers,add,remove,connect,disconnect,snapshot,call,parseHeaders,restoreUrl,grant,granted,historyKeep,droppedMarker,HISTORY_LIMIT,Transport,LegacyTransport};
  if (typeof module !== "undefined" && module.exports) module.exports = root.StrataBrowserMcp;
})(globalThis);
