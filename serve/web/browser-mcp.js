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
    try { u = new URL(String(value).trim()); } catch (_) { throw new Error("Enter a full URL that starts with https://"); }
    if (u.username || u.password || u.hash) throw new Error("Use a URL without a username, password or # fragment.");
    if (u.protocol !== "https:" && !(u.protocol === "http:" && LOCAL_HOST.test(u.hostname)))
      throw new Error("Use an https:// URL. Plain http would send your conversation unencrypted over the network; http:// is only accepted for localhost, 127.0.0.1 and [::1] (this PC).");
    return u.href;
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
            if (data) { const j = JSON.parse(data); if (j.id === id) return j; }
          }
        }
        if (done) break;
      }
      if (!sse) { const j = JSON.parse(buffer); if (j.id === id) return j; }
      throw new Error("MCP response ID not found");
    } finally { reader.cancel().catch(() => {}); }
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
        const r = await fetch(this.url, {method:"POST", headers, body:JSON.stringify(payload), signal:deadline.signal, credentials:"omit", redirect:"error", cache:"no-store", referrerPolicy:"no-referrer"});
        if (!r.ok) { if (r.body) r.body.cancel().catch(() => {}); throw new Error(`MCP HTTP ${r.status}${r.status === 404 ? " — reconnect if the session expired" : ""}`); }
        const session = r.headers.get("Mcp-Session-Id"); if (session) this.session = session;
        if (notify) { if (r.body) r.body.cancel().catch(() => {}); return; }
        const j = await responseMessage(r, id);
        if (j.jsonrpc !== "2.0") throw new Error("Invalid JSON-RPC response");
        if (j.error) throw new Error(String(j.error.message || "MCP error"));
        if (!Object.hasOwn(j, "result")) throw new Error("Missing MCP result");
        return j.result;
      } catch (e) {
        if (signal && signal.aborted) throw abortError();
        if (deadline.signal.aborted) throw new Error("MCP request timed out");
        if (e instanceof TypeError) throw new Error("MCP connection failed (network, CORS or mixed content). Check the remote server's browser access.");
        throw e;
      } finally { deadline.close(); }
    }
    async connect(signal) {
      const init = await this.rpc("initialize", {protocolVersion:"2025-06-18", capabilities:{}, clientInfo:{name:"Strata Web", version:"1.0.0"}}, signal);
      if (!["2025-03-26", "2025-06-18", "2025-11-25"].includes(init.protocolVersion)) throw new Error("Unsupported MCP protocol version");
      this.version = init.protocolVersion;
      await this.rpc("notifications/initialized", null, signal, true);
      const tools = []; let cursor;
      for (let i = 0; i < 8; i++) {
        const result = await this.rpc("tools/list", cursor ? {cursor} : {}, signal);
        if (!Array.isArray(result.tools)) throw new Error("Invalid MCP tools list");
        tools.push(...result.tools); cursor = result.nextCursor;
        if (!cursor || tools.length >= 100) break;
      }
      return tools;
    }
    async close() {
      if (!this.session) return;
      const deadline = scopedSignal(null, 3000);
      try { const h = new Headers(this.extra); h.set("Mcp-Session-Id", this.session); if (this.version) h.set("MCP-Protocol-Version", this.version); const r = await fetch(this.url, {method:"DELETE",headers:h,signal:deadline.signal,credentials:"omit",redirect:"error",referrerPolicy:"no-referrer"}); if(r.body) r.body.cancel().catch(()=>{}); } catch (_) {} finally { deadline.close(); this.session = null; }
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
    const t = new Transport(s.url, extra); s.transport = t; s.status = "starting"; s.error = ""; s.tools = []; s.skipped = 0;
    try {
      const raw = await t.connect();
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
  root.StrataBrowserMcp = {servers,add,remove,connect,disconnect,snapshot,call,parseHeaders,restoreUrl,grant,granted,historyKeep,droppedMarker,HISTORY_LIMIT,Transport};
  if (typeof module !== "undefined" && module.exports) module.exports = root.StrataBrowserMcp;
})(globalThis);
