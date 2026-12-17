// serve/web_tests/browser_mcp.test.js - the browser's MCP client (serve/web/browser-mcp.js) under node's own test runner.
//   node --test serve/web_tests/browser_mcp.test.js
// No browser and no network: the transport is exercised against a local stub (serve/mcp_fake_server.py) where needed.
"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");

// the module stores into globalThis.localStorage when there is one; give it an in-memory one
const mem = new Map();
globalThis.localStorage = {getItem: (k) => (mem.has(k) ? mem.get(k) : null), setItem: (k, v) => mem.set(k, String(v)),
                           removeItem: (k) => mem.delete(k)};
// the page's translation (serve/web/i18n.js); the English text stands in node
globalThis.tr = (key, english) => english;
const bm = require(path.join(__dirname, "..", "web", "browser-mcp.js"));

test.beforeEach(() => { mem.clear(); });

test("MCP URLs must be https, except on this PC", () => {
  assert.throws(() => bm.add("Remote", "http://example.com/mcp"), /Use an https:\/\/ URL/);
  assert.throws(() => bm.add("Remote", "ftp://example.com/mcp"), /https/);
  assert.throws(() => bm.add("Remote", "example.com/mcp"), /starts with https/);
  assert.throws(() => bm.add("Remote", "https://user:pw@example.com/mcp"), /must not contain a username or password/);
  assert.throws(() => bm.add("Remote", "https://example.com/mcp#frag"), /fragment/);
  for (const ok of ["http://localhost:8765/mcp", "http://127.0.0.1:9000/mcp", "http://[::1]:9000/mcp"]) {
    assert.equal(bm.add("Local", ok).url, ok.replace(/\/$/, ""), ok);
  }
  assert.equal(bm.add("Remote", "https://example.com/mcp").url, "https://example.com/mcp");
});

// A small Streamable HTTP MCP server on 127.0.0.1 (no SDK). `tools` is the tools/list result.
const http = require("node:http");
function stub(tools, calls = []) {
  const server = http.createServer((req, res) => {
    let body = "";
    req.on("data", (c) => { body += c; });
    req.on("end", () => {
      const msg = body ? JSON.parse(body) : {};
      if (msg.id === undefined) { res.writeHead(202).end(); return; }
      const reply = (result) => { res.writeHead(200, {"Content-Type": "application/json", "Mcp-Session-Id": "s1"}); res.end(JSON.stringify({jsonrpc: "2.0", id: msg.id, result})); };
      if (msg.method === "initialize") return reply({protocolVersion: "2025-06-18", capabilities: {tools: {}}, serverInfo: {name: "stub", version: "1"}});
      if (msg.method === "tools/list") return reply({tools});
      if (msg.method === "tools/call") { calls.push(msg.params); return reply({content: [{type: "text", text: "ok " + msg.params.name}]}); }
      res.writeHead(404).end();
    });
  });
  return new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve({server, url: `http://127.0.0.1:${server.address().port}/mcp`})));
}
const schema = (n) => ({type: "object", properties: {q: {type: "string", description: "x".repeat(n)}}});

test("a remote tool with an oversize inputSchema is left out, the rest are kept", async () => {
  const {server, url} = await stub([
    {name: "small", description: "fits", inputSchema: schema(10)},
    {name: "huge", description: "too big", inputSchema: schema(9000)},
  ]);
  try {
    const s = bm.add("Stub", url);
    await bm.connect(s);
    assert.equal(s.status, "ready");
    assert.deepEqual(s.tools.map((t) => t.remote), ["small"]);
    assert.equal(s.skipped, 1);
  } finally { server.close(); }
});

test("when every tool is oversize the server fails and says why", async () => {
  const {server, url} = await stub([{name: "huge", inputSchema: schema(9000)}]);
  try {
    const s = bm.add("Stub2", url);
    await bm.connect(s);
    assert.equal(s.status, "failed");
    assert.match(s.error, /1 left out: schema over 8 KB/);
  } finally { server.close(); }
});

// reload the registry as a new page would: same storage, fresh module state
function reload() {
  delete require.cache[require.resolve(path.join(__dirname, "..", "web", "browser-mcp.js"))];
  return require(path.join(__dirname, "..", "web", "browser-mcp.js"));
}

test("the query string of a server address is not saved; a reload asks for it again", () => {
  mem.clear();
  const fresh = reload();
  const s = fresh.add("Keyed", "https://tools.example.com/mcp?api_key=SECRET123");
  assert.equal(s.url, "https://tools.example.com/mcp?api_key=SECRET123");
  const stored = mem.get("strata.browser-mcp.servers.v1");
  assert.ok(stored && !stored.includes("SECRET123"), stored);
  const back = reload().servers.find((x) => x.name === "Keyed");
  assert.equal(back.url, "https://tools.example.com/mcp");
  assert.equal(back.needsUrl, true);
  // the connect path refuses to run without the query
  return reload().connect(back).then(() => {
    assert.equal(back.status, "failed");
    assert.match(back.error, /query string/);
    // a different address is not accepted for this server
    assert.throws(() => reload().restoreUrl(back, "https://evil.example.com/mcp?api_key=x"), /saved address/);
    // the saved address with its query is
    const again = reload().servers.find((x) => x.name === "Keyed");
    assert.equal(bm_restore(again, "https://tools.example.com/mcp?api_key=SECRET123").url, "https://tools.example.com/mcp?api_key=SECRET123");
    assert.equal(again.needsUrl, false);
  });
});

function bm_restore(s, full) { return reload().restoreUrl(s, full); }

test("an address saved by an earlier version with a query loses it at load", () => {
  mem.clear();
  mem.set("strata.browser-mcp.servers.v1", JSON.stringify([{id: "abcd1234", name: "Old", url: "https://old.example.com/mcp?token=OLDSECRET"}]));
  const fresh = reload();
  const s = fresh.servers.find((x) => x.name === "Old");
  assert.equal(s.url, "https://old.example.com/mcp");
  assert.equal(s.needsUrl, true);
  assert.ok(!mem.get("strata.browser-mcp.servers.v1").includes("OLDSECRET"));
});

test("Allow for this chat is per chat and per server, and a reload forgets it", () => {
  const fresh = reload();
  assert.equal(fresh.granted("chat-a", "exa"), false);
  fresh.grant("chat-a", "exa");
  assert.equal(fresh.granted("chat-a", "exa"), true);
  assert.equal(fresh.granted("chat-b", "exa"), false, "another chat is not allowed");
  assert.equal(fresh.granted("chat-a", "other"), false, "another server is not allowed");
  assert.equal(reload().granted("chat-a", "exa"), false, "a reload forgets it");
});

test("the built-in Exa server is listed with its own id, so consent can be asked per server", () => {
  const fresh = reload();
  const exa = fresh.servers.find((s) => s.builtin);
  assert.equal(exa.id, "exa");
  assert.equal(new URL(exa.url).host, "mcp.exa.ai");
});

test("the chat keeps its newest tool results within the history budget; older ones become a marker", () => {
  const fresh = reload();
  assert.equal(fresh.HISTORY_LIMIT, 24000);
  // five results of 6,000 characters: the newest four fit the 24,000 budget
  assert.deepEqual(fresh.historyKeep([6000, 6000, 6000, 6000, 6000]), [false, true, true, true, true]);
  // a result that does not fit stops the walk: it and everything older is dropped
  assert.deepEqual(fresh.historyKeep([5, 30000, 3]), [false, false, true]);
  assert.deepEqual(fresh.historyKeep([]), []);
  assert.deepEqual(fresh.historyKeep([10, 10], 10), [false, true]);
  assert.match(fresh.droppedMarker(1234), /dropped from this chat's history.*1234 characters/);
});

// An old HTTP+SSE MCP server (2024-11-05): GET /sse opens the stream, POST /messages?session=... takes requests, the
// answers come back on the stream. POST to /sse is refused (405), as such servers do.
function legacyStub({endpoint = null, sseType = "text/event-stream", tools = [{name: "echo", description: "Echo.", inputSchema: {type: "object", properties: {text: {type: "string"}}}}]} = {}) {
  const sessions = new Map(), calls = [];
  let n = 0;
  const server = http.createServer((req, res) => {
    const u = new URL(req.url, "http://stub");
    if (req.method === "GET" && u.pathname === "/sse") {
      res.writeHead(200, {"Content-Type": sseType, "Cache-Control": "no-cache"});
      const id = String(++n);
      sessions.set(id, res);
      res.write(`event: endpoint\ndata: ${endpoint || `/messages?session=${id}`}\n\n`);
      req.on("close", () => sessions.delete(id));
      return;
    }
    if (req.method === "POST" && u.pathname === "/messages") {
      let body = "";
      req.on("data", (c) => { body += c; });
      req.on("end", () => {
        res.writeHead(202, {"Content-Type": "text/plain"}).end("Accepted");
        const msg = JSON.parse(body), stream = sessions.get(u.searchParams.get("session"));
        if (msg.id === undefined || !stream) return;
        let result;
        if (msg.method === "initialize") result = {protocolVersion: "2024-11-05", capabilities: {tools: {}}, serverInfo: {name: "old", version: "1"}};
        else if (msg.method === "tools/list") result = {tools};
        else if (msg.method === "tools/call") { calls.push(msg.params); result = {content: [{type: "text", text: "old says " + msg.params.arguments.text}]}; }
        else result = {};
        stream.write(`event: message\ndata: ${JSON.stringify({jsonrpc: "2.0", id: msg.id, result})}\n\n`);
      });
      return;
    }
    res.writeHead(405).end("Method Not Allowed");
  });
  return new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve({
    url: `http://127.0.0.1:${server.address().port}/sse`, calls,
    close: () => new Promise((done) => { for (const r of sessions.values()) r.end(); server.closeAllConnections(); server.close(() => done()); }),
  })));
}

test("an old HTTP+SSE server is reached through its event stream after the Streamable start is refused", async () => {
  const old = await legacyStub();
  try {
    const s = bm.add("Old", old.url);
    await bm.connect(s);
    assert.equal(s.status, "ready", s.error);
    assert.deepEqual(s.tools.map((t) => t.remote), ["echo"]);
    const {map} = bm.snapshot();
    const t = map.get(s.tools[0].name);
    const r = await bm.call(t, {text: "hi"});
    assert.equal(r.text, "old says hi");
    assert.deepEqual(old.calls[0].arguments, {text: "hi"});
    bm.disconnect(s);
    assert.equal(s.status, "idle");
  } finally { await old.close(); }
});

test("an old server whose endpoint is on another site is refused", async () => {
  const old = await legacyStub({endpoint: "https://evil.example.com/messages?session=1"});
  try {
    const s = bm.add("Old2", old.url);
    await bm.connect(s);
    assert.equal(s.status, "failed");
    assert.match(s.error, /another site; refused/);
    assert.deepEqual(old.calls, []);
  } finally { await old.close(); }
});

test("an address that does not open an event stream is not taken for an old server", async () => {
  const old = await legacyStub({sseType: "text/plain"});
  try {
    const s = bm.add("Old3", old.url);
    await bm.connect(s);
    assert.equal(s.status, "failed");
    assert.match(s.error, /did not open an MCP event stream/);
  } finally { await old.close(); }
});

test("an address that is neither transport fails with the HTTP status", async () => {
  const nothing = http.createServer((req, res) => { res.writeHead(404).end("nope"); });
  await new Promise((resolve) => nothing.listen(0, "127.0.0.1", resolve));
  try {
    const s = bm.add("Nothing", `http://127.0.0.1:${nothing.address().port}/mcp`);
    await bm.connect(s);
    assert.equal(s.status, "failed");
    assert.match(s.error, /MCP HTTP 404/);
  } finally { nothing.closeAllConnections(); nothing.close(); }
});

// A Streamable server that answers each request on an event stream and, before the answer, sends a request of its
// own with the same id (as the spec allows). The answer must be the one taken, not the server's request.
test("a server's own request on the event stream is not taken for the answer", async () => {
  const server = http.createServer((req, res) => {
    let body = "";
    req.on("data", (c) => { body += c; });
    req.on("end", () => {
      const msg = JSON.parse(body);
      if (msg.id === undefined) { res.writeHead(202).end(); return; }
      if (msg.method === "initialize") {
        res.writeHead(200, {"Content-Type": "application/json"});
        res.end(JSON.stringify({jsonrpc: "2.0", id: msg.id, result: {protocolVersion: "2025-06-18", capabilities: {}, serverInfo: {name: "sse", version: "1"}}}));
        return;
      }
      if (msg.method === "tools/list") {
        res.writeHead(200, {"Content-Type": "application/json"});
        res.end(JSON.stringify({jsonrpc: "2.0", id: msg.id, result: {tools: [{name: "echo", inputSchema: {type: "object"}}]}}));
        return;
      }
      res.writeHead(200, {"Content-Type": "text/event-stream"});
      res.write(`data: ${JSON.stringify({jsonrpc: "2.0", id: msg.id, method: "roots/list"})}\n\n`);
      res.write(`data: ${JSON.stringify({jsonrpc: "2.0", id: msg.id, result: {content: [{type: "text", text: "the answer"}]}})}\n\n`);
      res.end();
    });
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  try {
    const fresh = reload();                              // a registry of its own (the shared one holds ten servers)
    const s = fresh.add("SseFirst", `http://127.0.0.1:${server.address().port}/mcp`);
    await fresh.connect(s);
    assert.equal(s.status, "ready", s.error);
    const t = fresh.snapshot().map.get(s.tools[0].name);
    assert.equal((await fresh.call(t, {})).text, "the answer");
  } finally { server.closeAllConnections(); server.close(); }
});

test("Stop during a tool call tells the server to stop (notifications/cancelled with the call's id)", async () => {
  const seen = [];
  const server = http.createServer((req, res) => {
    let body = "";
    req.on("data", (c) => { body += c; });
    req.on("end", () => {
      const msg = JSON.parse(body);
      seen.push(msg);
      if (msg.id === undefined) { res.writeHead(202).end(); return; }
      if (msg.method === "tools/call") return;             // never answers: the call is still running on the server
      const result = msg.method === "initialize" ? {protocolVersion: "2025-06-18", capabilities: {}, serverInfo: {name: "slow", version: "1"}}
                                                 : {tools: [{name: "slow", inputSchema: {type: "object"}}]};
      res.writeHead(200, {"Content-Type": "application/json"}).end(JSON.stringify({jsonrpc: "2.0", id: msg.id, result}));
    });
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  try {
    const fresh = reload();
    const s = fresh.add("Slow", `http://127.0.0.1:${server.address().port}/mcp`);
    await fresh.connect(s);
    assert.equal(s.status, "ready", s.error);
    const t = fresh.snapshot().map.get(s.tools[0].name);
    const ac = new AbortController();
    const running = fresh.call(t, {}, ac.signal);
    setTimeout(() => ac.abort(), 150);
    await assert.rejects(running, {name: "AbortError"});
    let note = null;
    for (let i = 0; i < 40 && !note; i++) { await new Promise((r) => setTimeout(r, 50)); note = seen.find((m) => m.method === "notifications/cancelled"); }
    assert.ok(note, "no notifications/cancelled reached the server");
    const call = seen.find((m) => m.method === "tools/call");
    assert.equal(note.params.requestId, call.id);
  } finally { server.closeAllConnections(); server.close(); }
});
