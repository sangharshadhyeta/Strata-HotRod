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
const bm = require(path.join(__dirname, "..", "web", "browser-mcp.js"));

test.beforeEach(() => { mem.clear(); });

test("MCP URLs must be https, except on this PC", () => {
  assert.throws(() => bm.add("Remote", "http://example.com/mcp"), /Use an https:\/\/ URL/);
  assert.throws(() => bm.add("Remote", "ftp://example.com/mcp"), /https/);
  assert.throws(() => bm.add("Remote", "example.com/mcp"), /starts with https/);
  assert.throws(() => bm.add("Remote", "https://user:pw@example.com/mcp"), /without a username/);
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
