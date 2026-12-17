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
