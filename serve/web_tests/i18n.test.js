// serve/web_tests/i18n.test.js - the page's language switch (serve/web/i18n.js) under node's test runner.
//   node --test serve/web_tests/i18n.test.js
"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const i18n = require(path.join(__dirname, "..", "web", "i18n.js"));

// fetch that answers when the test says so, so two language choices can finish in any order
function controlledFetch() {
  const pending = new Map();
  globalThis.fetch = (url) => new Promise((resolve) => pending.set(url, (body) => resolve({ok: true, json: async () => body})));
  return {
    finish(code, catalog) { const f = pending.get(`/web/locales/${code}.json`); pending.delete(`/web/locales/${code}.json`); f(catalog); },
    has(code) { return pending.has(`/web/locales/${code}.json`); },
  };
}
const tick = () => new Promise((r) => setTimeout(r, 0));

test("a catalog that arrives after a newer choice does not overwrite it", async () => {
  const f = controlledFetch();
  const first = i18n.setLanguage("fa");          // slow
  const second = i18n.setLanguage("de");         // the user's later choice
  f.finish("de", {"chat.rewind": "Zurückspulen"});
  await second;
  f.finish("fa", {"chat.rewind": "بازگشت"});     // the older answer comes last
  await first;
  await tick();
  assert.equal(i18n.lang, "de");
  assert.equal(i18n.tr("chat.rewind", "Rewind to here"), "Zurückspulen");
});

test("English chosen after a pending catalog wins over that catalog", async () => {
  const f = controlledFetch();
  const pending = i18n.setLanguage("ja");
  const en = i18n.setLanguage("en");
  await en;
  f.finish("ja", {"chat.rewind": "巻き戻す"});
  await pending;
  assert.equal(i18n.lang, "en");
  assert.equal(i18n.tr("chat.rewind", "Rewind to here"), "Rewind to here");
});

test("the latest choice is applied when the answers come in order", async () => {
  const f = controlledFetch();
  const a = i18n.setLanguage("ko");
  f.finish("ko", {"chat.rewind": "되감기"});
  await a;
  assert.equal(i18n.lang, "ko");
  const b = i18n.setLanguage("ru");
  f.finish("ru", {"chat.rewind": "Назад"});
  await b;
  assert.equal(i18n.tr("chat.rewind", "Rewind to here"), "Назад");
});

test("a language the page does not know is English", async () => {
  assert.equal(await i18n.setLanguage("xx"), "en");
});
