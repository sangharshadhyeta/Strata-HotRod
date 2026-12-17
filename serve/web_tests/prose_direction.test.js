// serve/web_tests/prose_direction.test.js - the reading direction of prose (serve/web/prose-direction.js).
//   node --test serve/web_tests/prose_direction.test.js
"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const {direction} = require(path.join(__dirname, "..", "web", "prose-direction.js"));

test("the first strong letter decides, the way the page always did", () => {
  assert.equal(direction("hello world"), "ltr");
  assert.equal(direction("سلام دنیا"), "rtl");
  assert.equal(direction("سلام world"), "rtl");
  assert.equal(direction("world سلام"), "rtl");              // 4 of 9 letters: at least 40% Persian
  assert.equal(direction("a long english sentence سلام"), "ltr");   // a few Persian letters among many Latin
  assert.equal(direction("שלום עולם"), "rtl");
  assert.equal(direction("123 — !!"), "auto");
  assert.equal(direction(""), "auto");
  assert.equal(direction(null), "auto");
});

test("code and links do not count", () => {
  assert.equal(direction("`سلام` only english"), "ltr");
  assert.equal(direction("https://example.com/سلام"), "auto");
});

test("a long text is read from its first 4,000 characters", () => {
  const persian = "سلام دنیا ".repeat(600);                  // 6,000 characters, all Persian
  assert.equal(direction(persian), "rtl");
  const latin = "hello world ".repeat(600) + "سلام";        // the Persian is past the sample
  assert.equal(direction(latin), "ltr");
});

test("a diacritic on an Arabic letter is not counted as a letter", () => {
  assert.equal(direction("بَََ"), "rtl");   // ba with fatha marks: first letter is Arabic
});
