// serve/web/prose-direction.js - the reading direction of a prose block (rtl or ltr; auto when it has no letters).
// Pure, so it can be tested without a page (serve/web_tests/prose_direction.test.js).
"use strict";
(function (root) {
  // Only the start of a long text decides, and the decision is the same as for the whole text: the first strong
  // letter, or 40% of the letters being Arabic or Hebrew script. The sample keeps a long reasoning stream cheap
  // to repaint (it is asked for on every frame while the stream runs).
  const SAMPLE = 4000;
  const STRONG_RTL = /[\p{Script=Arabic}\p{Script=Hebrew}]/u;
  function direction(value) {
    const text = String(value || "").slice(0, SAMPLE).replace(/`[^`]*`/g, "").replace(/https?:\/\/[^\s]+/g, "");
    const letters = text.match(/\p{Letter}/gu);            // one native scan, no per-character array
    if (!letters) return "auto";
    // a letter that is also Arabic or Hebrew script (a combining mark is not a letter, so it is not counted)
    const rtl = (text.match(/(?=\p{Letter})[\p{Script=Arabic}\p{Script=Hebrew}]/gu) || []).length;
    return rtl && (STRONG_RTL.test(letters[0]) || rtl / letters.length >= 0.4) ? "rtl" : "ltr";
  }
  const api = {direction};
  root.StrataProseDirection = api;
  if (typeof module !== "undefined" && module.exports) module.exports = api;
})(typeof globalThis !== "undefined" ? globalThis : this);
