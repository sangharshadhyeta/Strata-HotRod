/* Flip-clock numerals for the Monitor's readings: each character sits on its own split-flap card (a dark frame, a pale face, a hinge line across
   the middle); when a reading changes, only the cards whose character changed flip - the top half folds down, the next one falls into place.
   It dresses the numbers the page already writes (the recorder's two big readings and the vital-sign cards' values) after every poll, so the
   text underneath stays the page's own: a visually hidden copy keeps it readable to screen readers.  No animation under reduced motion. */
(function () {
  "use strict";
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const SEP = new Set([".", ",", " ", "/", ":"]);
  const last = new Map();                       // element id -> the text it showed after the last poll

  // the digit is drawn by CSS (::before, attr data-ch), so the element's text holds the reading once: the layers carry no text
  const half = (cls, ch) => `<span class="${cls}"><i data-ch="${ch}"></i></span>`;
  function card(ch, was) {
    const c = document.createElement("span");
    c.className = "fc";
    const flips = false;   // one clean digit per card at all times: no old and new digit drawn over each other during a change
    const e = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
    // the static top shows the new character; the static bottom the old one until the flap lands; the two flaps are the old top, the new bottom
    c.innerHTML = '<span class="fc__face">' + half("fc__t", e(ch)) + half("fc__b", e(flips ? was : ch)) +
      (flips ? half("fc__ft", e(was)) + half("fc__fb", e(ch)) : "") + "</span>";
    if (flips) {
      c.classList.add("go");
      setTimeout(() => {
        const b = c.querySelector(".fc__b i");
        if (b) b.textContent = ch;
        c.classList.remove("go");
        c.querySelectorAll(".fc__ft, .fc__fb").forEach((n) => n.remove());
      }, 470);
    }
    return c;
  }

  // the characters of `text` as cards (separators as small plain marks), flipping those that differ from `old`, aligned from the right
  function build(text, old) {
    const wrap = document.createElement("span");
    wrap.className = "flip";
    wrap.setAttribute("aria-hidden", "true");
    const a = [...text], o = old == null ? null : [...old];
    a.forEach((ch, i) => {
      if (SEP.has(ch)) {
        const s = document.createElement("span");
        s.className = "fd";
        s.textContent = ch === " " ? "" : ch;
        wrap.appendChild(s);
        return;
      }
      let was = null;
      if (o) { const j = i - (a.length - o.length); was = j >= 0 && !SEP.has(o[j]) ? o[j] : " "; }
      wrap.appendChild(card(ch, was));
    });
    return wrap;
  }

  function dress(el, key) {
    if (!el) return;
    const n = el.firstChild;
    if (!n || n.nodeType !== 3) return;                                      // already dressed (the page did not rewrite it this poll)
    const text = n.nodeValue.trim();
    if (!text) return;
    const old = last.get(key);
    last.set(key, text);
    const wrap = build(text, old);                                          // one copy of the reading: the wrap's label (no hidden text beside it)
    wrap.setAttribute("role", "img"); wrap.setAttribute("aria-label", text); wrap.removeAttribute("aria-hidden");
    n.replaceWith(wrap);
  }

  const IDS = ["rec-decode", "rec-prefill", "rec-dn-read", "rec-dn-decode"];
  const VITALS = () => document.querySelectorAll('.metrics [id^="mv-"]');
  document.addEventListener("strata:metrics", () => {
    for (const id of IDS) dress(document.getElementById(id), id);
    for (const el of VITALS()) dress(el, el.id);
  });
})();
