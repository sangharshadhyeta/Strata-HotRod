/* Flip-clock numerals for the Monitor's readings: each character sits on its own split-flap card (a dark frame, a pale face, a hinge line across
   the middle); when a reading changes, only the cards whose character changed flip - the top half folds down, the next one falls into place.
   It dresses the numbers the page already writes (the recorder's two big readings and the vital-sign cards' values) after every poll, so the
   text underneath stays the page's own: a visually hidden copy keeps it readable to screen readers.  No animation under reduced motion.

   Fit: the numeral is sized so that the numeral plus its unit fit in the readout's box. The largest size is --flip-max (set in CSS), the smallest
   --flip-min; the size is set on the numeral as --flip-size and recomputed after every poll and whenever the box changes size.
   Each card carries a hidden strut with the same character, so the card has a real text baseline and the unit can sit on the digits' baseline. */
(function () {
  "use strict";
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const SEP = new Set([".", ",", " ", "/", ":"]);
  const last = new Map();                       // element id -> the text it showed after the last poll
  const FIT = new Set();                        // the dressed numerals (kept fitted to their boxes)

  const half = (cls, ch) => `<span class="${cls}"><i>${ch}</i></span>`;
  const e = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
  function card(ch, was) {
    const c = document.createElement("span");
    c.className = "fc";
    const flips = !still && was != null && was !== ch;
    // the static top shows the new character; the static bottom the old one until the flap lands; the two flaps are the old top, the new bottom
    c.innerHTML = '<span class="fc__face"><span class="fc__strut" aria-hidden="true">' + e(ch) + "</span>" + half("fc__t", e(ch)) + half("fc__b", e(flips ? was : ch)) +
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

  // the characters of `text` as cards (separators as plain marks of the card gap's width), flipping those that differ from `old`, aligned from the right
  function build(text, old) {
    const wrap = document.createElement("span");
    wrap.className = "flip";
    wrap.setAttribute("aria-hidden", "true");
    const a = [...text], o = old == null ? null : [...old];
    a.forEach((ch, i) => {
      if (SEP.has(ch)) {
        const s = document.createElement("span");
        s.className = ch === " " ? "fd fd--sp" : "fd";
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

  // the box a numeral must fit: the reading's own row (.rec__num) or, for the vital-sign values, the value itself
  const holderOf = (el) => el.closest(".rec__num") || el;
  const unitOf = (el) => (el.nextElementSibling && el.nextElementSibling.tagName === "SMALL" ? el.nextElementSibling : el.querySelector(":scope > small"));

  // the numeral at its largest size that fits beside its unit; below the smallest size it is allowed to run over (no reading gets that narrow)
  function fit(el) {
    const flip = el.querySelector(":scope > .flip");
    if (!flip || !el.isConnected) return;
    const holder = holderOf(el);
    const room = holder.clientWidth;
    if (!room) return;                                                       // not laid out (hidden): keep the size it had
    const cs = getComputedStyle(flip);
    const max = parseFloat(cs.getPropertyValue("--flip-max")) || parseFloat(getComputedStyle(el).fontSize) || 16;
    const min = parseFloat(cs.getPropertyValue("--flip-min")) || 16;
    flip.style.setProperty("--flip-size", max + "px");
    const u = unitOf(el);
    const beside = u ? (parseFloat(getComputedStyle(holder).columnGap) || 0) + u.getBoundingClientRect().width : 0;
    const natural = flip.getBoundingClientRect().width;                      // at the largest size
    const avail = room - beside;
    const size = natural <= avail ? max : Math.max(min, (max * avail / natural) * 0.99);
    flip.style.setProperty("--flip-size", size.toFixed(2) + "px");
  }

  const ro = typeof ResizeObserver === "function"
    ? new ResizeObserver(() => requestAnimationFrame(() => FIT.forEach((el) => (el.isConnected ? fit(el) : FIT.delete(el)))))
    : null;
  function track(el) {
    FIT.add(el);
    if (ro) ro.observe(holderOf(el));
    fit(el);
  }
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => FIT.forEach((el) => fit(el)));

  function dress(el, key) {
    if (!el) return;
    const n = el.firstChild;
    if (!n || n.nodeType !== 3) return;                                      // already dressed (the page did not rewrite it this poll)
    const text = n.nodeValue.trim();
    if (!text) return;
    const old = last.get(key);
    last.set(key, text);
    const sr = document.createElement("span");
    sr.className = "sr";
    sr.textContent = text;
    n.replaceWith(sr, build(text, old));
    track(el);
  }

  const IDS = ["rec-decode", "rec-prefill"];
  const VITALS = () => document.querySelectorAll('.metrics [id^="mv-"]');
  document.addEventListener("strata:metrics", () => {
    for (const id of IDS) dress(document.getElementById(id), id);
    for (const el of VITALS()) dress(el, el.id);
  });
})();
