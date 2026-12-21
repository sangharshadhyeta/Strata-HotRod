/* The page's controls as a hot rod's: mechanical toggle switches where the buttons were, rotary knobs for the sliders and the bounded
   model defaults (with a DEFAULT detent where an empty value means "the default"), rotary selector switches for the choices.
   Every one drives the page's own control underneath - the button is clicked, the input gets its value and its input / change
   events - so app.js works as before; the originals stay in the page (hidden from the eye, not from the code).  Each control is
   keyboard-operable (arrows, Page Up / Down, Home / End, Space / Enter) and says its value to a screen reader. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);

  // ------------------------------------------------------------------ toggles, in place of the page's buttons
  const TOGGLES = [
    {target: "unload-btn", host: ".plate-mount", label: "Model", lamp: "var(--teal-hi)", name: "Model loaded", on: (t) => /^unload/i.test(t.textContent.trim())},
    {target: "theme-btn", label: "Night", lamp: "var(--mustard)", name: "Dark theme", on: () => document.documentElement.dataset.theme === "dark"},
    {target: "tl-engine", label: "Record", lamp: "var(--candy-hi)", name: "Record the engine's timeline", on: (t) => t.getAttribute("aria-pressed") === "true"},
    {target: "tl-btn", label: "Freeze", lamp: "var(--mustard)", name: "Freeze the timeline", on: (t) => t.getAttribute("aria-pressed") === "true"},
    {target: "req-all", label: "All laps", lamp: "var(--teal-hi)", name: "Show every request", on: () => typeof reqShowAll !== "undefined" && !!reqShowAll},
  ];
  const made = [];
  for (const spec of TOGGLES) {
    const src = $(spec.target);
    if (!src) continue;
    const t = document.createElement("button");
    t.type = "button";
    t.className = "tog";
    t.setAttribute("role", "switch");
    t.setAttribute("aria-label", spec.name);
    t.style.setProperty("--lamp", spec.lamp);
    t.innerHTML = '<span class="tog__lamp"></span><span class="tog__label"></span><span class="tog__plate"><span class="tog__lever"></span></span>';
    t.querySelector(".tog__label").textContent = spec.label;
    t.addEventListener("click", () => { if (!src.disabled && !src.hidden) src.click(); setTimeout(syncToggles, 50); setTimeout(syncToggles, 400); });
    const host = spec.host && document.querySelector(spec.host);
    if (host) host.appendChild(t); else src.insertAdjacentElement("beforebegin", t);
    src.classList.add("tog-src");
    made.push({spec, src, t});
  }
  function syncToggles() {
    for (const {spec, src, t} of made) {
      t.hidden = src.hidden;
      t.disabled = src.disabled;
      t.setAttribute("aria-checked", !src.disabled && spec.on(src) ? "true" : "false");
      t.title = src.title || (src.textContent || "").trim() || spec.name;
    }
  }
  const tmo = new MutationObserver(syncToggles);
  for (const {src} of made) tmo.observe(src, {attributes: true, childList: true, characterData: true, subtree: true});
  tmo.observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});
  document.addEventListener("strata:metrics", syncToggles);
  syncToggles();

  // ------------------------------------------------------------------ shared: watch a control's value when the page sets it in code
  function watchValue(el, proto, onSet) {
    const d = Object.getOwnPropertyDescriptor(proto, "value");
    Object.defineProperty(el, "value", {configurable: true, get() { return d.get.call(this); }, set(v) { d.set.call(this, v); onSet(); }});
  }
  const fire = (el, type) => el.dispatchEvent(new Event(type, {bubbles: true}));
  const decimals = (step) => (String(step).split(".")[1] || "").length;
  const SWEEP = 270, A0 = -135;

  // ------------------------------------------------------------------ the rotary knob
  // input: the page's range or number input; o: {min, max, step, def} - def true: one detent below min means "default" (the input empty)
  function knob(input, o) {
    const min = o.min, max = o.max, step = o.step, dec = decimals(step), steps = Math.round((max - min) / step) + (o.def ? 1 : 0);
    const k = document.createElement("div");
    k.className = "knob";
    k.tabIndex = 0;
    k.setAttribute("role", "slider");
    k.setAttribute("aria-label", o.name || input.getAttribute("aria-label") || input.id);
    k.setAttribute("aria-valuemin", "0");
    k.setAttribute("aria-valuemax", String(steps));
    let ticks = "";
    for (let i = 0; i <= 20; i++) {
      const a = ((A0 + (SWEEP * i) / 20) * Math.PI) / 180, r0 = i % 5 ? 41 : 38;
      ticks += `<line x1="${(50 + r0 * Math.sin(a)).toFixed(1)}" y1="${(50 - r0 * Math.cos(a)).toFixed(1)}" x2="${(50 + 45 * Math.sin(a)).toFixed(1)}" y2="${(50 - 45 * Math.cos(a)).toFixed(1)}" class="${i % 5 ? "" : "major"}"/>`;
    }
    k.innerHTML = `<svg viewBox="0 0 100 100" class="knob__scale" aria-hidden="true">${ticks}
        <text x="12" y="99" class="knob__end">${o.def ? "DEF" : fmt(min)}</text><text x="88" y="99" class="knob__end" text-anchor="end">${fmt(max)}</text></svg>
      <div class="knob__cap"><i class="knob__mark"></i></div><output class="knob__val"></output>`;
    function fmt(v) { return Number(v).toFixed(dec); }
    // position: 0 .. steps (0 is DEFAULT when def)
    const toPos = () => {
      const s = String(input.value).trim();
      if (o.def && s === "") return 0;
      const v = Math.min(max, Math.max(min, Number(s)));
      return Math.round((v - min) / step) + (o.def ? 1 : 0);
    };
    const toValue = (p) => (o.def && p === 0 ? "" : fmt(min + (p - (o.def ? 1 : 0)) * step));
    let pos = 0;
    function show() {
      pos = toPos();
      const f = steps ? pos / steps : 0;
      k.querySelector(".knob__cap").style.transform = `rotate(${A0 + SWEEP * f}deg)`;
      const text = o.def && pos === 0 ? "DEFAULT" : fmt(min + (pos - (o.def ? 1 : 0)) * step);
      k.querySelector(".knob__val").textContent = text;
      k.setAttribute("aria-valuenow", String(pos));
      k.setAttribute("aria-valuetext", text);
      k.classList.toggle("knob--def", o.def && pos === 0);
    }
    function set(p, final) {
      p = Math.max(0, Math.min(steps, Math.round(p)));
      if (p === pos && !final) return;
      input.value = toValue(p);
      fire(input, "input");
      if (final) fire(input, "change");
    }
    watchValue(input, input instanceof HTMLSelectElement ? HTMLSelectElement.prototype : HTMLInputElement.prototype, show);
    input.addEventListener("input", show);
    input.addEventListener("change", show);
    // turning it: drag up or right to raise, down or left to lower; the wheel; the keys
    let drag = null;
    k.addEventListener("pointerdown", (e) => { drag = {x: e.clientX, y: e.clientY, p: pos}; k.setPointerCapture(e.pointerId); k.classList.add("knob--turning"); e.preventDefault(); });
    k.addEventListener("pointermove", (e) => { if (!drag) return; const d = (drag.y - e.clientY) + (e.clientX - drag.x); set(drag.p + d / Math.max(2, 160 / steps)); });
    const end = () => { if (!drag) return; drag = null; k.classList.remove("knob--turning"); set(pos, true); };
    k.addEventListener("pointerup", end);
    k.addEventListener("pointercancel", end);
    k.addEventListener("wheel", (e) => { e.preventDefault(); set(pos + (e.deltaY < 0 ? 1 : -1), true); }, {passive: false});
    k.addEventListener("keydown", (e) => {
      const big = Math.max(1, Math.round(steps / 10));
      const m = {ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1, PageUp: big, PageDown: -big}[e.key];
      if (m) { set(pos + m, true); e.preventDefault(); }
      else if (e.key === "Home") { set(0, true); e.preventDefault(); }
      else if (e.key === "End") { set(steps, true); e.preventDefault(); }
    });
    input.insertAdjacentElement("afterend", k);
    input.classList.add("knob-src");
    show();
    return k;
  }

  // ------------------------------------------------------------------ the rotary selector switch (a select's options as detents)
  function selector(sel, name) {
    const n = sel.options.length;
    if (n < 2 || n > 10) return null;
    const span = n <= 3 ? 100 : 150, angles = [...Array(n)].map((_, i) => -span / 2 + (span * i) / (n - 1));
    const s = document.createElement("div");
    s.className = "sel";
    s.tabIndex = 0;
    s.setAttribute("role", "slider");
    s.setAttribute("aria-label", name);
    s.setAttribute("aria-valuemin", "0");
    s.setAttribute("aria-valuemax", String(n - 1));
    s.innerHTML = [...sel.options].map((o, i) => {
      const a = (angles[i] * Math.PI) / 180;
      return `<span class="sel__pos" style="left:calc(50% + ${(44 * Math.sin(a)).toFixed(1)}px);top:calc(62% - ${(42 * Math.cos(a)).toFixed(1)}px)">${o.textContent}</span>`;
    }).join("") + '<div class="sel__cap"><i class="sel__mark"></i></div>';
    function show() {
      const i = Math.max(0, sel.selectedIndex);
      s.querySelector(".sel__cap").style.transform = `rotate(${angles[i]}deg)`;
      s.querySelectorAll(".sel__pos").forEach((p, j) => p.classList.toggle("on", j === i));
      s.setAttribute("aria-valuenow", String(i));
      s.setAttribute("aria-valuetext", sel.options[i] ? sel.options[i].textContent : "");
    }
    function to(i) { i = (i + n) % n; if (i === sel.selectedIndex) return; sel.selectedIndex = i; fire(sel, "input"); fire(sel, "change"); show(); }
    s.addEventListener("click", (e) => {
      const p = e.target.closest(".sel__pos");
      to(p ? [...s.querySelectorAll(".sel__pos")].indexOf(p) : sel.selectedIndex + 1);
    });
    s.addEventListener("keydown", (e) => {
      const m = {ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1, " ": 1, Enter: 1}[e.key];
      if (m) { to(sel.selectedIndex + m); e.preventDefault(); }
    });
    watchValue(sel, HTMLSelectElement.prototype, show);
    sel.addEventListener("change", show);
    sel.insertAdjacentElement("afterend", s);
    sel.classList.add("knob-src");
    show();
    return s;
  }


  // ------------------------------------------------------------------ a radio group of buttons as a rotary selector (Thinking)
  function segSelector(seg, name) {
    const btns = [...seg.querySelectorAll('[role="radio"]')], n = btns.length;
    if (n < 2) return;
    const span = 150, angles = btns.map((_, i) => -span / 2 + (span * i) / (n - 1));
    const s = document.createElement("div");
    s.className = "sel sel--wide";
    s.tabIndex = 0;
    s.setAttribute("role", "slider");
    s.setAttribute("aria-label", name);
    s.setAttribute("aria-valuemin", "0");
    s.setAttribute("aria-valuemax", String(n - 1));
    s.innerHTML = btns.map((b, i) => {
      const a = (angles[i] * Math.PI) / 180;
      return `<span class="sel__pos" style="left:calc(50% + ${(58 * Math.sin(a)).toFixed(1)}px);top:calc(62% - ${(46 * Math.cos(a)).toFixed(1)}px)">${b.textContent}</span>`;
    }).join("") + '<div class="sel__cap"><i class="sel__mark"></i></div>';
    const cur = () => Math.max(0, btns.findIndex((b) => b.getAttribute("aria-checked") === "true"));
    function show() {
      const i = cur();
      s.querySelector(".sel__cap").style.transform = `rotate(${angles[i]}deg)`;
      s.querySelectorAll(".sel__pos").forEach((p, j) => { p.classList.toggle("on", j === i); p.textContent = btns[j].textContent; });
      s.setAttribute("aria-valuenow", String(i));
      s.setAttribute("aria-valuetext", btns[i].textContent);
    }
    const to = (i) => { i = Math.max(0, Math.min(n - 1, i)); btns[i].click(); setTimeout(show, 0); };
    s.addEventListener("click", (e) => {
      const p = e.target.closest(".sel__pos");
      to(p ? [...s.querySelectorAll(".sel__pos")].indexOf(p) : (cur() + 1) % n);
    });
    s.addEventListener("keydown", (e) => {
      const m = {ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1}[e.key];
      if (m) { to(cur() + m); e.preventDefault(); }
    });
    new MutationObserver(show).observe(seg, {attributes: true, subtree: true, childList: true, characterData: true});
    seg.insertAdjacentElement("afterend", s);
    seg.classList.add("knob-src");
    show();
  }
  if ($("s-thinking")) segSelector($("s-thinking"), "Thinking");

  // ------------------------------------------------------------------ the chat drawer's sliders
  for (const id of ["s-temp", "s-topp", "s-topk"]) {
    const r = $(id);
    if (!r) continue;
    const lab = r.closest(".st-field") && r.closest(".st-field").querySelector(".st-label");
    knob(r, {min: Number(r.min), max: Number(r.max), step: Number(r.step), name: lab ? lab.firstChild.textContent.trim() : id});
  }

  // ------------------------------------------------------------------ the model defaults (About): built by app.js on each load
  // The bounded sampling defaults get knobs (their ranges are the sampler's: temperature 0-2, top_p and min_p 0-1, top_k 1-64 as
  // the help text says); bool and enum selects get selector switches; other numbers stay typed, in a counter window.
  const BOUNDS = {"sampling.temperature": [0, 2, 0.05], "sampling.top_p": [0, 1, 0.05], "sampling.top_k": [1, 64, 1], "sampling.min_p": [0, 1, 0.01]};
  function dressConfig() {
    const form = $("cfg-form");
    if (!form || !Array.isArray(window.cfgKeys || (typeof cfgKeys !== "undefined" ? cfgKeys : null))) return;
    const keys = typeof cfgKeys !== "undefined" ? cfgKeys : [];
    keys.forEach((k, i) => {
      const el = $(`cfg-${i}`);
      if (!el || el.classList.contains("knob-src")) return;
      if (el.tagName === "SELECT") selector(el, k.key);
      else if (BOUNDS[k.key]) { const [a, b, st] = BOUNDS[k.key]; knob(el, {min: a, max: b, step: st, def: true, name: k.key}); }
      else if (k.kind === "number") el.classList.add("counter");
    });
  }
  const form = $("cfg-form");
  if (form) new MutationObserver(dressConfig).observe(form, {childList: true});
  dressConfig();

  // the same two controls for the About page's engine switches (app.js renders them; they drive a hidden select / input)
  window.StrataControls = {knob, selector};
})();
