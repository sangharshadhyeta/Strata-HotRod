/* The Monitor's recorder: one dial with two needles - decode on the outer scale, prefill on the inner one - and, beside it, a strip of
   chart paper that the needles' own readings are written on, like a seismograph: two pens at the paper's right edge, the paper moving
   left, the last minute behind them.  The needles paint arcs as they swing; the paper is shaded by what the engine was doing
   (reading the prompt, generating), worked out from the histories themselves.
   Everything drawn is a measurement from the poll (strata:metrics, fired by app.js): the 60-second histories, the live state, and the
   numbers and captions the metric cards already show.  The vital-sign cards below get a pen dot on the end of their own traces. */
(function () {
  "use strict";
  const root = document.getElementById("recorder");
  if (!root) return;
  const NS = "http://www.w3.org/2000/svg";
  const START = -135, SWEEP = 270, WINDOW_S = 60;
  const NICE = [10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 400, 500, 800, 1000, 2000, 5000];
  const nice = (v) => NICE.find((m) => m >= v) || NICE[NICE.length - 1];
  const $ = (id) => document.getElementById(id);
  const el = (tag, attrs, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs || {}) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  };
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ------------------------------------------------------------------ markup
  root.innerHTML = `
    <div class="rec__head">
      <span class="card-title">Throughput</span>
      <span class="rec__key"><i class="rec__sw rec__sw--read"></i>reading the prompt<i class="rec__sw rec__sw--gen"></i>generating</span>
    </div>
    <div class="rec__body">
      <div class="rec__dial">
        <svg viewBox="0 0 320 320" class="rec__svg" role="img" aria-label="Decode and prefill speed, tokens per second"></svg>
        <div class="rec__reads">
          <div class="rec__read rec__read--fire"><b id="rec-decode">–</b><small>tok/s</small><span>Decode</span><em id="rec-decode-cap"></em></div>
          <div class="rec__read rec__read--ice"><b id="rec-prefill">–</b><small>tok/s</small><span>Prefill</span><em id="rec-prefill-cap"></em></div>
        </div>
      </div>
      <div class="rec__paper"><canvas class="rec__canvas" aria-hidden="true"></canvas></div>
    </div>`;
  const svg = root.querySelector(".rec__svg");
  const canvas = root.querySelector(".rec__canvas");
  const ctx = canvas.getContext("2d");

  svg.innerHTML = `<defs>
    <linearGradient id="rec-bezel" x1="0" y1="0" x2="1" y2="1"><stop offset="0" style="stop-color:var(--fire)"/><stop offset=".5" style="stop-color:var(--rec-bezel-mid)"/><stop offset="1" style="stop-color:var(--ice)"/></linearGradient>
    <radialGradient id="rec-face" cx=".5" cy=".4" r=".75"><stop offset="0" style="stop-color:var(--rec-face-hi)"/><stop offset="1" style="stop-color:var(--rec-face)"/></radialGradient>
    <linearGradient id="rec-arc-fire" x1="0" y1="1" x2="1" y2="0"><stop offset="0" style="stop-color:var(--fire)"/><stop offset="1" style="stop-color:var(--fire-hi)"/></linearGradient>
    <linearGradient id="rec-arc-ice" x1="0" y1="1" x2="1" y2="0"><stop offset="0" style="stop-color:var(--ice)"/><stop offset="1" style="stop-color:var(--ice-hi)"/></linearGradient>
  </defs>`;
  const C0 = 160;
  const pol = (a, r) => [C0 + r * Math.sin((a * Math.PI) / 180), C0 - r * Math.cos((a * Math.PI) / 180)];
  const arcD = (a0, a1, r) => {
    const [x0, y0] = pol(a0, r), [x1, y1] = pol(a1, r);
    return `M${x0.toFixed(2)} ${y0.toFixed(2)}A${r} ${r} 0 ${a1 - a0 > 180 ? 1 : 0} 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`;
  };
  el("circle", {cx: C0, cy: C0, r: 153, class: "rec__bezel"}, svg);
  el("circle", {cx: C0, cy: C0, r: 149, class: "rec__face"}, svg);

  // two scales: decode outside (fire), prefill inside (ice); each has a track, a painted value arc, ticks and numerals
  const scales = {
    decode: {track: 138, tick: 128, long: 11, short: 5, num: 104, cls: "fire", max: 20, len: 130},
    prefill: {track: 84, tick: 74, long: 9, short: 4, num: 56, cls: "ice", max: 200, len: 80},
  };
  const parts = {};
  for (const key of ["decode", "prefill"]) {
    const s = scales[key];
    const g = el("g", {class: `rec__scale rec__scale--${s.cls}`}, svg);
    el("path", {d: arcD(START, START + SWEEP, s.track), class: "rec__track"}, g);
    parts[key] = {g, arc: el("path", {class: "rec__arc", stroke: `url(#rec-arc-${s.cls})`}, g), marks: el("g", {}, g)};
  }
  function drawScale(key, max) {
    const s = scales[key], m = parts[key].marks;
    s.max = max;
    m.textContent = "";
    for (let i = 0; i <= 25; i++) {
      const major = i % 5 === 0, a = START + (SWEEP * i) / 25;
      const [x0, y0] = pol(a, s.tick), [x1, y1] = pol(a, s.tick - (major ? s.long : s.short));
      el("line", {x1: x0, y1: y0, x2: x1, y2: y1, class: major ? "rec__tick rec__tick--major" : "rec__tick"}, m);
    }
    for (let i = 0; i <= 5; i++) {
      const [x, y] = pol(START + (SWEEP * i) / 5, s.num);
      el("text", {x, y: y + 4, "text-anchor": "middle", class: "rec__num"}, m).textContent = String((max * i) / 5);
    }
  }
  const needles = {};
  for (const key of ["prefill", "decode"]) {   // the short ice needle first, so the long fire one crosses over it
    const s = scales[key];
    const g = el("g", {class: `rec__needle rec__needle--${s.cls}`}, svg);
    el("line", {x1: C0, y1: C0 + 14, x2: C0, y2: C0 - s.len, class: "rec__blade"}, g);
    el("circle", {cx: C0, cy: C0 - s.len, r: 3.4, class: "rec__tip"}, g);
    needles[key] = {g, a: START, v: 0, target: START, vel: 0};
  }
  el("circle", {cx: C0, cy: C0, r: 8.5, class: "rec__hub"}, svg);
  el("circle", {cx: C0, cy: C0, r: 2.8, class: "rec__hubdot"}, svg);
  drawScale("decode", 20);
  drawScale("prefill", 200);

  // ------------------------------------------------------------------ the data: the poll's histories
  const S = {decode: [], prefill: [], pollT: performance.now(), dMax: 20, pMax: 200, pen: {decode: 0, prefill: 0}};
  const peak = (a) => a.reduce((m, x) => (x > m ? x : m), 0);
  const num = (a) => (a || []).map((x) => (x == null || !isFinite(x) ? 0 : x));
  const lead = (id) => { const e = $(id); return e && e.firstChild && e.firstChild.nodeValue ? e.firstChild.nodeValue : "–"; };
  const cap = (id) => ($(id) ? $(id).textContent : "");

  function onMetrics(e) {
    const {live, h} = e.detail;
    S.decode = num(h && h.tok_s);
    S.prefill = num(h && h.prefill_tok_s_mean);
    S.pollT = performance.now();
    const dMax = nice(Math.max(10, peak(S.decode) * 1.15)), pMax = nice(Math.max(100, peak(S.prefill) * 1.15));
    if (dMax !== S.dMax) { S.dMax = dMax; drawScale("decode", dMax); }
    if (pMax !== S.pMax) { S.pMax = pMax; drawScale("prefill", pMax); }
    needles.decode.v = S.decode.length ? S.decode[S.decode.length - 1] : 0;
    needles.prefill.v = S.prefill.length ? S.prefill[S.prefill.length - 1] : 0;
    $("rec-decode").textContent = lead("mv-speed");
    $("rec-prefill").textContent = lead("mv-prefill");
    $("rec-decode-cap").textContent = cap("ms-speed");
    $("rec-prefill-cap").textContent = cap("ms-prefill");
    root.dataset.state = live.state;
    pens();
    if (still) { snap(); draw(0); } else ensureLoop();
  }
  document.addEventListener("strata:metrics", onMetrics);

  // the vital-sign cards: a pen dot on the end of each trace (the trace itself is the card's own sparkline)
  const dots = new Map();
  function pens() {
    for (const sv of document.querySelectorAll(".metrics .st-metric__spark")) {
      if (!dots.has(sv)) {
        const wrap = document.createElement("div");
        wrap.className = "vital__trace";
        sv.parentNode.insertBefore(wrap, sv);
        wrap.appendChild(sv);
        const dot = document.createElement("i");
        dot.className = "vital__pen";
        wrap.appendChild(dot);
        dots.set(sv, dot);
      }
      const line = sv.querySelector(".line"), d = line ? line.getAttribute("d") : "";
      const last = d ? d.slice(d.lastIndexOf("L") + 1).split(",") : null;
      const dot = dots.get(sv);
      if (last && last.length === 2) {
        dot.style.top = `${(parseFloat(last[1]) / 32) * 100}%`;
        dot.style.opacity = "1";
      } else {
        dot.style.opacity = "0";
      }
    }
  }

  // ------------------------------------------------------------------ the paper
  const css = (n) => getComputedStyle(root).getPropertyValue(n).trim();
  let C = null;
  const colours = () => {
    C = {fire: css("--rec-fire"), ice: css("--rec-ice"), grid: css("--rec-grid"), grid2: css("--rec-grid2"), text: css("--rec-text"),
         bandFire: css("--rec-band-fire"), bandIce: css("--rec-band-ice"), flag: css("--rec-flag")};
  };
  colours();
  new MutationObserver(colours).observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});

  const needleAngle = (k, v) => START + SWEEP * Math.max(0, Math.min(1, v / scales[k].max));
  function apply() {
    for (const k in needles) {
      const n = needles[k], a = Math.max(START, Math.min(START + SWEEP, n.a));
      n.g.setAttribute("transform", `rotate(${n.a.toFixed(2)} ${C0} ${C0})`);
      parts[k].arc.setAttribute("d", a - START < 0.6 ? "" : arcD(START, a, scales[k].track));   // the arc the needle has painted
    }
  }
  function snap() {
    for (const k in needles) { const n = needles[k]; n.a = n.target = needleAngle(k, n.v); n.vel = 0; }
    S.pen.decode = needles.decode.v; S.pen.prefill = needles.prefill.v;
    apply();
  }
  const fmt = (v, max) => (max <= 20 ? v.toFixed(1) : String(Math.round(v)));
  const MONO = "ui-monospace, 'Cascadia Code', Consolas, monospace";

  function draw(elapsed) {
    const dpr = window.devicePixelRatio || 1, W = canvas.clientWidth, H = canvas.clientHeight;
    if (!W || !H) return;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) { canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);
    const L = 46, R = W - 46, T = 26, B = H - 26, pw = R - L, ph = B - T, pps = pw / WINDOW_S;
    const now = Date.now(), n = Math.max(S.decode.length, S.prefill.length);
    const xi = (i) => R - ((n - 1 - i) + elapsed) * pps;
    ctx.save();
    ctx.beginPath(); ctx.rect(L, T, pw, ph); ctx.clip();
    // what the engine was doing, worked out from the readings: decoding if the decode pen moved, else reading if the prefill pen did
    const phase = (i) => ((S.decode[i] || 0) > 0 ? 2 : (S.prefill[i] || 0) > 0 ? 1 : 0);
    ctx.font = `600 10px ${MONO}`; ctx.textBaseline = "top"; ctx.textAlign = "left";
    for (let i = 0; i < n;) {
      const p = phase(i);
      let j = i;
      while (j + 1 < n && phase(j + 1) === p) j++;
      if (p) {
        const x0 = xi(i) - pps, x1 = xi(j), w = x1 - x0;
        ctx.fillStyle = p === 1 ? C.bandIce : C.bandFire;
        ctx.fillRect(x0, T, w, ph);
        if (w > 62) { ctx.fillStyle = p === 1 ? C.ice : C.fire; ctx.globalAlpha = .85; ctx.fillText(p === 1 ? "READING" : "GENERATING", x0 + 7, T + 6); ctx.globalAlpha = 1; }
      }
      i = j + 1;
    }
    // the ruling: a line every quarter of the scale, one every ten seconds of the wall clock
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) { ctx.strokeStyle = i === 0 ? C.grid : C.grid2; const y = Math.round(B - (ph * i) / 4) + .5; ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(R, y); ctx.stroke(); }
    const t10 = (now / 1000) % 10;
    for (let k = 0; k <= 6; k++) { const x = Math.round(R - (t10 + k * 10) * pps) + .5; ctx.strokeStyle = C.grid2; ctx.beginPath(); ctx.moveTo(x, T); ctx.lineTo(x, B); ctx.stroke(); }
    const yv = (v, max) => B - (Math.max(0, Math.min(max, v)) / max) * ph;
    const traces = [["prefill", C.ice, S.pMax, S.prefill], ["decode", C.fire, S.dMax, S.decode]];
    for (const [key, colour, max, arr] of traces) {
      const m = arr.length;
      if (!m) continue;
      const pts = arr.map((v, i) => [R - ((m - 1 - i) + elapsed) * pps, yv(v, max)]);
      pts.push([R, yv(arr[m - 1], max)]);                      // the pen holds the last reading until the next one lands
      const g = ctx.createLinearGradient(0, T, 0, B);
      g.addColorStop(0, colour + "50"); g.addColorStop(1, colour + "00");
      ctx.beginPath(); ctx.moveTo(pts[0][0], B);
      for (const p of pts) ctx.lineTo(p[0], p[1]);
      ctx.lineTo(R, B); ctx.closePath(); ctx.fillStyle = g; ctx.fill();
      ctx.beginPath();
      pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
      ctx.lineJoin = "round"; ctx.lineWidth = 1.9; ctx.strokeStyle = colour; ctx.shadowColor = colour; ctx.shadowBlur = 8; ctx.stroke(); ctx.shadowBlur = 0;
    }
    // the pens' levels, faint across the paper: where each pen is now against everything it wrote
    ctx.setLineDash([2, 5]); ctx.lineWidth = 1;
    for (const [key, colour, max] of [["decode", C.fire, S.dMax], ["prefill", C.ice, S.pMax]]) {
      const y = Math.round(yv(S.pen[key], max)) + .5;
      ctx.strokeStyle = colour + "66"; ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(R, y); ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.restore();
    // the pens and their flags (a pen's height is its needle's value, on the same scale)
    ctx.font = `700 11px ${MONO}`; ctx.textBaseline = "middle";
    const placed = [];
    for (const [key, colour, max] of [["decode", C.fire, S.dMax], ["prefill", C.ice, S.pMax]]) {
      const v = S.pen[key], y = yv(v, max);
      ctx.beginPath(); ctx.arc(R, y, 9, 0, 6.2832); ctx.fillStyle = colour + "30"; ctx.fill();
      ctx.beginPath(); ctx.arc(R, y, 4.2, 0, 6.2832); ctx.fillStyle = colour; ctx.shadowColor = colour; ctx.shadowBlur = 12; ctx.fill(); ctx.shadowBlur = 0;
      const label = fmt(v, max), tw = ctx.measureText(label).width + 14;
      let fy = y; for (const o of placed) if (Math.abs(fy - o) < 20) fy = o + (fy >= o ? 20 : -20);
      fy = Math.max(T + 10, Math.min(B - 10, fy)); placed.push(fy);
      ctx.fillStyle = C.flag; ctx.strokeStyle = colour; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.roundRect(R - 14 - tw, fy - 10, tw, 20, 5); ctx.fill(); ctx.stroke();
      ctx.fillStyle = colour; ctx.textAlign = "center"; ctx.fillText(label, R - 14 - tw / 2, fy + .5);
    }
    // the scales (decode on the left in fire, prefill on the right in ice), their units, and the wall clock under the paper
    ctx.font = `500 10.5px ${MONO}`; ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i += 2) {
      const y = B - (ph * i) / 4;
      ctx.fillStyle = C.fire; ctx.textAlign = "right"; ctx.fillText(String(+(S.dMax * i / 4).toFixed(1)), L - 8, y);
      ctx.fillStyle = C.ice; ctx.textAlign = "left"; ctx.fillText(String(+(S.pMax * i / 4).toFixed(1)), R + 8, y);
    }
    ctx.font = `700 10px ${MONO}`; ctx.textBaseline = "alphabetic";
    ctx.fillStyle = C.fire; ctx.textAlign = "left"; ctx.fillText("DECODE tok/s", 8, 14);
    ctx.fillStyle = C.ice; ctx.textAlign = "right"; ctx.fillText("PREFILL tok/s", W - 8, 14);
    ctx.font = `500 10px ${MONO}`; ctx.fillStyle = C.text; ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
    for (let k = 0; k <= 5; k++) {
      const t = Math.floor(now / 10000) * 10000 - k * 20000, x = R - ((now - t) / 1000) * pps;
      if (x < L + 24 || x > R - 24) continue;
      ctx.fillText(new Date(t).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false}), x, B + 16);
    }
  }

  // ------------------------------------------------------------------ the loop: the paper glides, the pens and needles settle
  let raf = 0, last = 0;
  const visible = () => !document.hidden && root.offsetParent !== null && root.getBoundingClientRect().width > 0;
  function frame(ts) {
    raf = 0;
    if (!visible()) return;
    raf = requestAnimationFrame(frame);
    if (ts - last < 28) return;
    const dt = Math.min(0.05, (ts - (last || ts - 28)) / 1000);
    last = ts;
    for (const k in needles) {                                  // a lightly damped spring: the needles overshoot a little and settle
      const n = needles[k];
      n.target = needleAngle(k, n.v);
      n.vel += (90 * (n.target - n.a) - 13 * n.vel) * dt;
      n.a += n.vel * dt;
    }
    const f = 1 - Math.exp(-dt / 0.14);
    S.pen.decode += (needles.decode.v - S.pen.decode) * f;
    S.pen.prefill += (needles.prefill.v - S.pen.prefill) * f;
    apply();
    draw(Math.min(1.2, (performance.now() - S.pollT) / 1000));
  }
  function ensureLoop() { if (!raf && visible()) raf = requestAnimationFrame(frame); }
  document.addEventListener("visibilitychange", ensureLoop);
  window.addEventListener("resize", () => { if (still) draw(0); });
  new MutationObserver(ensureLoop).observe($("view-monitor") || document.body, {attributes: true, attributeFilter: ["hidden"]});
  apply();
})();
