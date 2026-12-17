/* The Monitor's dials: GPU load, VRAM, GPU temperature, power and CPU as round gauges in the recorder's housing - a chrome bezel round a brushed
   metal face, ink ticks and numerals, a red zone where the reading gets dangerous, one needle on a screw-slot hub, and a small amber tell-tale at the
   highest reading of the last minute (the history a dial would otherwise lose).  PCIe and disk read stay graphs: they are bursty rates, and the shape over
   time is the reading.  Drawn from the same poll as the cards (strata:metrics); the cards keep the exact number under the dial. */
(() => {
  "use strict";
  const INK = "#1b1712", RED = "#a8121a", AMBER = "#b4690e";
  const DISPLAY = "'Bebas Neue', 'Arial Narrow', Impact, sans-serif";
  const GIB = 1073741824;
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const SWEEP0 = (150 * Math.PI) / 180, SWEEP = (240 * Math.PI) / 180;   // from the lower left, over the top, to the lower right

  // what each dial shows: its reading, its range, where the red zone starts, its words, and the last minute of readings
  const SPEC = {
    gpu: (d) => ({v: d.hw.gpu_util, min: 0, max: 100, step: 20, red: 90, unit: "%", label: tr("ui.gpu_load", "GPU load"), hist: d.h.gpu_util}),
    cpu: (d) => ({v: d.hw.cpu, min: 0, max: 100, step: 20, red: 90, unit: "%", label: "CPU", hist: d.h.cpu}),
    temp: (d) => ({v: d.hw.gpu_temp, min: 30, max: 110, step: 20, red: 85, unit: "°C", label: tr("ui.gpu_temp", "GPU temp"), hist: d.h.gpu_temp}),
    vram: (d) => {
      const total = (d.hw.gpu_mem_total || 0) / GIB, used = (d.hw.gpu_mem_used || 0) / GIB;
      const top = total ? Math.ceil(total) : Math.max(8, Math.ceil(used));
      const step = top <= 12 ? 2 : top <= 24 ? 4 : 8;
      return {v: d.hw.gpu_mem_used == null ? null : used, min: 0, max: Math.ceil(top / step) * step, step, red: total ? 0.92 * total : null,
              unit: "GB", label: "VRAM", hist: (d.h.gpu_mem_used || []).map((x) => x / GIB)};
    },
    power: (d) => {
      const lim = d.hw.gpu_power_limit || 0, peak = Math.max(0, ...(d.h.gpu_power || []), d.hw.gpu_power || 0);
      const top = lim || Math.max(100, peak * 1.1), step = top > 150 ? 50 : 25;
      return {v: d.hw.gpu_power, min: 0, max: Math.ceil(top / step) * step, step, red: lim ? 0.9 * lim : null, unit: "W", label: tr("ui.power", "Power"), hist: d.h.gpu_power};
    },
  };

  // the reading as the card prints it (the same rounding), and the unit that goes with it
  const fnum = (v, d) => (v == null || !isFinite(v) ? null : Number(v).toFixed(d));
  const READOUT = {
    gpu: (d) => ({text: fnum(d.hw.gpu_util, 0), unit: "%"}),
    cpu: (d) => ({text: fnum(d.hw.cpu, 0), unit: "%"}),
    temp: (d) => ({text: fnum(d.hw.gpu_temp, 0), unit: "°C"}),
    power: (d) => ({text: fnum(d.hw.gpu_power, 0), unit: "W"}),
    vram: (d) => ({text: d.hw.gpu_mem_used == null ? null : fnum(d.hw.gpu_mem_used / GIB, 1), unit: "GB"}),
    pcie: (d) => ({text: d.hw.gpu_pcie_rx_mb == null ? null : fnum(d.hw.gpu_pcie_rx_mb, d.hw.gpu_pcie_rx_mb < 10 ? 1 : 0), unit: "MB/s"}),
    disk: (d) => {
      const mb = d.hw.disk_read_mb;
      if (mb == null) return {text: null, unit: "MB/s"};
      return mb >= 1000 ? {text: fnum(mb / 1024, 2), unit: "GB/s"} : {text: fnum(mb, mb < 10 ? 1 : 0), unit: "MB/s"};
    },
  };
  // the caption under the reading, shortened for the face (vendor words, a trailing "cached", ...)
  function shortCaption(t) {
    t = (t || "").trim();
    for (const p of ["NVIDIA GeForce ", "NVIDIA ", "AMD Radeon ", "AMD ", "Intel(R) "]) if (t.startsWith(p)) { t = t.slice(p.length); break; }
    return t.split(" Graphics").join("").split(" experts cached").join(" experts");
  }

  // the two rates have no limit of their own: the scale follows the highest reading of the last minute (1, 2 or 5 times a power of ten)
  function autoRange(hist, cur, floor) {
    const top = Math.max(floor, (cur || 0) * 1.15, ...(hist || []).filter((x) => x != null && isFinite(x)).map((x) => x * 1.15));
    const e = Math.pow(10, Math.floor(Math.log10(top))), m = top / e, n = m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10, max = n * e;
    return {max, step: n === 2 ? max / 4 : max / 5};
  }
  SPEC.pcie = (d) => ({v: d.hw.gpu_pcie_rx_mb, min: 0, ...autoRange(d.h.gpu_pcie_rx_mb, d.hw.gpu_pcie_rx_mb, 100), red: null, unit: "MB/s", label: "PCIe RX", hist: d.h.gpu_pcie_rx_mb});
  SPEC.disk = (d) => ({v: d.hw.disk_read_mb, min: 0, ...autoRange(d.h.disk_read_mb, d.hw.disk_read_mb, 500), red: null, unit: "MB/s", label: tr("ui.disk_read", "Disk read"), hist: d.h.disk_read_mb});

  const dials = new Map();                                              // canvas -> {key, spec, cur, S, dpr, layer, sig}
  let ro = null, raf = 0, last = 0;

  // a card alone in its row takes the whole row.  Measured after the layout is done: the flex wrap is decided by the cards' basis, so growing the lone
  // card never moves another one
  function markSolo() {
    const cards = [...document.querySelectorAll("#metrics .metric-card.is-dial, #metrics .metric-card.is-graph")];
    for (const c of cards) c.classList.remove("is-solo");
    const rows = new Map();
    for (const c of cards) {
      if (!c.offsetParent) continue;
      const y = Math.round(c.getBoundingClientRect().top / 6);
      if (!rows.has(y)) rows.set(y, []);
      rows.get(y).push(c);
    }
    for (const r of rows.values()) if (r.length === 1) r[0].classList.add("is-solo");
  }
  let soloTimer = 0;
  const soloLater = () => { clearTimeout(soloTimer); soloTimer = setTimeout(markSolo, 60); };
  window.addEventListener("resize", soloLater);
  if (typeof ResizeObserver === "function") { const m = document.getElementById("metrics"); if (m) new ResizeObserver(soloLater).observe(m); }

  function init() {
    markSolo();
    for (const el of document.querySelectorAll("canvas.gauge")) {
      if (dials.has(el)) continue;
      dials.set(el, {el, key: el.dataset.g, spec: null, cur: null, S: 0, dpr: 1, layer: null, sig: ""});
      if (ro) ro.observe(el);
    }
  }
  if (typeof ResizeObserver === "function") {
    ro = new ResizeObserver((entries) => {
      for (const e of entries) { const g = dials.get(e.target); if (g) { g.sig = ""; size(g); draw(g); } }
    });
  }
  function size(g) {
    const S = Math.max(40, Math.round(g.el.clientWidth || 160)), dpr = Math.min(3, window.devicePixelRatio || 1);
    if (S === g.S && dpr === g.dpr) return;
    g.S = S; g.dpr = dpr;
    g.el.width = Math.round(S * dpr); g.el.height = Math.round(S * dpr);
    g.layer = null; g.face = null;
  }

  const ang = (s, v) => SWEEP0 + SWEEP * Math.max(0, Math.min(1, (v - s.min) / (s.max - s.min)));
  const pt = (cx, cy, r, a) => [cx + r * Math.cos(a), cy + r * Math.sin(a)];
  const numFmt = (v) => (Math.abs(v - Math.round(v)) < 1e-6 ? String(Math.round(v)) : v.toFixed(1));

  // the parts that never move: bezel, face, scale, words (painted once into a layer, and again when the range, the size or the pixel ratio changes)
  function paintLayer(g) {
    const s = g.spec, S = g.S, cx = S / 2, cy = S / 2, R0 = S / 2 - 1, R1 = R0 * 0.865, Rf = R1 - 1.2;
    const lay = document.createElement("canvas");
    lay.width = Math.round(S * g.dpr); lay.height = Math.round(S * g.dpr);
    const c = lay.getContext("2d");
    c.scale(g.dpr, g.dpr);
    // the chrome bezel
    let ring = null;
    try { ring = c.createConicGradient(-0.6, cx, cy); } catch (e) { ring = null; }
    const stops = [[0, "#f6f8fa"], [.12, "#8c929a"], [.22, "#fbfcfd"], [.36, "#5d626a"], [.5, "#dde1e5"], [.62, "#9aa0a7"], [.78, "#f1f3f5"], [.9, "#6a7078"], [1, "#f6f8fa"]];
    if (!ring) ring = c.createLinearGradient(cx - R0, cy - R0, cx + R0, cy + R0);
    stops.forEach(([o, col]) => ring.addColorStop(o, col));
    c.beginPath(); c.arc(cx, cy, R0, 0, 6.2832); c.fillStyle = ring; c.fill();
    c.lineWidth = 1; c.strokeStyle = "rgba(20,16,12,.6)"; c.beginPath(); c.arc(cx, cy, R0 - 0.5, 0, 6.2832); c.stroke();
    c.strokeStyle = "rgba(255,255,255,.55)"; c.beginPath(); c.arc(cx, cy, R1 + 1.6, 0, 6.2832); c.stroke();
    c.fillStyle = "#17130f"; c.beginPath(); c.arc(cx, cy, R1 + 0.6, 0, 6.2832); c.fill();
    // the brushed metal face (the throughput dial's plate)
    c.save();
    c.beginPath(); c.arc(cx, cy, Rf, 0, 6.2832); c.clip();
    const mg = c.createLinearGradient(0, cy - Rf, 0, cy + Rf);
    mg.addColorStop(0, "#8d939a"); mg.addColorStop(.35, "#b3b8bd"); mg.addColorStop(.55, "#a8adb2"); mg.addColorStop(1, "#767c83");
    c.fillStyle = mg; c.fillRect(cx - Rf, cy - Rf, 2 * Rf, 2 * Rf);
    try {
      const cg = c.createConicGradient(0.45, cx, cy);
      [[0, "rgba(255,255,255,0)"], [.10, "rgba(255,255,255,.55)"], [.22, "rgba(255,255,255,0)"], [.46, "rgba(0,0,0,.16)"],
       [.60, "rgba(255,255,255,.5)"], [.74, "rgba(255,255,255,0)"], [1, "rgba(255,255,255,0)"]].forEach(([o, col]) => cg.addColorStop(o, col));
      c.fillStyle = cg; c.fillRect(cx - Rf, cy - Rf, 2 * Rf, 2 * Rf);
    } catch (e) { /* no conic gradients here: the plain plate */ }
    let seed = 11;
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    for (let y = cy - Rf; y < cy + Rf; y += 0.8) {                      // the brushing: fine hairlines, light and dark
      const a = rnd(), x0 = cx - Rf + rnd() * Rf * 0.7, len = Rf * (0.9 + rnd() * 1.1);
      c.fillStyle = a > 0.5 ? `rgba(255,255,255,${(0.06 + a * 0.16).toFixed(3)})` : `rgba(20,24,30,${(0.04 + a * 0.12).toFixed(3)})`;
      c.fillRect(x0, y, Math.min(len, cx + Rf - x0), 0.7);
    }
    for (const [w, a] of [[Rf * 0.16, .10], [Rf * 0.10, .12], [Rf * 0.05, .16]]) {   // the recess: the face sits down inside the bezel
      c.lineWidth = w; c.strokeStyle = `rgba(0,0,0,${a})`; c.beginPath(); c.arc(cx, cy, Rf, 0, 6.2832); c.stroke();
    }
    // the red zone, inside the ticks
    if (s.red != null && s.red < s.max) {
      c.lineWidth = Rf * 0.07; c.strokeStyle = RED; c.globalAlpha = .92;
      c.beginPath(); c.arc(cx, cy, Rf * 0.775, ang(s, s.red), ang(s, s.max)); c.stroke(); c.globalAlpha = 1;
    }
    // the ticks and the numerals
    c.strokeStyle = INK; c.fillStyle = INK; c.textAlign = "center"; c.textBaseline = "middle";
    const sub = s.step / 4, n = Math.round((s.max - s.min) / sub);
    for (let i = 0; i <= n; i++) {
      const v = s.min + i * sub, major = i % 4 === 0, a = ang(s, v);
      const [x0, y0] = pt(cx, cy, Rf * 0.90, a), [x1, y1] = pt(cx, cy, Rf * (major ? 0.78 : 0.84), a);
      c.lineWidth = major ? Math.max(1.6, Rf * 0.022) : 1;
      c.beginPath(); c.moveTo(x0, y0); c.lineTo(x1, y1); c.stroke();
    }
    c.font = `400 ${(Rf * 0.17).toFixed(1)}px ${DISPLAY}`;
    for (let v = s.min; v <= s.max + 1e-6; v += s.step) { const [x, y] = pt(cx, cy, Rf * 0.60, ang(s, v)); c.fillText(numFmt(v), x, y + 1); }
    c.globalAlpha = .72; c.font = `400 ${(Rf * 0.15).toFixed(1)}px ${DISPLAY}`; c.fillText(s.unit, cx, cy - Rf * 0.30);
    c.globalAlpha = .9; c.font = `400 ${(Rf * 0.14).toFixed(1)}px ${DISPLAY}`;
    if (document.documentElement.lang === "fa") c.font = `400 ${(Rf * 0.14).toFixed(1)}px Vazirmatn, Tahoma, sans-serif`;
    c.fillText(document.documentElement.lang === "en" ? s.label.toUpperCase().split("").join(" ") : s.label, cx, cy + Rf * 0.70, Rf * 1.6); c.globalAlpha = 1;
    c.restore();
    g.layer = lay;
  }

  // a rounded rectangle without ctx.roundRect (not in every browser)
  function rr(c, x, y, w, h, r) {
    c.beginPath(); c.moveTo(x + r, y); c.arcTo(x + w, y, x + w, y + h, r); c.arcTo(x + w, y + h, x, y + h, r); c.arcTo(x, y + h, x, y, r); c.arcTo(x, y, x + w, y, r); c.closePath();
  }
  // the reading as small flip-style cards in the lower third of the face, and the caption at its foot
  function drawReadout(c, cx, cy, Rf, text, caption) {
    const chH = Rf * 0.25, cw = Rf * 0.16, dw = Rf * 0.07, gap = Rf * 0.018, y0 = cy + Rf * 0.30;
    const chars = (text == null ? "–" : String(text)).split("");
    const widths = chars.map((ch) => (ch === "." ? dw : cw));
    const total = widths.reduce((a, b) => a + b, 0) + gap * (chars.length - 1);
    let x = cx - total / 2;
    c.textAlign = "center"; c.textBaseline = "middle"; c.font = `400 ${(chH * 0.98).toFixed(1)}px ${DISPLAY}`;
    chars.forEach((ch, i) => {
      const w = widths[i];
      if (ch === ".") { c.fillStyle = INK; c.beginPath(); c.arc(x + w / 2, y0 + chH * 0.88, Math.max(1.2, Rf * 0.02), 0, 6.2832); c.fill(); }
      else {
        const gr = c.createLinearGradient(0, y0, 0, y0 + chH);
        gr.addColorStop(0, "#fbf7ea"); gr.addColorStop(.5, "#efe8d2"); gr.addColorStop(.5, "#e3dbc1"); gr.addColorStop(1, "#d4cbae");
        rr(c, x, y0, w, chH, Math.max(1.5, Rf * 0.025)); c.fillStyle = gr; c.fill();
        c.lineWidth = 0.9; c.strokeStyle = "#17130f"; c.stroke();
        c.strokeStyle = "rgba(20,16,12,.5)"; c.lineWidth = 0.8; c.beginPath(); c.moveTo(x + 0.5, y0 + chH / 2); c.lineTo(x + w - 0.5, y0 + chH / 2); c.stroke();
        c.fillStyle = INK; c.fillText(ch, x + w / 2, y0 + chH / 2 + 1);
      }
      x += w + gap;
    });
    let t = shortCaption(caption);
    if (t) {
      const maxW = Rf * 0.94;
      let fs = Rf * 0.105;
      c.font = `400 ${fs.toFixed(1)}px ${DISPLAY}`;
      while (c.measureText(t).width > maxW && fs > Rf * 0.078) { fs -= 0.5; c.font = `400 ${fs.toFixed(1)}px ${DISPLAY}`; }
      while (t.length > 3 && c.measureText(t).width > maxW) t = t.slice(0, -2).trimEnd() + "…";
      c.globalAlpha = .8; c.fillStyle = INK; c.fillText(t, cx, cy + Rf * 0.865); c.globalAlpha = 1;
    }
  }

  function draw(g) {
    const s = g.spec;
    if (!s || !g.S) return;
    const sig = [s.min, s.max, s.step, s.red, s.unit, s.label, g.S, g.dpr].join("|");
    if (!g.layer || sig !== g.sig) { try { paintLayer(g); } catch (e) { g.layer = null; } g.sig = sig; }
    const ctx = g.el.getContext("2d"), S = g.S, cx = S / 2, cy = S / 2, Rf = (S / 2 - 1) * 0.865 - 1.2;
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, g.el.width, g.el.height);
    if (g.layer) ctx.drawImage(g.layer, 0, 0);
    ctx.setTransform(g.dpr, 0, 0, g.dpr, 0, 0);
    ctx.save();
    ctx.beginPath(); ctx.arc(cx, cy, Rf, 0, 6.2832); ctx.clip();
    if (s.hold != null && s.hold > s.min) {                              // the amber tell-tale: the highest reading of the last minute
      const a = ang(s, s.hold), [tx, ty] = pt(cx, cy, Rf * 0.915, a), [bx, by] = pt(cx, cy, Rf * 0.985, a), nx = -Math.sin(a), ny = Math.cos(a), w = Rf * 0.035;
      ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(bx + nx * w, by + ny * w); ctx.lineTo(bx - nx * w, by - ny * w); ctx.closePath();
      ctx.fillStyle = AMBER; ctx.fill(); ctx.strokeStyle = "rgba(20,16,12,.7)"; ctx.lineWidth = 0.8; ctx.stroke();
    }
    drawReadout(ctx, cx, cy, Rf, g.text, g.caption);
    // the needle, with its shadow
    const a = ang(s, g.cur == null ? s.min : g.cur), L = Rf * 0.80, tail = Rf * 0.17, hw = Rf * 0.034;
    const nx = -Math.sin(a), ny = Math.cos(a), [tx, ty] = pt(cx, cy, L, a), [qx, qy] = pt(cx, cy, -tail, a);
    ctx.shadowColor = "rgba(0,0,0,.38)"; ctx.shadowBlur = 3; ctx.shadowOffsetX = 1.5; ctx.shadowOffsetY = 2;
    ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(cx + nx * hw, cy + ny * hw); ctx.lineTo(qx + nx * hw * 0.8, qy + ny * hw * 0.8);
    ctx.lineTo(qx - nx * hw * 0.8, qy - ny * hw * 0.8); ctx.lineTo(cx - nx * hw, cy - ny * hw); ctx.closePath();
    ctx.fillStyle = RED; ctx.fill();
    ctx.shadowColor = "transparent"; ctx.strokeStyle = "rgba(20,10,8,.55)"; ctx.lineWidth = 0.8; ctx.stroke();
    // the hub, with its screw slot
    const hr = Rf * 0.085, hg = ctx.createRadialGradient(cx - hr * 0.3, cy - hr * 0.3, 1, cx, cy, hr * 1.1);
    hg.addColorStop(0, "#ffffff"); hg.addColorStop(.5, "#a7adb4"); hg.addColorStop(1, "#3e434a");
    ctx.beginPath(); ctx.arc(cx, cy, hr, 0, 6.2832); ctx.fillStyle = hg; ctx.fill(); ctx.strokeStyle = "#17130f"; ctx.lineWidth = 1; ctx.stroke();
    ctx.strokeStyle = "rgba(20,16,12,.65)"; ctx.lineWidth = Math.max(1, hr * 0.22);
    ctx.beginPath(); ctx.moveTo(cx - hr * 0.55, cy + hr * 0.25); ctx.lineTo(cx + hr * 0.55, cy - hr * 0.25); ctx.stroke();
    // the glass: a long reflection along the top
    const gl = ctx.createLinearGradient(0, cy - Rf, 0, cy - Rf * 0.25);
    gl.addColorStop(0, "rgba(255,255,255,.30)"); gl.addColorStop(1, "rgba(255,255,255,0)");
    ctx.fillStyle = gl; ctx.fillRect(cx - Rf, cy - Rf, 2 * Rf, Rf * 0.75);
    ctx.restore();
  }

  // what the face shows, to the eye: the needle's tip and the hold marker in half device pixels, and everything written on it
  function face(g) {
    const step = (v) => (v == null ? "-" : Math.round(ang(g.spec, v) * g.S * g.dpr * 0.72));
    return [g.S, g.dpr, step(g.cur), step(g.spec.hold), g.text, g.caption, g.spec.min, g.spec.max, g.spec.unit, document.documentElement.dataset.theme].join("|");
  }
  function frame(t) {
    raf = 0;
    if (t - last < 32) { raf = requestAnimationFrame(frame); return; }        // ~30 fps is enough for a needle
    const dt = Math.min(0.1, (t - last) / 1000 || 0.016);
    last = t;
    let moving = false;
    for (const g of dials.values()) {
      if (!g.spec || !g.el.offsetParent) continue;
      const tgt = g.target == null ? g.spec.min : g.target;
      if (g.cur == null || still) g.cur = tgt;
      else {
        const k = 1 - Math.exp(-dt / 0.22);
        g.cur += (tgt - g.cur) * k;
        if (Math.abs(tgt - g.cur) > (g.spec.max - g.spec.min) * 0.004) moving = true; else g.cur = tgt;
      }
      const now = face(g);
      if (now !== g.face || !g.layer) { draw(g); g.face = now; }
    }
    if (moving && !document.hidden) raf = requestAnimationFrame(frame);
  }

  document.addEventListener("strata:metrics", (e) => {
    const d = e.detail || {};
    d.hw = d.hw || {}; d.h = d.h || {};
    init();
    for (const g of dials.values()) {
      const f = SPEC[g.key];
      if (!f) continue;
      if (g.el.offsetParent) size(g);
      const s = f(d);
      const hist = (s.hist || []).filter((x) => x != null && isFinite(x));
      s.hold = hist.length ? Math.max(...hist) : null;
      g.spec = s;
      const rd = READOUT[g.key] ? READOUT[g.key](d) : {text: null, unit: s.unit};
      g.text = rd.text;
      if (rd.unit && rd.unit !== s.unit) { s.unit = rd.unit; }   // (the disk's unit follows its size: MB/s, GB/s)
      const ms = document.getElementById("ms-" + g.key);
      g.caption = ms ? ms.textContent : "";
      g.target = s.v == null || !isFinite(s.v) ? null : s.v;
      g.el.setAttribute("aria-label", g.target == null ? s.label : `${s.label} ${numFmt(Math.round(g.target * 10) / 10)} ${s.unit}`);
    }
    if (!raf) raf = requestAnimationFrame(frame);
  });
  document.addEventListener("visibilitychange", () => { if (!document.hidden && !raf) raf = requestAnimationFrame(frame); });
  // the toggle on each card: dial or graph, kept per card.  The card flips: it turns edge-on, swaps the views while it cannot be seen, and turns back
  document.addEventListener("click", (e) => {
    const b = e.target && e.target.closest ? e.target.closest(".mview") : null;
    if (!b) return;
    const card = b.closest(".metric-card");
    if (!card || card.dataset.flipping) return;
    const next = card.classList.contains("is-dial") ? "graph" : "dial";
    const apply = () => {
      card.classList.toggle("is-dial", next === "dial"); card.classList.toggle("is-graph", next === "graph");
      const words = next === "dial" ? tr("ui.show_as_a_graph", "Show as a graph") : tr("ui.show_as_a_dial", "Show as a dial");
      b.setAttribute("aria-label", words); b.title = words;
      try { const m = JSON.parse(localStorage.getItem("strata.metricView") || "{}") || {}; m[card.dataset.m] = next; localStorage.setItem("strata.metricView", JSON.stringify(m)); } catch (err) { /* no storage: the choice lasts until the page is closed */ }
      markSolo();
      if (!raf) raf = requestAnimationFrame(frame);
    };
    if (still || typeof card.animate !== "function") { apply(); return; }
    card.dataset.flipping = "1";
    const turn = (from, to, easing) => card.animate([{transform: `perspective(900px) rotateY(${from}deg)`}, {transform: `perspective(900px) rotateY(${to}deg)`}],
                                                     {duration: 170, easing, fill: "forwards"});
    const done = () => { for (const an of card.getAnimations()) an.cancel(); delete card.dataset.flipping; };
    turn(0, 90, "ease-in").finished
      .then(() => { apply(); return turn(-90, 0, "ease-out").finished; })
      .then(done)
      .catch(() => { apply(); done(); });
  });
})();
