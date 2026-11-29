/* The Monitor's recorder: a strip-chart recorder.  Chart paper runs the width of the instrument and rolls off to a take-up reel on the
   left; the dial is the paper's right end - a chrome-bezelled round window the paper passes through.  Two pen arms (decode in red,
   prefill in teal) pivot at the dial's hub and reach the ruler at the window's contact line; the ink they lay down there is the trace
   that rolls away to the left, so the pins make the timeline.  The ruler carries both scales (decode on its left, prefill on its right).
   The paper is shaded by what the engine was doing (reading the prompt, generating), worked out from the histories themselves, and its
   sprocket holes move at the paper's speed.  The whole instrument scales with its height.
   The model's name is on a licence plate in the state bar.
   Everything drawn is a measurement from the poll (strata:metrics, fired by app.js): the 60-second histories, the live state, and the
   numbers and captions the metric cards already show.  The vital-sign cards below get a pen dot on the end of their own traces. */
(function () {
  "use strict";
  const root = document.getElementById("recorder");
  if (!root) return;
  const WINDOW_S = 60;
  const NICE = [10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 400, 500, 800, 1000, 2000, 5000];
  const nice = (v) => NICE.find((m) => m >= v) || NICE[NICE.length - 1];
  const $ = (id) => document.getElementById(id);
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ------------------------------------------------------------------ markup
  root.innerHTML = `
    <div class="rec__head">
      <span class="card-title">Throughput</span>
      <span class="rec__key"><i class="rec__sw rec__sw--read"></i>reading the prompt<i class="rec__sw rec__sw--gen"></i>generating</span>
    </div>
    <div class="rec__body">
      <div class="rec__paper"><canvas class="rec__canvas" role="img" aria-label="Decode and prefill speed over the last minute"></canvas></div>
      <div class="rec__reads">
        <div class="rec__read rec__read--red"><b id="rec-decode">–</b><small>tok/s</small><span>Decode</span><em id="rec-decode-cap"></em></div>
        <div class="rec__read rec__read--teal"><b id="rec-prefill">–</b><small>tok/s</small><span>Prefill</span><em id="rec-prefill-cap"></em></div>
      </div>
    </div>
`;
  const canvas = root.querySelector(".rec__canvas");
  const ctx = canvas.getContext("2d");

  // ------------------------------------------------------------------ the data: the poll's histories
  const S = {decode: [], prefill: [], pollT: performance.now(), dMax: 20, pMax: 200, pen: {decode: 0, prefill: 0}, v: {decode: 0, prefill: 0}};
  const peak = (a) => a.reduce((m, x) => (x > m ? x : m), 0);
  const num = (a) => (a || []).map((x) => (x == null || !isFinite(x) ? 0 : x));
  const lead = (id) => { const e = $(id); return e && e.firstChild && e.firstChild.nodeValue ? e.firstChild.nodeValue : "–"; };
  const cap = (id) => ($(id) ? $(id).textContent : "");

  // the licence plate: the model, in the state bar
  const plate = document.createElement("div");
  plate.className = "plate";
  plate.innerHTML = '<span class="plate__top">Strata · Hot Rod</span><b class="plate__id">–</b><span class="plate__bot"></span>';
  const plateHost = document.querySelector(".state-card__head");
  const plateMount = document.createElement("div");                         // the plate and its switch (controls.js puts the Model switch here)
  plateMount.className = "plate-mount";
  plateMount.appendChild(plate);
  if (plateHost) plateHost.appendChild(plateMount); else plateMount.hidden = true;

  function onMetrics(e) {
    const {live, h, eng} = e.detail;
    S.decode = num(h && h.tok_s);
    S.prefill = num(h && h.prefill_tok_s_mean);
    S.pollT = performance.now();
    S.dMax = nice(Math.max(10, peak(S.decode) * 1.15));
    S.pMax = nice(Math.max(100, peak(S.prefill) * 1.15));
    S.v.decode = S.decode.length ? S.decode[S.decode.length - 1] : 0;
    S.v.prefill = S.prefill.length ? S.prefill[S.prefill.length - 1] : 0;
    $("rec-decode").textContent = lead("mv-speed");
    $("rec-prefill").textContent = lead("mv-prefill");
    $("rec-decode-cap").textContent = cap("ms-speed");
    $("rec-prefill-cap").textContent = cap("ms-prefill");
    canvas.setAttribute("aria-label", `Decode ${lead("mv-speed")} and prefill ${lead("mv-prefill")} tokens per second, over the last minute`);
    root.dataset.state = live.state;
    if (eng) {
      plate.querySelector(".plate__id").textContent = String(eng.model || "–");
      plate.querySelector(".plate__bot").textContent = eng.max_context ? `${Math.round(eng.max_context / 1024)}K context` : "";
    }
    pens();
    if (still) { S.pen.decode = S.v.decode; S.pen.prefill = S.v.prefill; draw(0); } else ensureLoop();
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

  // ------------------------------------------------------------------ the instrument
  const css = (n) => getComputedStyle(root).getPropertyValue(n).trim();
  let C = null;
  const colours = () => {
    C = {red: css("--rec-red"), teal: css("--rec-teal"), grid: css("--rec-grid"), grid2: css("--rec-grid2"), text: css("--rec-text"), paper: css("--rec-paper"),
         bandRed: css("--rec-band-red"), bandTeal: css("--rec-band-teal"), ink: css("--rec-ink")};
  };
  colours();
  new MutationObserver(colours).observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});

  const MONO = "ui-monospace, 'Cascadia Code', Consolas, monospace";
  const DISPLAY = "'Bebas Neue', 'Arial Narrow', Impact, sans-serif";
  const fmt = (v, max) => (max <= 20 ? v.toFixed(1) : String(Math.round(v)));
  const rrect = (x, y, w, h, r) => { ctx.beginPath(); ctx.roundRect(x, y, w, h, r); };

  function draw(elapsed) {
    const dpr = window.devicePixelRatio || 1, W = canvas.clientWidth, H = canvas.clientHeight;
    if (!W || !H) return;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) { canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    // the geometry scales with the height: the dial's radius, the paper, the roll, the pens' contact line
    const pad = 6, R = Math.round(Math.min(H / 2 - pad, W * 0.2)), sc = Math.max(0.62, R / 100);   // the dial scales with the instrument: its height, and on a narrow one its width
    const hx = W - R - pad, hy = H / 2, xc = hx - Math.round(R * 0.5);          // the hub, and the contact line the pens write on
    const roll = Math.round(26 * sc), plotL = pad + roll + Math.round(34 * sc);
    const yTop = hy - 0.70 * R, yBot = hy + 0.70 * R, ph = yBot - yTop;
    const pps = (xc - plotL) / WINDOW_S;
    const now = Date.now(), n = Math.max(S.decode.length, S.prefill.length);
    const yv = (v, max) => yBot - (Math.max(0, Math.min(max, v)) / max) * ph;
    const paperR = hx + R - 8;

    // ---- the housing: one outline round the paper and the dial - square at the reel's end, a half circle round the dial
    const hT = hy - R + 1.5, hB = hy + R - 1.5, housing = () => {             // the round end is the dial's own bezel
      ctx.beginPath(); ctx.moveTo(6, hT); ctx.lineTo(hx, hT); ctx.arc(hx, hy, R - 1.5, -Math.PI / 2, Math.PI / 2);
      ctx.lineTo(6, hB); ctx.arcTo(1.5, hB, 1.5, hB - 4.5, 4.5); ctx.lineTo(1.5, hT + 4.5); ctx.arcTo(1.5, hT, 6, hT, 4.5); ctx.closePath();
    };
    const tray = ctx.createLinearGradient(0, 0, 0, H);
    tray.addColorStop(0, "#2b2418"); tray.addColorStop(1, "#14110c");
    housing(); ctx.fillStyle = tray; ctx.fill();

    // ---- the paper (inside the housing: the half circle trims its corners at the dial's end)
    ctx.save(); housing(); ctx.clip();
    ctx.save();
    ctx.shadowColor = "rgba(0,0,0,.45)"; ctx.shadowBlur = 10; ctx.shadowOffsetY = 3;
    ctx.fillStyle = C.paper; rrect(pad + roll * 0.6, pad - 2, paperR - pad - roll * 0.6, H - 2 * pad + 4, 3); ctx.fill();
    ctx.restore();
    ctx.save();
    ctx.restore();
    ctx.save();
    housing(); ctx.clip();
    ctx.beginPath(); ctx.rect(pad + roll * 0.6, pad - 2, paperR - pad - roll * 0.6, H - 2 * pad + 4); ctx.clip();
    // the paper curls down into the take-up reel
    const curl = ctx.createLinearGradient(pad + roll * 0.6, 0, pad + roll + 30 * sc, 0);
    curl.addColorStop(0, "rgba(40,28,10,.55)"); curl.addColorStop(1, "rgba(40,28,10,0)");
    ctx.fillStyle = curl; ctx.fillRect(pad + roll * 0.6, pad - 2, roll + 30 * sc, H - 2 * pad + 4);

    // sprocket holes along both edges, moving with the paper (one every 2.5 s of the wall clock)
    const hole = 2.5 * pps, hOff = ((now / 1000) % 2.5) * pps;
    for (const hyy of [pad + 6 * sc, H - pad - 6 * sc]) {
      for (let x = xc - hOff; x > plotL - 14; x -= hole) {
        ctx.beginPath(); ctx.arc(x, hyy, 3.2 * sc, 0, 6.2832); ctx.fillStyle = "#2a2116"; ctx.fill();
        ctx.beginPath(); ctx.arc(x, hyy + .6, 3.2 * sc, 0.1, 3.0); ctx.strokeStyle = "rgba(255,255,255,.35)"; ctx.lineWidth = .8; ctx.stroke();
      }
    }

    // ---- what the engine was doing: the paper's shading, from the readings
    ctx.save();
    ctx.beginPath(); ctx.rect(plotL, yTop - 12 * sc, xc - plotL, ph + 24 * sc); ctx.clip();
    const phase = (i) => ((S.decode[i] || 0) > 0 ? 2 : (S.prefill[i] || 0) > 0 ? 1 : 0);
    const xi = (i) => xc - ((n - 1 - i) + elapsed) * pps;
    ctx.font = `400 ${13 * sc}px ${DISPLAY}`; ctx.textBaseline = "top"; ctx.textAlign = "left";
    for (let i = 0; i < n;) {
      const p = phase(i);
      let j = i;
      while (j + 1 < n && phase(j + 1) === p) j++;
      if (p) {
        const x0 = xi(i) - pps, x1 = xi(j), w = x1 - x0;
        ctx.fillStyle = p === 1 ? C.bandTeal : C.bandRed;
        ctx.fillRect(x0, yTop - 12 * sc, w, ph + 24 * sc);
        if (w > 64 * sc) { ctx.fillStyle = p === 1 ? C.teal : C.red; ctx.globalAlpha = .9; ctx.fillText(p === 1 ? "READING" : "GENERATING", x0 + 6, yTop - 9 * sc); ctx.globalAlpha = 1; }
      }
      i = j + 1;
    }
    // the ruling: a line every quarter of the scale (they run on into the dial), one every ten seconds of the wall clock
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) { ctx.strokeStyle = i === 0 ? C.grid : C.grid2; const y = Math.round(yBot - (ph * i) / 4) + .5; ctx.beginPath(); ctx.moveTo(plotL, y); ctx.lineTo(xc, y); ctx.stroke(); }
    const t10 = (now / 1000) % 10;
    for (let k = 0; k <= 6; k++) { const x = Math.round(xc - (t10 + k * 10) * pps) + .5; if (x < plotL) continue; ctx.strokeStyle = C.grid2; ctx.beginPath(); ctx.moveTo(x, yTop); ctx.lineTo(x, yBot); ctx.stroke(); }
    // ---- the traces: what the pens wrote
    for (const [key, colour, max, arr] of [["prefill", C.teal, S.pMax, S.prefill], ["decode", C.red, S.dMax, S.decode]]) {
      const m = arr.length;
      if (!m) continue;
      const pts = arr.map((v, i) => [xc - ((m - 1 - i) + elapsed) * pps, yv(v, max)]);
      pts.push([xc, yv(S.pen[key], max)]);                     // the last stretch runs up to the pen as it settles
      const g = ctx.createLinearGradient(0, yTop, 0, yBot);
      g.addColorStop(0, colour + "38"); g.addColorStop(1, colour + "00");
      ctx.beginPath(); ctx.moveTo(pts[0][0], yBot);
      for (const p of pts) ctx.lineTo(p[0], p[1]);
      ctx.lineTo(xc, yBot); ctx.closePath(); ctx.fillStyle = g; ctx.fill();
      ctx.beginPath();
      pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
      ctx.lineJoin = "round"; ctx.lineWidth = 2 * sc; ctx.strokeStyle = colour; ctx.stroke();
    }
    ctx.restore();
    // the scales on the paper's left: decode (the red pen's), and the clock under the paper
    ctx.font = `400 ${15 * sc}px ${DISPLAY}`; ctx.textBaseline = "middle"; ctx.textAlign = "right"; ctx.fillStyle = C.red;
    for (let i = 0; i <= 4; i += 2) ctx.fillText(String(+(S.dMax * i / 4).toFixed(1)), plotL - 6, yBot - (ph * i) / 4);
    ctx.font = `500 ${9.5 * sc}px ${MONO}`; ctx.fillStyle = C.text; ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
    for (let k = 0; k <= 5; k++) {
      const t = Math.floor(now / 10000) * 10000 - k * 20000, x = xc - ((now - t) / 1000) * pps;
      if (x < plotL + 22 || x > xc - 22) continue;
      ctx.fillText(new Date(t).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false}), x, yBot + 13 * sc);
    }
    ctx.restore();

    // ---- the take-up reel: the old paper winds away on the left
    const rx = pad, rw = roll, g1 = ctx.createLinearGradient(rx, 0, rx + rw, 0);
    g1.addColorStop(0, "#6e6150"); g1.addColorStop(.18, "#d9cfb6"); g1.addColorStop(.45, "#f7f0da"); g1.addColorStop(.75, "#cdbf9f"); g1.addColorStop(1, "#7a6c58");
    ctx.save(); ctx.shadowColor = "rgba(0,0,0,.5)"; ctx.shadowBlur = 8; ctx.shadowOffsetX = 2;
    ctx.fillStyle = g1; rrect(rx, pad - 3, rw, H - 2 * pad + 6, rw * 0.45); ctx.fill(); ctx.restore();
    ctx.strokeStyle = "rgba(60,44,20,.32)"; ctx.lineWidth = 1;
    for (let k = 1; k <= 4; k++) { const x = rx + (rw * k) / 5; ctx.beginPath(); ctx.moveTo(x, pad); ctx.lineTo(x, H - pad); ctx.stroke(); }

    // ---- the dial: the paper's right end, a round window in a chrome bezel; the ruler is the contact line
    const Rw = R - 10 * sc;
    ctx.save();
    ctx.beginPath(); ctx.arc(hx, hy, Rw, 0, 6.2832); ctx.clip();
    const vg = ctx.createRadialGradient(hx, hy, Rw * 0.45, hx, hy, Rw);
    vg.addColorStop(0, "rgba(255,255,255,.10)"); vg.addColorStop(1, "rgba(70,48,14,.28)");
    ctx.fillStyle = vg; ctx.fillRect(hx - Rw, hy - Rw, 2 * Rw, 2 * Rw);
    // the ruler: both scales on the contact line
    ctx.strokeStyle = C.ink; ctx.lineWidth = 1.4 * sc;
    ctx.beginPath(); ctx.moveTo(xc, yTop - 3); ctx.lineTo(xc, yBot + 3); ctx.stroke();
    for (let i = 0; i <= 20; i++) {
      const y = yBot - (ph * i) / 20, major = i % 5 === 0;
      ctx.strokeStyle = C.red; ctx.lineWidth = (major ? 2.2 : 1) * sc; ctx.beginPath(); ctx.moveTo(xc, y); ctx.lineTo(xc - (major ? 11 : 5) * sc, y); ctx.stroke();
      ctx.strokeStyle = C.teal; ctx.beginPath(); ctx.moveTo(xc, y); ctx.lineTo(xc + (major ? 11 : 5) * sc, y); ctx.stroke();
    }
    ctx.font = `400 ${15 * sc}px ${DISPLAY}`; ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i += 2) {
      const y = yBot - (ph * i) / 4;
      ctx.fillStyle = C.red; ctx.textAlign = "right"; ctx.fillText(String(+(S.dMax * i / 4).toFixed(1)), xc - 14 * sc, y);
      ctx.fillStyle = C.teal; ctx.textAlign = "left"; ctx.font = `400 ${13.5 * sc}px ${DISPLAY}`; ctx.fillText(String(+(S.pMax * i / 4).toFixed(1)), xc + 14 * sc, y);
      ctx.font = `400 ${15 * sc}px ${DISPLAY}`;
    }
    // the pen arms: from the hub to the contact line - each tip is the pen, writing on the paper
    for (const [key, colour, max] of [["prefill", C.teal, S.pMax], ["decode", C.red, S.dMax]]) {
      const y = yv(S.pen[key], max);
      ctx.save();
      ctx.lineCap = "round"; ctx.shadowColor = "rgba(0,0,0,.4)"; ctx.shadowBlur = 3 * sc; ctx.shadowOffsetX = 1; ctx.shadowOffsetY = 2;
      const ang = Math.atan2(y - hy, xc - hx);
      ctx.strokeStyle = colour; ctx.lineWidth = 3.2 * sc;
      ctx.beginPath(); ctx.moveTo(hx - Math.cos(ang) * 16 * sc, hy - Math.sin(ang) * 16 * sc); ctx.lineTo(xc, y); ctx.stroke();    // the arm, with a short counterweight tail
      ctx.restore();
      ctx.beginPath(); ctx.arc(xc, y, 5.2 * sc, 0, 6.2832); ctx.fillStyle = colour; ctx.fill();
      ctx.lineWidth = 1.4 * sc; ctx.strokeStyle = "#1b1712"; ctx.stroke();                                                       // the nib
    }
    ctx.textAlign = "center"; ctx.textBaseline = "alphabetic"; ctx.fillStyle = C.ink;
    ctx.globalAlpha = .78; ctx.font = `400 ${13 * sc}px ${DISPLAY}`; ctx.fillText("S T R A T A", hx + R * 0.22, hy + R * 0.44);
    ctx.globalAlpha = .55; ctx.font = `400 ${10 * sc}px ${DISPLAY}`; ctx.fillText("TOK / S  ·  HOT ROD", hx + R * 0.22, hy + R * 0.58);
    ctx.globalAlpha = 1;
    const hg = ctx.createRadialGradient(hx - 3 * sc, hy - 3 * sc, 1, hx, hy, 11 * sc);
    hg.addColorStop(0, "#ffffff"); hg.addColorStop(.5, "#a7adb4"); hg.addColorStop(1, "#3e434a");
    ctx.beginPath(); ctx.arc(hx, hy, 10 * sc, 0, 6.2832); ctx.fillStyle = hg; ctx.fill(); ctx.strokeStyle = "#17130f"; ctx.lineWidth = 1; ctx.stroke();
    ctx.strokeStyle = "rgba(20,16,12,.65)"; ctx.lineWidth = 1.6 * sc;                    // the slot of the hub's screw
    ctx.beginPath(); ctx.moveTo(hx - 5.5 * sc, hy + 2.5 * sc); ctx.lineTo(hx + 5.5 * sc, hy - 2.5 * sc); ctx.stroke();
    // the glass
    const gl = ctx.createLinearGradient(hx - Rw, hy - Rw, hx, hy);
    gl.addColorStop(0, "rgba(255,255,255,.42)"); gl.addColorStop(1, "rgba(255,255,255,0)");
    ctx.beginPath(); ctx.ellipse(hx - Rw * 0.28, hy - Rw * 0.5, Rw * 0.66, Rw * 0.32, -0.5, 0, 6.2832); ctx.fillStyle = gl; ctx.fill();
    const gl2 = ctx.createLinearGradient(hx, hy + Rw, hx + Rw * .6, hy + Rw * .2);
    gl2.addColorStop(0, "rgba(255,255,255,.22)"); gl2.addColorStop(1, "rgba(255,255,255,0)");
    ctx.beginPath(); ctx.ellipse(hx + Rw * 0.46, hy + Rw * 0.52, Rw * 0.38, Rw * 0.12, -0.75, 0, 6.2832); ctx.fillStyle = gl2; ctx.fill();
    ctx.restore();
    // the chrome bezel: a knurled outer lip, the polished ring, a thin inner step and a black gasket against the glass
    ctx.save();
    ctx.shadowColor = "rgba(0,0,0,.55)"; ctx.shadowBlur = 14 * sc; ctx.shadowOffsetY = 5;
    ctx.beginPath(); ctx.arc(hx, hy, R - 5 * sc, 0, 6.2832); ctx.lineWidth = 10 * sc;
    let ring;
    if (ctx.createConicGradient) {
      ring = ctx.createConicGradient(-0.7, hx, hy);
      [[0, "#f6f8fa"], [.1, "#8c929a"], [.22, "#fbfcfd"], [.36, "#555a62"], [.5, "#dde1e5"], [.64, "#767c84"], [.8, "#f1f3f5"], [1, "#f6f8fa"]].forEach(([o, c]) => ring.addColorStop(o, c));
    } else {
      ring = ctx.createLinearGradient(hx - R, hy - R, hx + R, hy + R);
      [[0, "#fff"], [.25, "#8c929a"], [.5, "#e9ecef"], [.75, "#5c6169"], [1, "#f6f8fa"]].forEach(([o, c]) => ring.addColorStop(o, c));
    }
    ctx.strokeStyle = ring; ctx.stroke();
    ctx.restore();
    ctx.lineWidth = Math.max(1, sc);                                       // the knurling on the outer lip
    for (let k = 0; k < 120; k++) {
      const a = (k / 120) * 6.2832, c = Math.cos(a), s = Math.sin(a);
      ctx.strokeStyle = k % 2 ? "rgba(0,0,0,.28)" : "rgba(255,255,255,.55)";
      ctx.beginPath(); ctx.moveTo(hx + c * (R - 1.5 * sc), hy + s * (R - 1.5 * sc)); ctx.lineTo(hx + c * (R - 3.6 * sc), hy + s * (R - 3.6 * sc)); ctx.stroke();
    }
    ctx.strokeStyle = "rgba(255,255,255,.7)"; ctx.lineWidth = .8;                       // the inner step
    ctx.beginPath(); ctx.arc(hx, hy, Rw + 1.6 * sc, 0, 6.2832); ctx.stroke();
    ctx.strokeStyle = "#0c0b0a"; ctx.lineWidth = 2.6 * sc;                              // the gasket
    ctx.beginPath(); ctx.arc(hx, hy, Rw + .4 * sc, 0, 6.2832); ctx.stroke();
    ctx.lineWidth = 1; ctx.strokeStyle = "#17130f";
    ctx.beginPath(); ctx.arc(hx, hy, R, 0, 6.2832); ctx.stroke();

    // the housing's chrome edge: a polished rim with a dark inner line, lit from above
    const rim = ctx.createLinearGradient(0, 0, 0, H);
    rim.addColorStop(0, "#f4f6f8"); rim.addColorStop(.18, "#9aa0a7"); rim.addColorStop(.5, "#e3e6e9"); rim.addColorStop(.82, "#5f646b"); rim.addColorStop(1, "#c9ced3");
    // the straight edges only, ending where they meet the bezel (the bezel is the round end)
    const edge = (o) => {
      const xe = hx - Math.sqrt(Math.max(0, (R - 4 * sc) ** 2 - (R - 1.5 - o) ** 2));
      ctx.beginPath(); ctx.moveTo(xe, hT + o); ctx.lineTo(6, hT + o); ctx.arcTo(1.5 + o, hT + o, 1.5 + o, hT + 4.5, 4.5 - o);
      ctx.lineTo(1.5 + o, hB - 4.5); ctx.arcTo(1.5 + o, hB - o, 6, hB - o, 4.5 - o); ctx.lineTo(xe, hB - o);
    };
    edge(0); ctx.lineWidth = 3; ctx.strokeStyle = rim; ctx.stroke();
    edge(2); ctx.lineWidth = 1; ctx.strokeStyle = "rgba(0,0,0,.6)"; ctx.stroke();
  }

  // ------------------------------------------------------------------ the loop: the paper rolls, the pens settle
  let raf = 0, last = 0;
  const visible = () => !document.hidden && root.offsetParent !== null && root.getBoundingClientRect().width > 0;
  function frame(ts) {
    raf = 0;
    if (!visible()) return;
    raf = requestAnimationFrame(frame);
    if (ts - last < 28) return;
    const dt = Math.min(0.05, (ts - (last || ts - 28)) / 1000);
    last = ts;
    const f = 1 - Math.exp(-dt / 0.16);
    S.pen.decode += (S.v.decode - S.pen.decode) * f;
    S.pen.prefill += (S.v.prefill - S.pen.prefill) * f;
    draw(Math.min(1.2, (performance.now() - S.pollT) / 1000));
  }
  function ensureLoop() { if (!raf && visible()) raf = requestAnimationFrame(frame); }
  document.addEventListener("visibilitychange", ensureLoop);
  window.addEventListener("resize", () => { if (still) draw(0); });
  new MutationObserver(ensureLoop).observe($("view-monitor") || document.body, {attributes: true, attributeFilter: ["hidden"]});
})();
