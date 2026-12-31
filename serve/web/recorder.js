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
      <span class="rec__key"><i class="rec__sw rec__sw--read"></i>reading the prompt<i class="rec__sw rec__sw--gen"></i>generating<i class="rec__sw rec__sw--redo" hidden></i><span class="rec__redo" hidden>redoing after a rewind</span><i class="rec__sw rec__sw--donor-read" hidden></i><span class="rec__donor" hidden>donor prefill</span><i class="rec__sw rec__sw--donor" hidden></i><span class="rec__donor" hidden>donor writing</span></span>
    </div>
    <div class="rec__body">
      <div class="rec__main">
      <div class="rec__paper"><canvas class="rec__canvas" role="img" aria-label="Decode and prefill speed over the last minute"></canvas></div>
      </div>
      <div class="rec__reads">
        <div class="rec__read rec__read--red"><b id="rec-decode">–</b><small>tok/s</small><span>Decode</span><em id="rec-decode-cap"></em><em id="rec-donor-share" hidden></em></div>
        <div class="rec__read rec__read--purple" id="rec-dn-decode-box" hidden><b id="rec-dn-decode">–</b><small>tok/s</small><span>Donor decode</span></div>
        <div class="rec__read rec__read--teal"><b id="rec-prefill">–</b><small>tok/s</small><span>Prefill</span><em id="rec-prefill-cap"></em></div>
        <div class="rec__read rec__read--blue" id="rec-dn-read-box" hidden><b id="rec-dn-read">–</b><small>tok/s</small><span>Donor prefill</span></div>
      </div>
    </div>
`;
  const canvas = root.querySelector(".rec__canvas");
  let ctx = canvas.getContext("2d");                                      // (swapped for an offscreen one while a cached layer is painted)

  // ------------------------------------------------------------------ the data: the poll's histories
  const S = {decode: [], prefill: [], rb: [], pollT: performance.now(), headT: null, dMax: 20, pMax: 200, pen: {decode: 0, prefill: 0, dnDecode: 0, dnRead: 0}, v: {decode: 0, prefill: 0, dnDecode: 0, dnRead: 0}, dnDecode: [], dnRead: [], dnDMax: 10, dnRMax: 100};
  const peak = (a) => a.reduce((m, x) => (x > m ? x : m), 0);
  const num = (a) => (a || []).map((x) => (x == null || !isFinite(x) ? 0 : x));
  const fmt1 = (v) => (Math.round(v * 10) / 10).toFixed(1);   // one decimal, as the speed card shows it
  const lead = (id) => { const e = $(id); return e && e.firstChild && e.firstChild.nodeValue ? e.firstChild.nodeValue : "–"; };
  const cap = (id) => ($(id) ? $(id).textContent : "");

  // the licence plate: the model, in the state bar
  const plate = document.createElement("div");
  plate.className = "plate";
  plate.innerHTML = '<span class="plate__top">Strata · Hot Rod</span><b class="plate__id">–</b><span class="plate__donor" hidden></span><span class="plate__bot"></span>';
  const plateHost = document.querySelector(".state-card__head");
  const plateMount = document.createElement("div");                         // the plate and its switch (controls.js puts the Model switch here)
  plateMount.className = "plate-mount";
  plateMount.appendChild(plate);
  if (plateHost) plateHost.appendChild(plateMount); else plateMount.hidden = true;

  // how many one-second samples the new history has beyond the last one (the histories carry no timestamps): -1 when it cannot tell
  function arrived(a, b, expect) {
    if (!a.length || !b.length) return -1;
    if (b.length > a.length) {                                              // still filling: the new ones are appended
      for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return -1;
      return b.length - a.length;
    }
    if (b.length < a.length) return -1;
    const fits = (k) => { for (let i = 0; i + k < a.length; i++) if (a[i + k] !== b[i]) return false; return true; };
    if (expect >= 0 && expect <= 6 && fits(expect)) return expect;           // the count the elapsed time predicts, when the data agrees
    for (let k = 0; k <= 6; k++) if (fits(k)) return k;
    return -1;
  }

  function onMetrics(e) {
    const {live, h, eng} = e.detail;
    const prevD = S.decode, nowT = performance.now();
    S.decode = num(h && h.tok_s);
    S.prefill = num(h && (h.prefill_tok_s_now != null ? h.prefill_tok_s_now : h.prefill_tok_s_mean));   // the speed now, not the request's mean
    S.dnDecode = num(h && h.donor_tok_s); S.dnRead = num(h && h.donor_read_tok_s);          // the donor's two waveforms (empty without a donor)
    S.rb = num(h && h.rb);                                                   // DS4_ROLLBACK: 0 nothing, 1 redoing, 2 the rewind
    const k = arrived(prevD, S.decode, Math.round((nowT - S.pollT) / 1000));
    if (S.headT == null || k < 0) S.headT = nowT;                          // the clock of the newest sample
    else {
      S.headT += k * 1000;
      const err = nowT - S.headT;
      S.headT = Math.abs(err) > 2500 ? nowT : S.headT + err * 0.1;
    }
    S.pollT = nowT;
    S.name = eng && eng.model ? String(eng.model).split("-")[0].toUpperCase() : "";   // this model's short name, shown on its bands when a donor is beside it
    const dm = eng && eng.donor;                                            // the donor's writing spans, in the server's clock (with the clock they were read at)
    S.donor = dm && typeof dm.now === "number" && Array.isArray(dm.donor_spans) ? {now: dm.now, spans: dm.donor_spans} : null;
    // one tokens-per-second scale for the decode traces of both models, one for the prefill / reading traces: a number on the paper means the same for each
    S.dMax = nice(Math.max(10, peak(S.decode) * 1.15, peak(S.dnDecode) * 1.15));
    S.pMax = nice(Math.max(100, peak(S.prefill) * 1.15, peak(S.dnRead) * 1.15));
    // the donor's traces and needle run on the donor's own scales (its rate on its own 0-10 style scale), not Qwen's
    S.dnDMax = nice(Math.max(10, peak(S.dnDecode) * 1.15)); S.dnRMax = nice(Math.max(100, peak(S.dnRead) * 1.15));
    S.needleMax = {decode: S.dMax, prefill: S.pMax};
    S.v.decode = S.decode.length ? S.decode[S.decode.length - 1] : 0;
    S.v.prefill = S.prefill.length ? S.prefill[S.prefill.length - 1] : 0;
    S.v.dnDecode = S.dnDecode.length ? S.dnDecode[S.dnDecode.length - 1] : 0; S.v.dnRead = S.dnRead.length ? S.dnRead[S.dnRead.length - 1] : 0;
    const dnOn = !!S.donor;   // a donor model is configured: its counters are there, idle or not
    $("rec-dn-decode-box").hidden = !dnOn; $("rec-dn-read-box").hidden = !dnOn;
    // like the model's own two: the last speed it had, "–" until it has had one (an idle donor is no reading of zero)
    const lastPos = (a) => { for (let i = a.length - 1; i >= 0; i--) if (a[i] > 0) return a[i]; return null; };
    S.dnLastRead = lastPos(S.dnRead) ?? S.dnLastRead; S.dnLastDecode = lastPos(S.dnDecode) ?? S.dnLastDecode;
    $("rec-dn-read").textContent = S.dnLastRead != null ? S.dnLastRead.toFixed(0) : "–";
    $("rec-dn-decode").textContent = S.dnLastDecode != null ? S.dnLastDecode.toFixed(1) : "–";
    // the counter: while Qwen generates, the engine's own mean rate for the request (live.tok_s_mean, reported by the server), so it
    // does not jump with each second's window; otherwise the speed card's number
    $("rec-decode").textContent = live && live.state === "generating" && live.tok_s_mean != null ? fmt1(live.tok_s_mean) : lead("mv-speed");
    $("rec-prefill").textContent = lead("mv-prefill");
    $("rec-decode-cap").textContent = cap("ms-speed");
    $("rec-prefill-cap").textContent = cap("ms-prefill");
    const anyRb = S.rb.some((v) => v > 0);                                    // the legend entry shows only once rollback has acted in this window
    for (const el of root.querySelectorAll(".rec__sw--redo, .rec__redo")) el.hidden = !anyRb;
    for (const el of root.querySelectorAll(".rec__sw--donor, .rec__sw--donor-read, .rec__donor")) el.hidden = !S.donor;
    const rbk = live && live.rollback;                                        // what the engine is doing now, in words, under the decode figure
    if (rbk && rbk.rewinds > 0) $("rec-decode-cap").textContent = (rbk.state === 2 ? "rewound" : rbk.state === 1 ? "redoing" : "decoding") + `, ${rbk.rewinds} rewind${rbk.rewinds === 1 ? "" : "s"}`;
    const ds = eng && eng.donor_share;                                        // donor experts inside the host's layers, while it writes
    $("rec-donor-share").hidden = !(ds && live && live.state === "generating");
    if (ds) $("rec-donor-share").textContent = `DeepSeek ${ds.experts.toFixed(1)} experts/token · ${ds.weight.toFixed(0)}% weight`;
    canvas.setAttribute("aria-label", `Decode ${lead("mv-speed")} and prefill ${lead("mv-prefill")} tokens per second, over the last minute`);
    root.dataset.state = live.state;
    if (eng) {
      const plateName = (id) => (typeof shortModelName === "function" ? shortModelName(id) : String(id));   // the same short name as the empty chat's chips (app.js)
      const idEl = plate.querySelector(".plate__id");
      idEl.textContent = eng.model ? plateName(eng.model) : "–"; idEl.title = String(eng.model || "");
      const dn = plate.querySelector(".plate__donor");                            // a donor model beside this one: "+ name", lit while it writes
      dn.hidden = !(eng.donor && eng.donor.model);
      if (!dn.hidden) { dn.textContent = "+ " + plateName(eng.donor.model); dn.title = String(eng.donor.model); dn.dataset.active = eng.donor.active ? "1" : "0"; }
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
         bandRed: css("--rec-band-red"), bandTeal: css("--rec-band-teal"), ink: css("--rec-ink"),
         amber: css("--rec-amber"), bandAmber: css("--rec-band-amber"), bandAmber2: css("--rec-band-amber2"),
         donor: css("--rec-donor"), donorRead: css("--rec-donor-read"), bandDonorRead: css("--rec-band-donor-read"), bandDonor: css("--rec-band-donor")};
  };
  colours();
  new MutationObserver(colours).observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});

  const MONO = "ui-monospace, 'Cascadia Code', Consolas, monospace";
  const DISPLAY = "'Bebas Neue', 'Arial Narrow', Impact, sans-serif";
  const fmt = (v, max) => (max <= 20 ? v.toFixed(1) : String(Math.round(v)));
  const rrect = (x, y, w, h, r) => {                                  // (arcTo, not roundRect: older browsers have no roundRect)
    r = Math.max(0, Math.min(r, w / 2, h / 2));
    ctx.beginPath(); ctx.moveTo(x + r, y);
    ctx.arcTo(x + w, y, x + w, y + h, r); ctx.arcTo(x + w, y + h, x, y + h, r); ctx.arcTo(x, y + h, x, y, r); ctx.arcTo(x, y, x + w, y, r);
    ctx.closePath();
  };

  // straight lines from sample to sample, added to the current path: what is drawn is what was measured, with no curve fitted through it
  function trace(pts) {
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
  }

  let cacheKey = "", layerUnder = null, layerOver = null, layerCaps = null, layerWarned = false;
  if (document.fonts && document.fonts.ready) document.fonts.ready.then(() => { cacheKey = ""; });   // the display face arrived: repaint the cached text

  function draw(elapsed) {
    const dpr = window.devicePixelRatio || 1, W = canvas.clientWidth, H = canvas.clientHeight;
    if (!W || !H) return;
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) { canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr); }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    // the geometry scales with the height: the dial's radius, the paper, the roll, the pens' contact line
    const pad = 6, R = Math.round(Math.min(H / 2 - pad, W * 0.2)), sc = Math.max(0.62, R / 100);   // the dial scales with the instrument: its height, and on a narrow one its width
    const hx = W - R - pad, hy = H / 2, xc = hx - Math.round(R * 0.5);          // the hub, and the contact line the pens write on
    const roll = Math.round(26 * sc), plotL = pad + roll;          // the paper (bands, ruling, traces) runs right up to the take-up reel
    const yTop = hy - 0.60 * R, yBot = hy + 0.60 * R, ph = yBot - yTop;
    const pps = (xc - plotL) / WINDOW_S;
    S.pps = pps * dpr;                                                      // the paper's speed in device pixels a second (the loop's pace)
    const now = Date.now(), n = Math.max(S.decode.length, S.prefill.length, S.rb.length);
    const yv = (v, max) => yBot - (Math.max(0, Math.min(max, v)) / max) * ph;
    const bw = 10 * sc, Rw = R - bw, Rm = R - bw / 2, L = pad + roll * 0.6;   // the trim's width; the window; the trim's centre line
    // the window the paper shows through: open at the reel, round at the dial
    const win = (r0) => {
      ctx.beginPath(); ctx.moveTo(L, hy - r0); ctx.lineTo(hx, hy - r0); ctx.arc(hx, hy, r0, -Math.PI / 2, Math.PI / 2); ctx.lineTo(L, hy + r0);
    };

    // ---- the paper
    ctx.save();
    win(Rw); ctx.closePath(); ctx.fillStyle = C.paper; ctx.fill();
    win(Rw); ctx.closePath(); ctx.clip();
    // the paper curls down into the take-up reel
    const curl = ctx.createLinearGradient(L, 0, pad + roll + 30 * sc, 0);
    curl.addColorStop(0, "rgba(40,28,10,.55)"); curl.addColorStop(1, "rgba(40,28,10,0)");
    ctx.fillStyle = curl; ctx.fillRect(L, 0, roll + 30 * sc, H);

    // sprocket holes along both edges, moving with the paper (one every 2.5 s of the wall clock)
    const hole = 2.5 * pps, hOff = ((now / 1000) % 2.5) * pps;
    for (const hyy of [hy - Rw + 6 * sc, hy + Rw - 6 * sc]) {
      for (let x = xc - hOff; x > plotL - 14; x -= hole) {
        ctx.beginPath(); ctx.arc(x, hyy, 3.2 * sc, 0, 6.2832); ctx.fillStyle = "#2a2116"; ctx.fill();
        ctx.beginPath(); ctx.arc(x, hyy + .6, 3.2 * sc, 0.1, 3.0); ctx.strokeStyle = "rgba(255,255,255,.35)"; ctx.lineWidth = .8; ctx.stroke();
      }
    }

    // ---- what the engine was doing: the paper's shading, from the readings
    ctx.save();
    ctx.beginPath(); ctx.rect(plotL, yTop - 12 * sc, xc - plotL, ph + 24 * sc); ctx.clip();
    const phase = (i) => ((S.rb[i] || 0) >= 2 ? 4 : (S.rb[i] || 0) === 1 ? 3 : (S.decode[i] || 0) > 0 ? 2 : (S.prefill[i] || 0) > 0 ? 1 : 0);   // 3 redoing, 4 the rewind
    const pn = performance.now(), head = S.headT == null ? pn : S.headT;
    const xAt = (i, len) => xc - ((pn - (head - (len - 1 - i) * 1000)) / 1000) * pps;      // each sample at its own time
    const xi = (i) => xAt(i, n);
    ctx.font = `400 ${13 * sc}px ${DISPLAY}`; ctx.textBaseline = "top"; ctx.textAlign = "left";
    const BAND = {1: [C.bandTeal, C.teal, "READING"], 2: [C.bandRed, C.red, "GENERATING"], 3: [C.bandAmber, C.amber, "REDOING"], 4: [C.bandAmber2, C.amber, "REWOUND"]};
    for (let i = 0; i < n;) {
      const p = phase(i);
      let j = i;
      while (j + 1 < n && phase(j + 1) === p) j++;
      if (p) {
        const x0 = xi(i) - pps, x1 = xi(j), w = x1 - x0;
        ctx.fillStyle = BAND[p][0];
        ctx.fillRect(x0, yTop - 12 * sc, w, ph + 24 * sc);
        if (p === 4) { ctx.fillStyle = C.amber; ctx.fillRect(x0, yTop - 12 * sc, Math.max(1.5, 1.6 * sc), ph + 24 * sc); }   // the rewind's own rule
        const word = BAND[p][2], lw = ctx.measureText(word).width, vis0 = Math.max(x0, plotL);
        let lx = vis0 + 6;                                   // the word keeps to the left of what is visible of its band...
        if (lx + lw > x1 - 4) lx = x1 - 4 - lw;              // ...and leaves with the band's end, never jumping ahead of it
        if (x1 - vis0 > lw * 0.5 && lx > x0 + 2) { ctx.fillStyle = BAND[p][1]; ctx.globalAlpha = .9; ctx.fillText(word, lx, yTop - 9 * sc); ctx.globalAlpha = 1; }
      }
      i = j + 1;
    }
    // the donor's pins: each span the donor wrote, on the paper's own clock (a server time maps through the sample clock: the head is the
    // newest reading, read at the poll's server time dn.now), in the donor's colour over the shading and under the traces; an open span runs to the pen
    const dn = S.donor;
    const donorX = (T) => xc - ((pn - (head - (dn.now - T) * 1000)) / 1000) * pps;
    const pins = [];
    if (dn) for (const sp of dn.spans) {
      const x0 = donorX(sp.start), x1 = sp.end == null ? xc : Math.min(donorX(sp.end), xc);
      if (x1 < plotL || x0 > xc) continue;                                  // (out of the window: nothing to draw)
      const vis0 = Math.max(x0, plotL);
      const rd = sp.phase === "read";                                       // the donor reading (its stand-ins catching up): a paler pin, named "reading"
      pins.push({vis0, x1, rd, model: ""});
      ctx.fillStyle = rd ? C.bandDonorRead : C.bandDonor; ctx.fillRect(vis0, yTop - 12 * sc, x1 - vis0, ph + 24 * sc);
      // (no rule at the pin's start: the band and its colour say it)
    }
    // the ruling: a line every quarter of the scale (they run on into the dial), one every ten seconds of the wall clock
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) { ctx.strokeStyle = i === 0 ? C.grid : C.grid2; const y = Math.round(yBot - (ph * i) / 4) + .5; ctx.beginPath(); ctx.moveTo(plotL, y); ctx.lineTo(xc, y); ctx.stroke(); }
    const t10 = (now / 1000) % 10;
    for (let k = 0; k <= 6; k++) { const x = Math.round(xc - (t10 + k * 10) * pps) + .5; if (x < plotL) continue; ctx.strokeStyle = C.grid2; ctx.beginPath(); ctx.moveTo(x, yTop); ctx.lineTo(x, yBot); ctx.stroke(); }
    // ---- the traces: what the pens wrote
    for (const [key, colour, max, arr] of [["prefill", C.teal, S.pMax, S.prefill], ["decode", C.red, S.dMax, S.decode],
                                           ["dnRead", C.donorRead, S.dnRMax, S.dnRead], ["dnDecode", C.donor, S.dnDMax, S.dnDecode]]) {
      const m = arr.length;
      if (!m) continue;
      let pts = arr.map((v, i) => [xAt(i, m), yv(v, max)]).filter((p, i, all) => p[0] > plotL - 3 * pps || i === all.length - 1 || all[i + 1][0] > plotL);
      if (pts.length && pts[0][0] > plotL - 2) pts.unshift([plotL - 2, pts[0][1]]);    // the oldest reading runs flat to the reel: the trace never starts short of it
      const penP = [xc, yv(S.pen[key], max)];                  // the last stretch glides up to the pen as it settles
      const dead = silent();                                   // no readings: the trace ends at the last one, nothing is drawn as measured
      if (!dead) { if (pts.length && penP[0] - pts[pts.length - 1][0] < 1) pts[pts.length - 1] = penP; else pts.push(penP); }
      const g = ctx.createLinearGradient(0, yTop, 0, yBot);
      g.addColorStop(0, colour + "38"); g.addColorStop(1, colour + "00");
      ctx.beginPath(); ctx.moveTo(pts[0][0], yBot); ctx.lineTo(pts[0][0], pts[0][1]);
      trace(pts);
      ctx.lineTo(dead ? pts[pts.length - 1][0] : xc, yBot); ctx.closePath(); ctx.fillStyle = g; ctx.fill();
      ctx.beginPath(); ctx.moveTo(pts[0][0], pts[0][1]);
      trace(pts);
      ctx.lineJoin = "round"; ctx.lineWidth = 2 * sc; ctx.strokeStyle = colour; ctx.stroke();
    }
    // the donor's names, after the traces so they read over them: at each pin's visible start, when the pin is wide enough for the name
    ctx.font = `400 ${13 * sc}px ${DISPLAY}`; ctx.textBaseline = "top"; ctx.textAlign = "left";
    for (const p of pins) {
      if (!p.model || p.x1 - p.vis0 < ctx.measureText(p.model).width + 14) continue;   // (the colour says which model and phase; the pin carries only its speed)
      ctx.fillStyle = p.rd ? C.donorRead : C.donor; ctx.globalAlpha = .95; ctx.fillText(p.model, p.vis0 + 6, yTop + 8 * sc); ctx.globalAlpha = 1;
    }
    ctx.restore();
    // the clock under the paper (the scales are the pens' ruler's)
    ctx.font = `500 ${9.5 * sc}px ${MONO}`; ctx.fillStyle = C.text; ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
    for (let k = 0; k <= 5; k++) {
      const t = Math.floor(now / 10000) * 10000 - k * 20000, x = xc - ((now - t) / 1000) * pps;
      if (x < plotL + 22 || x > xc - 22) continue;
      ctx.fillText(new Date(t).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false}), x, yBot + 13 * sc);
    }
    ctx.restore();

    // ---- the layers that never move, painted once (and again when the size, theme or scale changes)
    const paintUnder = () => {
    // ---- the dial face: the same window, at its round end; the ruler is the contact line
    ctx.save();
    win(Rw); ctx.closePath(); ctx.clip();
    const vg = ctx.createRadialGradient(hx, hy, Rw * 0.45, hx, hy, Rw);
    vg.addColorStop(0, "rgba(255,255,255,.10)"); vg.addColorStop(1, "rgba(70,48,14,.22)");
    // the dial plate: brushed metal from the contact line to the round end (the paper runs in under its edge)
    const mx0 = Math.round(xc), mw = hx + Rw - mx0, mT = hy - Rw, mH = 2 * Rw;
    const mg = ctx.createLinearGradient(0, mT, 0, mT + mH);
    mg.addColorStop(0, "#8d939a"); mg.addColorStop(.35, "#b3b8bd"); mg.addColorStop(.55, "#a8adb2"); mg.addColorStop(1, "#767c83");
    ctx.fillStyle = mg; ctx.fillRect(mx0, mT, mw, mH);
    if (ctx.createConicGradient) {                             // the sheen a brushed face shows: bright wedges about the hub
      const cg = ctx.createConicGradient(0.45, hx, hy);
      [[0, "rgba(255,255,255,0)"], [.10, "rgba(255,255,255,.55)"], [.22, "rgba(255,255,255,0)"], [.46, "rgba(0,0,0,.16)"],
       [.60, "rgba(255,255,255,.5)"], [.74, "rgba(255,255,255,0)"], [1, "rgba(255,255,255,0)"]].forEach(([o, c]) => cg.addColorStop(o, c));
      ctx.fillStyle = cg; ctx.fillRect(mx0, mT, mw, mH);
    }
    let seed = 7;                                               // the brushing: fine hairlines, light and dark, of varying reach (a fixed sequence)
    const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
    for (let y = mT; y < mT + mH; y += 0.8 * Math.max(1, sc)) {
      const a = rnd(), x0 = mx0 + rnd() * mw * 0.35, len = mw * (0.45 + rnd() * 0.55);
      ctx.fillStyle = a > 0.5 ? `rgba(255,255,255,${(0.06 + a * 0.16).toFixed(3)})` : `rgba(20,24,30,${(0.04 + a * 0.12).toFixed(3)})`;
      ctx.fillRect(x0, y, Math.min(len, mx0 + mw - x0), 0.7 * Math.max(1, sc));
    }
    const edgeSh = ctx.createLinearGradient(mx0 - 8 * sc, 0, mx0, 0);                     // the plate's edge: a shadow cast on the paper, a bevel on the metal
    edgeSh.addColorStop(0, "rgba(20,12,4,0)"); edgeSh.addColorStop(1, "rgba(20,12,4,.34)");
    ctx.fillStyle = edgeSh; ctx.fillRect(mx0 - 8 * sc, mT, 8 * sc, mH);
    ctx.fillStyle = "rgba(255,255,255,.75)"; ctx.fillRect(mx0, mT, 1.2, mH);
    // the recess: the window's edge is shaded inward, so the paper and the plate sit down inside the bezel
    win(Rw);
    ctx.lineJoin = "round";
    for (const [w, a] of [[16 * sc, .10], [10 * sc, .12], [5 * sc, .16]]) { ctx.lineWidth = w; ctx.strokeStyle = `rgba(0,0,0,${a})`; ctx.stroke(); }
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
      ctx.restore();
    };
    const paintOver = () => {
    ctx.save();
    win(Rw); ctx.closePath(); ctx.clip();
    ctx.textAlign = "center"; ctx.textBaseline = "alphabetic"; ctx.fillStyle = C.ink;
    ctx.globalAlpha = .78; ctx.font = `400 ${13 * sc}px ${DISPLAY}`; ctx.fillText("S T R A T A", hx + R * 0.22, hy + R * 0.44);
    ctx.globalAlpha = .55; ctx.font = `400 ${10 * sc}px ${DISPLAY}`; ctx.fillText("TOK / S  ·  HOT ROD", hx + R * 0.22, hy + R * 0.58);
    ctx.globalAlpha = 1;
    const hg = ctx.createRadialGradient(hx - 3 * sc, hy - 3 * sc, 1, hx, hy, 11 * sc);
    hg.addColorStop(0, "#ffffff"); hg.addColorStop(.5, "#a7adb4"); hg.addColorStop(1, "#3e434a");
    ctx.beginPath(); ctx.arc(hx, hy, 10 * sc, 0, 6.2832); ctx.fillStyle = hg; ctx.fill(); ctx.strokeStyle = "#17130f"; ctx.lineWidth = 1; ctx.stroke();
    ctx.strokeStyle = "rgba(20,16,12,.65)"; ctx.lineWidth = 1.6 * sc;                    // the slot of the hub's screw
    ctx.beginPath(); ctx.moveTo(hx - 5.5 * sc, hy + 2.5 * sc); ctx.lineTo(hx + 5.5 * sc, hy - 2.5 * sc); ctx.stroke();
    // the glass over the whole window: a long reflection along the top, a short one at the dial's foot
    const gl = ctx.createLinearGradient(0, hy - Rw, 0, hy - Rw * 0.35);
    gl.addColorStop(0, "rgba(255,255,255,.30)"); gl.addColorStop(1, "rgba(255,255,255,0)");
    ctx.fillStyle = gl; ctx.fillRect(L, hy - Rw, hx + Rw - L, Rw * 0.65);
    const gl2 = ctx.createLinearGradient(hx, hy + Rw, hx + Rw * .6, hy + Rw * .2);
    gl2.addColorStop(0, "rgba(255,255,255,.22)"); gl2.addColorStop(1, "rgba(255,255,255,0)");
    ctx.beginPath(); ctx.ellipse(hx + Rw * 0.46, hy + Rw * 0.52, Rw * 0.38, Rw * 0.12, -0.75, 0, 6.2832); ctx.fillStyle = gl2; ctx.fill();
    ctx.restore();

    // ---- the chrome trim: the bezel's band, along the paper and round the dial, open at the reel
    const band = ctx.createLinearGradient(0, hy - R, 0, hy + R);
    [[0, "#f6f8fa"], [.03, "#8c929a"], [.06, "#fbfcfd"], [.1, "#5d626a"], [.3, "#dde1e5"], [.5, "#9aa0a7"], [.7, "#f1f3f5"],
     [.9, "#6a7078"], [.94, "#e9ecef"], [.97, "#767c84"], [1, "#c9ced3"]].forEach(([o, c]) => band.addColorStop(o, c));
    ctx.save();
    ctx.shadowColor = "rgba(0,0,0,.55)"; ctx.shadowBlur = 12 * sc; ctx.shadowOffsetY = 4;
    win(Rm); ctx.lineWidth = bw; ctx.lineCap = "butt"; ctx.strokeStyle = band; ctx.stroke();
    ctx.restore();
    // the knurling on the outer lip: along both straight edges and round the dial, at one pitch
    const pitch = (Math.PI * R) / 60, k0 = R - 1.5 * sc, k1 = R - 3.6 * sc;
    ctx.lineWidth = Math.max(1, sc);
    let k = 0;
    for (let x = hx; x >= L; x -= pitch, k++) {
      ctx.strokeStyle = k % 2 ? "rgba(0,0,0,.28)" : "rgba(255,255,255,.55)";
      ctx.beginPath(); ctx.moveTo(x, hy - k0); ctx.lineTo(x, hy - k1); ctx.moveTo(x, hy + k0); ctx.lineTo(x, hy + k1); ctx.stroke();
    }
    for (let j = 0; j <= 60; j++) {
      const a = -Math.PI / 2 + (j / 60) * Math.PI, c = Math.cos(a), s = Math.sin(a);
      ctx.strokeStyle = j % 2 ? "rgba(0,0,0,.28)" : "rgba(255,255,255,.55)";
      ctx.beginPath(); ctx.moveTo(hx + c * k0, hy + s * k0); ctx.lineTo(hx + c * k1, hy + s * k1); ctx.stroke();
    }
    win(Rw + 1.6 * sc); ctx.strokeStyle = "rgba(255,255,255,.7)"; ctx.lineWidth = .8; ctx.stroke();      // the inner step
    win(Rw + .4 * sc); ctx.strokeStyle = "#0c0b0a"; ctx.lineWidth = 2.6 * sc; ctx.stroke();              // the gasket
    win(R); ctx.strokeStyle = "#17130f"; ctx.lineWidth = 1; ctx.stroke();                                // the outer edge

    };
    const rx = pad, rw = roll;                                          // the take-up reel's box
    const paintCaps = () => {                                           // the spindle's chrome caps, over the reel
    for (const yy of [hy - R + bw / 2, hy + R - bw / 2]) {                                              // the spindle's chrome caps
      const cg = ctx.createRadialGradient(rx + rw / 2 - 2, yy - 2, 1, rx + rw / 2, yy, bw * 0.8);
      cg.addColorStop(0, "#ffffff"); cg.addColorStop(.5, "#a7adb4"); cg.addColorStop(1, "#3e434a");
      ctx.beginPath(); ctx.ellipse(rx + rw / 2, yy, rw * 0.55, bw * 0.62, 0, 0, 6.2832); ctx.fillStyle = cg; ctx.fill();
      ctx.strokeStyle = "#17130f"; ctx.lineWidth = 1; ctx.stroke();
    }
    };
    const key = [W, H, dpr, C.paper, C.ink, C.red, C.teal, S.dMax, S.pMax].join("|");
    if (key !== cacheKey) {
      const mk = (fn) => {
        const c = document.createElement("canvas");
        c.width = canvas.width; c.height = canvas.height;
        const saved = ctx;
        ctx = c.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        try { fn(); }
        catch (e) { if (!layerWarned) { layerWarned = true; console.error("recorder: a cached layer failed to paint:", e); } }   // what it drew before failing still shows
        finally { ctx = saved; }
        return c;
      };
      layerUnder = mk(paintUnder); layerOver = mk(paintOver); layerCaps = mk(paintCaps); cacheKey = key;
    }
    const blit = (c) => { ctx.save(); ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.drawImage(c, 0, 0); ctx.restore(); };
    blit(layerUnder);
    // the pen arms: from the hub to the contact line - each tip is the pen, writing on the paper
    ctx.save();
    win(Rw); ctx.closePath(); ctx.clip();
    // Qwen's two arms (decode red, prefill teal) always; the donor's two (decode purple, reading blue) each with its own pin on the donor's
    // own scale, drawn whenever the donor has a waveform: they are the donor's pens, they do not borrow Qwen's
    const arms = [["prefill", C.teal, S.pMax], ["decode", C.red, S.dMax]];
    if (S.dnRead.length) arms.unshift(["dnRead", C.donorRead, S.dnRMax]);
    if (S.dnDecode.length) arms.push(["dnDecode", C.donor, S.dnDMax]);
    for (const [key, colour, max] of arms) {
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
    ctx.restore();
    blit(layerOver);
    // ---- the take-up reel: a cylinder on a vertical spindle; the paper winds onto it, so its layers turn at (paper speed) / (radius)
    {
      const rad = rw / 2, cx = rx + rad, top = hy - Rw - 2, hgt = 2 * Rw + 4;
      ctx.save();
      ctx.shadowColor = "rgba(0,0,0,.5)"; ctx.shadowBlur = 8; ctx.shadowOffsetX = 2;
      const g1 = ctx.createLinearGradient(rx, 0, rx + rw, 0);
      g1.addColorStop(0, "#6e6150"); g1.addColorStop(.18, "#d9cfb6"); g1.addColorStop(.45, "#f7f0da"); g1.addColorStop(.75, "#cdbf9f"); g1.addColorStop(1, "#7a6c58");
      ctx.fillStyle = g1; rrect(rx, top, rw, hgt, rw * 0.45); ctx.fill();
      ctx.restore();
      ctx.save();
      rrect(rx, top, rw, hgt, rw * 0.45); ctx.clip();
      const step = Math.PI / 11, turn = ((pn / 1000) * (pps / rad)) % (2 * step * 11);        // the paper's speed over the radius: the front of the reel turns right, against the paper running left onto its far side
      for (let k = 0; k < 22; k++) {
        const th = ((k * step + turn) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI), s = Math.sin(th), c = Math.cos(th);
        if (c <= 0.02) continue;                                                            // behind the cylinder
        const x = cx + rad * 0.94 * s, mark = k % 6 === 0;                                  // a darker, wider layer now and then, so the turning reads
        ctx.strokeStyle = mark ? `rgba(60,40,16,${(0.22 + 0.3 * c).toFixed(3)})` : `rgba(60,44,20,${(0.1 + 0.26 * c).toFixed(3)})`;
        ctx.lineWidth = (mark ? 1.7 : 1) * Math.max(0.8, sc * (0.35 + 0.65 * c));
        ctx.beginPath(); ctx.moveTo(x, top + 2); ctx.lineTo(x, top + hgt - 2); ctx.stroke();
      }
      const sh = ctx.createLinearGradient(rx, 0, rx + rw, 0);                               // the cylinder's own light, over the moving layers
      sh.addColorStop(0, "rgba(20,12,4,.45)"); sh.addColorStop(.28, "rgba(255,255,255,.18)"); sh.addColorStop(.5, "rgba(255,255,255,0)"); sh.addColorStop(1, "rgba(20,12,4,.5)");
      ctx.fillStyle = sh; ctx.fillRect(rx, top, rw, hgt);
      ctx.restore();
    }
    blit(layerCaps);
  }

  // ------------------------------------------------------------------ the loop: the paper rolls, the pens settle
  let raf = 0, timer = 0, last = 0;
  function silent() { return S.pollT > 0 && performance.now() - S.pollT > 5000; }   // no readings for five seconds
  const visible = () => !document.hidden && root.offsetParent !== null && root.getBoundingClientRect().width > 0;
  // how long the picture stays the same: ~24 fps while a pen travels to a new value, else until the paper has moved one device pixel
  function wait() {
    const far = (k, max) => Math.abs(S.v[k] - S.pen[k]) > (max || 1) * 0.004;
    if (far("decode", S.dMax) || far("prefill", S.pMax)) return 41;
    return Math.min(125, Math.max(41, 1000 / (S.pps || 24)));
  }
  function frame(ts) {
    raf = 0;
    if (!visible()) return;
    const dt = Math.min(0.2, (ts - (last || ts - 41)) / 1000);
    last = ts;
    const f = 1 - Math.exp(-dt / 0.32);
    if (silent()) {
      S.v.decode = S.v.prefill = 0;                          // the server is gone or restarting: the needles fall
      // and the donor's counters forget their last speed (a restarted server has had none), without waiting for a page refresh
      if (S.dnLastRead != null || S.dnLastDecode != null) {
        S.dnLastRead = S.dnLastDecode = null;
        $("rec-dn-read").textContent = "–"; $("rec-dn-decode").textContent = "–";
      }
    }
    S.pen.dnDecode += (S.v.dnDecode - S.pen.dnDecode) * f; S.pen.dnRead += (S.v.dnRead - S.pen.dnRead) * f;
    // two pairs of pens: Qwen's (decode red, prefill teal) follow Qwen's rates, the donor's (decode purple, reading blue) follow the donor's
    // on its own scales; each pair eases on its own, and the canvas exposes every pen's value for checking
    S.pen.decode += (S.v.decode - S.pen.decode) * f; S.pen.prefill += (S.v.prefill - S.pen.prefill) * f;
    canvas.dataset.needleDecode = S.pen.decode.toFixed(2); canvas.dataset.needleDecodeMax = S.dMax;
    canvas.dataset.needlePrefill = S.pen.prefill.toFixed(2); canvas.dataset.needlePrefillMax = S.pMax;
    canvas.dataset.needleDnDecode = S.pen.dnDecode.toFixed(2); canvas.dataset.needleDnDecodeMax = S.dnDMax;
    canvas.dataset.needleDnRead = S.pen.dnRead.toFixed(2); canvas.dataset.needleDnReadMax = S.dnRMax;
    draw(Math.min(1.2, (performance.now() - S.pollT) / 1000));
    timer = setTimeout(() => { timer = 0; if (!raf) raf = requestAnimationFrame(frame); }, Math.max(0, wait() - 8));
  }
  function ensureLoop() {
    if (!visible()) return;
    if (timer) { clearTimeout(timer); timer = 0; }                           // new data: draw at the next display frame
    if (!raf) raf = requestAnimationFrame(frame);
  }
  document.addEventListener("visibilitychange", ensureLoop);
  window.addEventListener("resize", () => { if (still) draw(0); });
  new MutationObserver(ensureLoop).observe($("view-monitor") || document.body, {attributes: true, attributeFilter: ["hidden"]});
})();
