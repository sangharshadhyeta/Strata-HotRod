// Histories are one-second samples ending at the right edge. Do not invent
// missing samples at startup or turn unavailable telemetry into zeroes.
export function points(history, seconds) {
  const values = (history || []).slice(-seconds);
  return values.map((value, i) => ({
    age: values.length - 1 - i, value: Number.isFinite(value) ? value : null
  }));
}

export function ceiling(max) {
  const base = 10 ** Math.floor(Math.log10(Math.max(1, max)));
  // fine steps: a peak of 1800 keeps a 1800 axis instead of being rounded to 2000, so
  // the top gridline and the live readout tell the same number.
  return [1, 1.2, 1.5, 1.8, 2, 2.5, 3, 4, 5, 6, 8, 10].find(n => n * base >= max) * base;
}

// The means come from the timeline itself, not the engine's own mean fields: the
// running mean of the samples that carried signal (zero means idle, not a speed),
// so the dashed line and the avg readouts always agree with what the chart draws.
function runningMean(values) {
  let sum = 0, n = 0;
  return (values || []).map(v => {
    if (Number.isFinite(v) && v > 0) { sum += v; n++; }
    return n ? sum / n : null;
  });
}

// The instant read-speed samples; an engine that reports none falls back to its mean.
function prefillSeries(h) {
  const now = h.prefill_tok_s_now || [];
  return now.some(v => Number.isFinite(v) && v > 0) ? now : (h.prefill_tok_s_mean || []);
}

// A cubic per pair of samples with horizontal handles: the shape of a burst
// stays, and nothing overshoots between two readings.
function smooth(pts) {
  if (!pts.length) return "";
  let d = `M${pts[0].x},${pts[0].y}`;
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1], b = pts[i], mid = ((a.x + b.x) / 2).toFixed(2);
    d += `C${mid},${a.y} ${mid},${b.y} ${b.x},${b.y}`;
  }
  return d;
}

// Render each uninterrupted run separately. An absent sample must not
// paint a false drop to zero. Reuse unchanged paths across metrics polls.
export function sparkPaths(values, limit) {
  const data = (values || []).slice(-60);
  const max = Math.max(1, limit || 0, ...data.filter(Number.isFinite));
  let line = "", area = "", run = [];
  const flush = () => {
    if (run.length > 1) {
      const d = smooth(run);
      line += d;
      area += `${d}L${run.at(-1).x},32L${run[0].x},32Z`;
    }
    run = [];
  };
  data.forEach((value, i) => {
    if (!Number.isFinite(value)) return flush();
    run.push({x: +(i / Math.max(data.length - 1, 1) * 100).toFixed(2),
              y: +(30 - value / max * 26).toFixed(2)});
  });
  flush();
  return {line, area};
}

// The card sparkline: a smooth line over a fade of the card's own colour, so
// a flat reading reads as a calm band and a burst keeps its edges.
function drawSpark(svg, values, max) {
  if (svg.id === "sp-speed" || svg.id === "sp-prefill") return;
  if (!svg.querySelector("linearGradient")) {
    svg.insertAdjacentHTML("afterbegin",
      `<defs><linearGradient id="sg-${svg.id}" x1="0" y1="0" x2="0" y2="1">` +
      `<stop offset="0" stop-color="currentColor" stop-opacity=".28"/>` +
      `<stop offset="1" stop-color="currentColor" stop-opacity="0"/></linearGradient></defs>` +
      // The main chart's habit, small: quiet gridlines and a baseline, so the
      // sparkline reads as a timeline and not a floating scribble.
      `<g class="spark-grid" aria-hidden="true">` +
      `<line x1="0" y1="10" x2="100" y2="10"/><line x1="0" y1="20" x2="100" y2="20"/>` +
      `<line class="spark-grid__axis" x1="0" y1="31" x2="100" y2="31"/></g>`);
    const area = svg.querySelector(".area");
    area.setAttribute("fill", `url(#sg-${svg.id})`);
    area.removeAttribute("opacity");
  }
  const {line, area} = sparkPaths(values, max);
  if (svg._line === line) return;
  svg._line = line;
  svg.querySelector(".line").setAttribute("d", line);
  svg.querySelector(".area").setAttribute("d", area);
}

// The chart's clock: five or six ticks at a round step, in seconds under a
// minute and in minutes above it.
const STEPS = [5, 10, 15, 30, 60, 120, 300, 600, 900, 1800];
function ticks(seconds) {
  const step = STEPS.find((s) => seconds / s <= 6) || 1800;
  const out = [];
  for (let t = 0; t <= seconds; t += step) out.push(t);
  return out;
}
const agoLabel = (s) => s === 0 ? "0s" : s >= 60 && s % 60 === 0 ? `−${s / 60}m` : `−${s}s`;

// The four rates the chart draws: the live rate and the request mean, for the
// output (decode) and for the input (prefill). The means are dashed.
const SERIES = [
  ["decode", "tok_s", "ui.decode", "Decode"],
  ["decode_avg", "tok_s_mean", "ui.decode_avg", "Decode avg"],
  ["prefill", "prefill_tok_s_now", "ui.prefill", "Prefill"],
  ["prefill_avg", "prefill_tok_s_mean", "ui.prefill_avg", "Prefill avg"],
];

export function mountMonitor() {
  window.StrataSpark = drawSpark;
  const container = document.querySelector(".monitor");
  const heading = node("div", "monitor-title");
  heading.innerHTML = `<h1 data-i18n="tab.monitor">Monitor</h1><span id="monitor-model" dir="ltr"></span>`;
  container.prepend(heading);
  const state = document.querySelector(".state-card");
  heading.append(state);
  const root = $("recorder");
  const group = node("div","monitor-top");
  root.before(group);
  group.append(root, document.querySelector(".ctx-card"));
  const speed = document.querySelector('[data-m="speed"]');
  const speeds = speed.querySelector(".speed-values");
  speed.hidden = true;
  // The page builds the two live readouts (decode, prefill); the request means
  // join between and after them, so the card shows output and input side by
  // side, each live and averaged, in the order the chart draws them.
  const avgBox = (key) => {
    const box = node("div");
    box.innerHTML = `<span class="st-metric__value" id="mv-${key}-avg">–</span>` +
      `<span class="st-metric__sub" id="ms-${key}-avg"></span>`;
    return box;
  };
  speeds.children[0].after(avgBox("speed"));
  speeds.append(avgBox("prefill"));
  root.innerHTML = `<div class="req-head"><span class="card-title"><span data-i18n="ui.throughput">Throughput</span> <small class="muted" dir="ltr">· tok/s</small></span>
    <div class="segments ranges" dir="ltr">${[[60, "1m"], [300, "5m"], [600, "10m"], [1800, "30m"], [3600, "60m"]]
      .map(([n, t]) => `<button aria-pressed="${n === 60}" data-seconds="${n}">${t}</button>`).join("")}</div></div>
    <div class="plot" dir="ltr"><canvas role="img" tabindex="0"></canvas><div class="plot-tip" hidden></div></div>
    <span class="small muted" id="rollback" hidden data-i18n="ui.redoing_after_a_rewind">redoing after a rewind</span>`;
  root.firstElementChild.after(speeds);
  const series = [...speeds.children].map((readout, i) => {
    const [kind, , labelKey, label] = SERIES[i];
    const button = node("button","series");
    button.dataset.series = kind;
    readout.before(button);
    button.append(readout);
    button.setAttribute("aria-pressed","true");
    button.title = tr(labelKey, label);
    button.onclick = () => {
      if (button.getAttribute("aria-pressed") === "true" && series.filter(s => s.visible()).length === 1) return;
      button.setAttribute("aria-pressed", String(button.getAttribute("aria-pressed") !== "true"));
      redraw();
    };
    return {button, kind, series: labelKey, label, visible: () => button.getAttribute("aria-pressed") === "true", data: []};
  });
  const labelOf = (s) => tr(s.series, s.label);
  const canvas = root.querySelector("canvas");
  const empty = node("span","plot-empty");
  empty.dataset.i18n = "ui.waiting_for_a_request";
  empty.hidden = true;
  canvas.after(empty);
  const gauge = document.querySelector(".ctx-gauge svg");
  gauge.insertAdjacentHTML("afterbegin",`<defs><linearGradient id="capacity" x2="1" y2="1">
    <stop stop-color="var(--glow)"/><stop offset="1" stop-color="var(--shine)"/>
    </linearGradient></defs>`);
  const ctx = canvas.getContext("2d");
  const tip = root.querySelector(".plot-tip");
  let seconds = 60, age = null, frame = 0, detail, startX, width;

  function redraw() {
    if (!frame && !$("view-monitor").hidden) frame = requestAnimationFrame(draw);
  }
  function draw() {
    frame = 0;
    if (!detail || !canvas.clientWidth) return;
    const {h, live, last} = detail;
    const w = canvas.clientWidth, height = canvas.clientHeight, dpr = window.devicePixelRatio || 1;
    if (canvas.width !== Math.round(w*dpr) || canvas.height !== Math.round(height*dpr)) {
      canvas.width = Math.round(w*dpr);
      canvas.height = Math.round(height*dpr);
    }
    ctx.setTransform(dpr,0,0,dpr,0,0);
    ctx.clearRect(0,0,w,height);
    const css = getComputedStyle(root);
    const token = name => css.getPropertyValue(name).trim();
    const muted = token("--st-ink-muted");
    // The prefill line carries gaps where nothing was read: a zero is "not reading",
    // not a speed, so the flat zero baseline no longer hides the bursts' shape.
    const source = {decode: h.tok_s, decode_avg: runningMean(h.tok_s),
                    prefill: prefillSeries(h).map(v => (Number.isFinite(v) && v > 0 ? v : null)),
                    prefill_avg: runningMean(prefillSeries(h))};
    for (const s of series) s.data = points(source[s.kind], seconds);
    const active = series.filter(s => s.visible());
    empty.hidden = detail.live.state !== "idle" || !!detail.last ||
      series.some(s => s.data.some(p => p.value > 0));
    // Two scales in one plot, so neither phase flattens: the output (decode) lines read
    // their own scale on the left axis, the input (prefill) lines theirs on the right.
    const of = (s) => s.kind.startsWith("decode") ? maxOut : maxIn;
    const maxOut = ceiling(Math.max(4, ...series.filter(s => s.kind.startsWith("decode")).flatMap(s => s.data.map(p => p.value ?? 0))));
    const maxIn = ceiling(Math.max(4, ...series.filter(s => s.kind.startsWith("prefill")).flatMap(s => s.data.map(p => p.value ?? 0))));
    const bottom = height-26, top = 12;
    startX = 44;
    width = w-startX-40;
    const x = t => startX + width*(1-t/(seconds-1));
    const y = (v, m) => bottom - (bottom-top)*v/m;
    const lab = (v) => (v >= 1000 ? `${+(v/1000).toFixed(2)}k` : String(+v.toFixed(2)));
    ctx.fillStyle = muted;
    ctx.font = "11px system-ui";
    ctx.textAlign = "right";
    ctx.setLineDash([3,4]);
    ctx.strokeStyle = token("--st-line");
    ctx.lineWidth = 1;
    for (let i=0; i<=4; i++) {
      const yy = bottom - (bottom-top)*i/4;
      // exact tick values: with a 1800 axis the middle gridline is 1350, and rounding
      // it to "1.4k" would not match the top line's 1.8k
      ctx.fillText(lab(i*maxOut/4), startX-9, yy+4);
      ctx.textAlign = "left";
      ctx.fillText(lab(i*maxIn/4), startX+width+8, yy+4);
      ctx.textAlign = "right";
      ctx.beginPath(); ctx.moveTo(startX,yy); ctx.lineTo(x(0),yy); ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.textAlign = "center";
    for (const t of ticks(seconds)) ctx.fillText(t ? agoLabel(t) : "0s", x(t), height-4);
    const rb = points(h.rb, seconds).filter(p => p.value > 0);
    $("rollback").hidden = !rb.length;
    ctx.fillStyle = token("--st-warn");
    rb.forEach(p => ctx.fillRect(x(p.age)-1, top, 2, bottom-top));
    for (const s of active) {
      const color = getComputedStyle(s.button).color;
      const dashed = s.kind.endsWith("_avg");
      const m = of(s);
      const gradient = ctx.createLinearGradient(0,top,0,bottom);
      gradient.addColorStop(0,color); gradient.addColorStop(1,"transparent");
      let segment = [];
      function trace() {
        if (!segment.length) return;
        ctx.beginPath();
        segment.forEach((p,i) => {
          if (!i) ctx.moveTo(x(p.age), y(p.value));
          else {
            // Horizontal tangents prevent overshoot and keep every sampled point.
            const prev = segment[i-1];
            const mid = (x(prev.age)+x(p.age))/2;
            ctx.bezierCurveTo(mid,y(prev.value,m),mid,y(p.value,m),x(p.age),y(p.value,m));
          }
        });
        ctx.setLineDash(dashed ? [5,5] : []);
        ctx.strokeStyle = color;
        ctx.lineWidth = dashed ? 1.8 : 2.4;
        ctx.lineJoin = "round";
        ctx.stroke();
        ctx.setLineDash([]);
        if (!dashed) {
          const end = segment.at(-1);
          ctx.lineTo(x(end.age),bottom);
          ctx.lineTo(x(segment[0].age),bottom);
          ctx.fillStyle = gradient;
          ctx.globalAlpha = .22;
          ctx.fill();
          ctx.globalAlpha = 1;
          ctx.fillStyle = color;
          ctx.globalAlpha = .16;
          ctx.beginPath(); ctx.arc(x(end.age),y(end.value,m),8,0,Math.PI*2); ctx.fill();
          ctx.globalAlpha = 1;
          ctx.beginPath(); ctx.arc(x(end.age),y(end.value,m),3.5,0,Math.PI*2); ctx.fill();
        }
        segment = [];
      }
      for (const p of s.data) {
        if (p.value == null) trace();
        else segment.push(p);
      }
      trace();
      // the number at the head of each live line: the readout and the line tell one value
      if (!dashed) {
        const end = [...s.data].reverse().find(p => p.value != null);
        if (end) {
          ctx.font = "600 11px system-ui";
          ctx.textAlign = "right";
          ctx.fillStyle = color;
          ctx.fillText(ratefmt(end.value), Math.min(x(end.age) - 7, w - 6), Math.max(top + 10, y(end.value, m) - 9));
        }
      }
    }
    tip.hidden = age == null;
    if (age != null) {
      ctx.fillStyle = muted;
      ctx.fillRect(x(age),top,1,bottom-top);
      const values = active.map(s => {
        const sample = s.data.at(-1-age);
        return labelOf(s) + "  " + fmt(sample?.value,1) + " tok/s";
      });
      tip.textContent = ["−"+agoLabel(age).slice(1), ...values].join("\n");
      tip.style.left = Math.max(0,Math.min(w-tip.offsetWidth,x(age)+10)) + "px";
    }
    canvas.setAttribute("aria-label", tr("ui.throughput","Throughput") + " · " + seconds + "s · " +
      active.map(labelOf).join(" / "));
  }
  canvas.onpointermove = e => {
    if (!width) return;
    age = Math.round((seconds-1)*Math.max(0, Math.min(1,1-(e.offsetX-startX)/width)));
    redraw();
  };
  canvas.onpointerleave = canvas.onblur = () => { age = null; redraw(); };
  canvas.onkeydown = e => {
    if (e.key === "Escape") age = null;
    else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      age = Math.max(0,Math.min(seconds-1,(age ?? 0)+(e.key==="ArrowLeft" ? 1 : -1)));
      e.preventDefault();
    } else return;
    redraw();
  };
  for (const b of root.querySelectorAll("[data-seconds]")) b.onclick = () => {
    seconds = Number(b.dataset.seconds);
    age = null;
    for (const other of b.parentNode.children) other.setAttribute("aria-pressed",String(other === b));
    redraw();
  };
  new ResizeObserver(redraw).observe(canvas);
  new MutationObserver(redraw).observe(document.documentElement,{attributes:true,attributeFilter:["data-theme","data-palette"]});

  // Keep the original per-card graph/dial choice. The modern dial is a ring
  // beside the reading, scaled to hardware limits or the visible peak.
  const cards = METRICS.slice(1).map(m => {
    const card = document.querySelector(`.metric-card[data-m="${m.key}"]`);
    const button = card.querySelector(".mview");
    card.querySelector(".gauge").remove();
    const meter = node("div","meter");
    meter.setAttribute("aria-hidden","true");
    meter.innerHTML = `<svg viewBox="0 0 44 44"><circle class="meter-track" cx="22" cy="22" r="16"/>` +
      `<circle class="meter-fill" cx="22" cy="22" r="16" pathLength="100"/></svg>`;
    card.firstElementChild.append(meter);
    function mode(dial) {
      card.classList.toggle("is-dial",dial);
      card.classList.toggle("is-graph",!dial);
      const label = dial ? tr("ui.show_as_a_graph","Show as a graph") : tr("ui.show_as_a_dial","Show as a dial");
      button.title = label;
      button.setAttribute("aria-label",label);
    }
    mode(mview[m.key] === "dial");
    button.onclick = () => {
      const dial = !card.classList.contains("is-dial");
      mode(dial);
      mview[m.key] = dial ? "dial" : "graph";
      try { localStorage.setItem("strata.metricView", JSON.stringify(mview)); } catch (_) {}
      if (lastMetrics) render(lastMetrics);
    };
    return {m,meter,fill:meter.querySelector(".meter-fill")};
  });
  const ram = node("div","st-card metric-card is-graph");
  ram.dataset.m = "ram";
  ram.innerHTML = `<div class="st-metric"><span class="st-metric__label">${icon("memory","st-icon st-icon--sm")}<span data-i18n="ui.system_ram">System RAM</span></span>
    <span class="st-metric__value" id="mv-ram"></span><span class="st-metric__sub" id="ms-ram"></span>
    <svg class="st-metric__spark" id="sp-ram" viewBox="0 0 100 32" preserveAspectRatio="none"><path class="area" fill="currentColor" opacity=".12"/><path class="line" stroke="currentColor" fill="none" stroke-width="1.6" vector-effect="non-scaling-stroke"/></svg></div>`;
  $("metrics").append(ram);
  document.addEventListener("strata:metrics", e => {
    if ($("view-monitor").hidden) return;
    detail = e.detail;
    const {eng,hw,h,live,last} = detail;
    const model = [eng.model,eng.version && "v"+eng.version].filter(Boolean).join(" · ");
    if ($("monitor-model").textContent !== model) $("monitor-model").textContent = model;
    const limits = {temp:100,gpu:100,cpu:100,power:hw.gpu_power_limit,vram:hw.gpu_mem_total};
    for (const {m,meter,fill} of cards) {
      const v = hw[m.series];
      const max = limits[m.key] || Math.max(1,v||0,...(h[m.series] || []));
      fill.style.strokeDasharray = `${(Math.max(0,Math.min(1,(v || 0)/max))*100).toFixed(2)} 100`;
      meter.title = m.key === "vram" ? gb(v) + " / " + gb(max) + " GB" : fmt(v,1) + " / " + fmt(max,1);
      meter.hidden = v == null;
    }
    setMetric("ram",hw.ram_used == null ? null : gb(hw.ram_used),hw.ram_total ? "/ "+gb(hw.ram_total,0)+" GB" : "GB",
      hw.ram_total && hw.ram_used != null ? fmt(100*hw.ram_used/hw.ram_total,1)+"%" : "");
    // the averages are the timeline's own: the running mean's last value is the mean
    // of every sample the chart has, the same numbers the dashed lines end at
    const avgDecode = runningMean(h.tok_s).at(-1) ?? null;
    const avgPrefill = runningMean(prefillSeries(h)).at(-1) ?? null;
    setMetric("speed-avg", avgDecode == null ? null : ratefmt(avgDecode), "t/s", tr("ui.decode_avg", "Decode avg"));
    setMetric("prefill-avg", avgPrefill == null ? null : ratefmt(avgPrefill), "t/s", tr("ui.prefill_avg", "Prefill avg"));
    spark("sp-ram",h.ram_used,hw.ram_total);
    redraw();
  });
  document.addEventListener("strata:language", () => {
    for (const s of series) s.button.title = labelOf(s);
  });
}