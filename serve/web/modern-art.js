// A tubular trefoil. Project a dense sweep of spheres onto a small depth buffer
// once, then shade the exposed surface on palette changes. No WebGL context or
// per-frame geometry work beside the inference engine.
export function sculpture(size) {
  const z = new Float32Array(size * size).fill(-Infinity);
  const surface = new Float32Array(size * size * 4);
  const unit = size / 7.45;
  const {sin, cos, sqrt} = Math;
  const count = size * 4;
  for (let k = 0; k < count; k++) {
    const t = k * 2 * Math.PI / count;
    const a = sin(t) + 2*sin(2*t), b = cos(t) - 2*cos(2*t);
    const c = -1.14*sin(3*t);
    const cx = size/2 + unit*(a*.96 - b*.28 + .24);
    const cy = size/2 + unit*(.28*a + .96*b + .25);
    const r = unit*(.715+.06*sin(3*t+.6));
    const cz = unit*c;
    for (let y = Math.max(0,Math.ceil(cy-r)); y <= Math.min(size-1,cy+r); y++) {
      const bound = r*r - (y-cy)**2;
      const extent = sqrt(bound);
      for (let x = Math.max(0,Math.ceil(cx-extent)); x <= Math.min(size-1,cx+extent); x++) {
        const i = y*size+x;
        const dz = sqrt(Math.max(0,bound-(x-cx)**2));
        if (cz+dz <= z[i]) continue;
        z[i] = cz+dz;
        surface[i*4] = (x-cx)/r;
        surface[i*4+1] = (y-cy)/r;
        surface[i*4+2] = dz/r;
        surface[i*4+3] = c;
      }
    }
  }
  return surface;
}

// Long studio lights, a narrow rim and a colored reflection along the bend.
export function shade(surface, pixels, colors) {
  const {max, min, abs, sin, exp} = Math;
  for (let i=0; i<surface.length; i+=4) {
    const x=surface[i], y=surface[i+1], z=surface[i+2], h=surface[i+3];
    if (!z) continue;
    const tilt = .72*x + .69*y;
    const band = .82*y - .56*x + .24*sin(4*tilt+h);
    const u = min(1,max(0,.52+.4*h+.38*tilt));
    const shadow = .66+.29*h;
    const rim = (1-z)**3;
    const energy = (.12+.82*(.5-.5*band)**2+.68*exp(-15*(band-.64)**2)
      +.15*exp(-55*(tilt+.5)**2))*shadow + .48*rim;
    const gloss = (.72*exp(-55*(band+.54)**2)+.55*exp(-340*(band-.74)**2)
      + .42*exp(-110*(tilt+.69)**2)+.47*rim) * (.8+.2*h);
    for (let j=0; j<3; j++) {
      const base = (1-u)*colors[0][j]+u*colors[1][j];
      const edge = (1-abs(2*u-1))*colors[2][j];
      pixels[i+j] = 7 + base*energy + edge*.27 + (260-.36*base)*gloss;
    }
    pixels[i+3] = 255;
  }
}

const finishes = {
  chatgpt:[[35,102,255],[68,255,213],[56,154,250]],
  claude:[[227,62,86],[255,204,114],[249,106,65]],
  vscode:[[78,69,255],[68,227,255],[74,115,255]],
  onedark:[[169,62,245],[74,185,255],[189,90,225]]
};

export function mountArt() {
  const root = document.documentElement;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const motion = node("div","toggle-row");
  motion.innerHTML = '<span id="reduce-label" data-i18n="modern.reduceMotion">Reduce motion</span>' +
    '<button class="st-toggle" role="switch" aria-labelledby="reduce-label" type="button"></button>';
  document.querySelector(".palette-grid").after(motion);
  const control = motion.querySelector("button");
  const stage = node("div","sculpture");
  stage.setAttribute("aria-hidden","true");
  const object = node("canvas");
  const size = 340;
  object.width = object.height = size;
  stage.append(object);
  $("chat-empty").prepend(stage);
  const ctx = object.getContext("2d");
  if (!ctx) stage.hidden = true;
  const image = ctx?.createImageData(size,size);
  let geometry, finish;
  function paint() {
    const id = root.dataset.palette;
    if (!ctx || finish === id || !stage.offsetWidth) return;
    geometry ||= sculpture(size);
    shade(geometry,image.data,finishes[id] || finishes.chatgpt);
    ctx.putImageData(image,0,0);
    finish = id;
  }
  new ResizeObserver(paint).observe(stage);
  new MutationObserver(paint).observe(root,{attributes:true,attributeFilter:["data-palette"]});
  function syncMotion() {
    const off = reduced.matches || store.get("reduceMotion",false);
    root.toggleAttribute("data-still",off);
    control.disabled = reduced.matches;
    control.setAttribute("aria-checked",String(off));
    if (off) stage.style.transform = "";
  }
  control.onclick = () => {
    store.set("reduceMotion",!root.hasAttribute("data-still"));
    syncMotion();
  };
  syncMotion();
  reduced.addEventListener("change",syncMotion);
  // Only draw the four miniature samples on the first visit to Appearance.
  const cards = document.querySelector(".palette-grid");
  const thumbnails = new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) return;
    thumbnails.disconnect();
    const mini = sculpture(110);
    for (const card of cards.children) {
      const canvas = node("canvas");
      canvas.width = canvas.height = 110;
      const brush = canvas.getContext("2d");
      if (!brush) continue;
      const output = brush.createImageData(110,110);
      shade(mini,output.data,finishes[card.dataset.swatch]);
      brush.putImageData(output,0,0);
      card.querySelector("i").append(canvas);
    }
  });
  thumbnails.observe(cards);
  const view = $("view-chat");
  let next = 0;
  view.addEventListener("pointermove", e => {
    if (next || root.hasAttribute("data-still") || $("chat-empty").hidden || e.pointerType !== "mouse") return;
    next = requestAnimationFrame(() => {
      next = 0;
      const r = view.getBoundingClientRect();
      if (!r.width || !r.height) return;
      const dx = (e.clientX-r.left)/r.width-.5, dy = (e.clientY-r.top)/r.height-.5;
      stage.style.transform = `perspective(580px) rotateY(${dx*32}deg) rotateX(${-dy*28}deg)`;
    });
  });
  view.addEventListener("pointerleave", () => { stage.style.transform = ""; });

  // Translucent strands behind the sculpture, fading to the edges of the view.
  const flow = node("div","light-field");
  flow.setAttribute("aria-hidden","true");
  const strands = Array.from({length:24},(_,i) => {
    const a = i/23;
    return `<path d="M-50 ${220+a*65} C180 ${30+a*52} 270 ${320-a*195} 510 ${186-a*12}
      S790 ${40+a*242} 970 ${132+a*46} S1150 ${270-a*70} 1290 112"/>`;
  }).join("");
  flow.innerHTML = `<svg viewBox="0 0 1240 360" preserveAspectRatio="none" fill="none" stroke-width=".85">
    <defs><linearGradient id="spectrum">
      <stop stop-color="var(--glow)" stop-opacity="0"/>
      <stop offset=".18" stop-color="var(--glow)" stop-opacity=".55"/>
      <stop offset=".44" stop-color="var(--shine)" stop-opacity=".12"/>
      <stop offset=".59" stop-color="var(--shine)" stop-opacity=".15"/>
      <stop offset=".83" stop-color="var(--shine)" stop-opacity=".5"/>
      <stop offset="1" stop-color="var(--glow)" stop-opacity="0"/>
    </linearGradient></defs>
    <g stroke="url(#spectrum)">${strands}</g></svg>`;
  view.prepend(flow);
}
