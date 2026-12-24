// Pick a skin before paint. Only an explicit UI selection changes the preference.
(() => {
  const root = document.documentElement;
  const requested = new URLSearchParams(location.search).get("ui");
  const valid = value => value === "classic" || value === "modern";
  let ui = document.currentScript.hasAttribute("data-modern-default") ? "modern" : "classic";
  let palette = "chatgpt";
  try {
    const saved = localStorage.getItem("strata.ui");
    if (valid(saved)) ui = saved;
    palette = localStorage.getItem("strata.palette") || palette;
    if ((valid(requested) ? requested : ui) === "modern" && localStorage.getItem("strata.reduceMotion") === "true")
      root.setAttribute("data-still","");
    if (valid(requested)) localStorage.setItem("strata.ui", requested);
  } catch (_) { /* A query override also works without storage. */ }
  root.dataset.ui = valid(requested) ? requested : ui;
  const modern = root.dataset.ui === "modern";
  const monitor = document.currentScript.hasAttribute("data-monitor");
  if (modern) root.dataset.palette = palette;
  if (monitor && !modern) return;
  const style = document.createElement("link");
  style.rel = "stylesheet";
  style.href = new URL(modern ? "modern.css" : "hotrod.css", document.currentScript.src).href;
  document.head.append(style);
})();
