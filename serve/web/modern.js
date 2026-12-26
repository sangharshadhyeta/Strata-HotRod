import {mountArt} from "./modern-art.js";
import {mountChat} from "./modern-chat.js";
// The modern layout moves the same controls so chat, tools and model operations
// keep their original listeners, storage keys, keyboard shortcuts and auth.
import {highlight} from "./modern-code.js";
import {mountSettings} from "./modern-settings.js";
import {mountMonitor} from "./modern-monitor.js";

const root = document.documentElement;
const palettes = [
  ["chatgpt", "ChatGPT", "#0084ce"],
  ["claude", "Claude Code", "#d97757"],
  ["vscode", "VS Code", "#007acc"],
  ["onedark", "One Dark", "#61afef"],
];

function appearance() {
  const logo = document.querySelector(".st-header__brand");
  logo.innerHTML = `<svg viewBox="0 0 34 32" width="32" height="32" aria-hidden="true" fill="currentColor">
    <path d="M1 22 12 3h7L8 22z" opacity=".58"/><path d="M5 29 20 3h8L13 29z"/>
    <path d="M15 29 30 3h3l-5 12h-2l-4 7h6l-4 7z" opacity=".8"/></svg>HotRod`;
  const trigger = node("button", "st-btn st-btn--icon");
  trigger.id = "palette-button";
  trigger.setAttribute("aria-expanded", "false");
  trigger.setAttribute("aria-controls", "palette-list");
  trigger.innerHTML = `<svg class="st-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7">
    <path d="M12 3a9 9 0 1 0 0 18c3 0-1.6-5.8 3.2-5.8H17c6.8 0 4.7-12.2-5-12.2Z"/>
    <g fill="currentColor" stroke="none"><circle cx="7" cy="12" r="1.4"/><circle cx="10" cy="8" r="1.4"/><circle cx="15" cy="8.5" r="1.4"/></g></svg>`;
  const host = node("div", "palette");
  $("theme-btn").before(host);
  const list = node("div", "palette-list");
  list.id = "palette-list";
  list.hidden = true;
  host.append(trigger, list);
  const picker = node("div", "palette-grid");
  $("dark-toggle").closest(".toggle-row").after(picker);
  const close = () => { list.hidden = true; trigger.setAttribute("aria-expanded", "false"); };
  function choose(id, save) {
    if (!palettes.some(p => p[0] === id)) id = "chatgpt";
    root.dataset.palette = id;
    for (const btn of document.querySelectorAll("[data-swatch]")) {
      btn.setAttribute("aria-pressed", String(btn.dataset.swatch === id));
    }
    if (!save) return;
    try { localStorage.setItem("strata.palette", id); } catch (_) {}
    refreshPreviews();
    if (!list.hidden) { close(); trigger.focus(); }
  }
  for (const target of [list, picker]) {
    for (const [id, label, color] of palettes) {
      const btn = node("button", "swatch");
      btn.type = "button";
      btn.dataset.swatch = id;
      btn.style.setProperty("--swatch", color);
      btn.innerHTML = `<i></i>${label}${icon("check","st-icon st-icon--sm")}`;
      btn.onclick = () => choose(id, true);
      target.append(btn);
    }
  }
  choose(root.dataset.palette, false);
  trigger.onclick = () => {
    if (!list.hidden) return close();
    list.hidden = false;
    trigger.setAttribute("aria-expanded", "true");
    list.querySelector('[aria-pressed="true"]').focus();
  };
  document.addEventListener("pointerdown", e => { if (!host.contains(e.target)) close(); });
  host.addEventListener("focusout", e => { if (!host.contains(e.relatedTarget)) close(); });
  host.addEventListener("keydown", e => {
    if (e.key === "Escape") { close(); trigger.focus(); }
  });
  document.addEventListener("strata:language", () => {
    trigger.title = tr("ui.switch_color_theme", "Switch color theme");
    trigger.setAttribute("aria-label", trigger.title);
    $("ui-link").textContent = "Classic UI";
    $("ui-link").href = "?ui=classic#about";
  });
  window.addEventListener("storage", e => {
    if (e.key === "strata.palette") choose(e.newValue, false);
    if (e.key === "strata.theme" && ["dark", "light"].includes(e.newValue)) setTheme(e.newValue, false);
  });
}

function drawer() {
  const body = document.querySelector(".st-drawer__body");
  const pages = [node("div","drawer-page"),node("div","drawer-page"),body.querySelector(".drawer-group")];
  pages[0].append(...body.querySelectorAll(":scope > .st-field"));
  pages[1].append(...body.querySelectorAll(":scope > .toggle-row"));
  const buttons = node("div","segments");
  function select(index) {
    pages.forEach((p,i) => {
      p.hidden = i !== index;
      buttons.children[i].setAttribute("aria-pressed", String(i === index));
    });
    body.scrollTop = 0;
  }
  for (let i = 0; i < pages.length; i++) {
    const button = node("button");
    button.onclick = () => select(i);
    buttons.append(button);
  }
  body.before(buttons);
  body.after(body.querySelector(".drawer-actions"));
  body.append(...pages);
  select(0);
  document.addEventListener("strata:language", () => {
    const titles = [tr("modern.sampling", "Sampling"),tr("modern.behavior", "Behavior"),tr("sidebar.title","Chats")];
    titles.forEach((text,i) => { buttons.children[i].textContent = text; });
  });
  const panel = $("drawer");
  panel.setAttribute("role","dialog");
  panel.setAttribute("aria-modal","true");
  panel.inert = true;
  document.addEventListener("strata:drawer", ({detail: open}) => {
    panel.inert = !open;
    document.querySelector(".workspace").inert = open;
    document.querySelector("main").inert = open;
    document.querySelector(".st-header").inert = open;
    (open ? $("drawer-close") : $("sampling-btn")).focus({preventScroll:true});
  });
}

export function mount() {
  window.StrataHighlight = highlight;
  appearance();
  mountChat();
  mountArt();
  drawer();
  mountMonitor();
  window.StrataSettings = mountSettings();
}
