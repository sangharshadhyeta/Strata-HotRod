// The workspace reuses the app's controls, so only one copy of chat state exists.
const glyph = paths => `<svg class="st-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor"
  stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths}</svg>`;

function rail() {
  const header = document.querySelector(".st-header");
  const side = node("aside","workspace");
  const top = node("div","workspace-head");
  const nav = header.querySelector(".st-tabs");
  nav.setAttribute("aria-orientation","vertical");
  const title = node("span","view-title");
  title.dir = "auto";
  const toggle = $("sidebar-toggle");
  toggle.innerHTML = glyph('<rect x="3" y="4" width="18" height="16" rx="4"/><path d="M10 4v16"/>');
  const opener = node("button","st-btn st-btn--icon open-rail");
  opener.innerHTML = toggle.innerHTML;
  opener.onclick = () => { setSidebar(true,true); toggle.focus(); };
  const backdrop = node("div","rail-backdrop");
  const narrow = matchMedia("(max-width: 760px)");
  function dismiss() {
    if (narrow.matches && sidebarOpen) setSidebar(false,false);
  }
  backdrop.onclick = dismiss;
  narrow.addEventListener("change", () => setSidebar(!narrow.matches && store.get("sidebar",true),false));
  nav.addEventListener("keydown", e => {
    const buttons = [...nav.querySelectorAll(".st-tab:not([hidden])")];
    const index = buttons.indexOf(e.target);
    if (index < 0) return;
    const offsets = {ArrowUp:index-1, ArrowDown:index+1, Home:0, End:buttons.length-1};
    if (!Object.hasOwn(offsets,e.key)) return;
    e.preventDefault();
    buttons[(offsets[e.key]+buttons.length)%buttons.length].focus();
  });
  const search = node("button","st-btn st-btn--icon chat-find");
  search.innerHTML = glyph('<circle cx="10.5" cy="10.5" r="7.5"/><path d="m16 16 5 5"/>');
  search.setAttribute("aria-expanded","false");
  search.setAttribute("aria-controls","sidebar-search");
  const field = $("sidebar-search");
  field.hidden = true;
  search.onclick = () => {
    field.hidden = !field.hidden;
    search.setAttribute("aria-expanded",String(!field.hidden));
    if (!field.hidden) field.focus();
    else {
      field.value = "";
      field.dispatchEvent(new Event("input"));
      search.focus();
    }
  };
  document.addEventListener("keydown", e => {
    if (e.key !== "Escape" || !sidebarOpen || document.querySelector("dialog[open],:popover-open") ||
        $("drawer").dataset.open === "true" || e.target.closest(".chat-item__input")) return;
    if (!field.hidden && side.contains(e.target)) search.click();
    else if (narrow.matches) { dismiss(); opener.focus(); }
  });
  const listSetup = node("button","list-setup");
  listSetup.innerHTML = icon("layers","st-icon") + '<span data-i18n="drawer.list">Saved chats list</span>' + icon("chevron","st-icon st-icon--sm");
  listSetup.onclick = () => {
    showTab("chat");
    dismiss();
    openDrawer(true);
    document.querySelector(".st-drawer .segments").lastElementChild.click();
  };
  for (const id of ["new-btn","sidebar-new"]) {
    const button = $(id);
    button.className = "new-chat";
    button.insertAdjacentHTML("beforeend",'<span data-i18n="chat.new">New chat</span>');
    button.addEventListener("click", () => { showTab("chat"); dismiss(); });
  }
  nav.addEventListener("click", e => { if (e.target.closest(".st-tab")) dismiss(); });
  $("sidebar-list").addEventListener("click", e => {
    if (e.target.closest("[data-open-chat]")) { showTab("chat"); dismiss(); }
  });
  const footer = node("div","workspace-foot");
  const model = node("div","rail-model");
  model.dir = "auto";
  const stats = node("button","rail-stats");
  stats.dir = "ltr";
  // VRAM, the live output rate and the live input rate: the second row of the pair
  // grid carries the input one, so a long rate never squeezes the row.
  stats.innerHTML = icon("gpu","st-icon st-icon--sm") + "<span></span>" + icon("gauge","st-icon st-icon--sm") + "<span></span>" +
    icon("download","st-icon st-icon--sm") + "<span></span>";
  stats.onclick = () => $("tab-btn-monitor").click();
  footer.append(model,stats,$("pill"),$("unload-btn"));
  // The theme and palette buttons live beside the brand, not in the page header.
  top.append(header.querySelector(".st-header__brand"));
  top.append($("theme-btn"), document.querySelector(".palette"), search, toggle);
  side.append(top,$("new-btn"),$("sidebar-new"),nav,listSetup,$("sidebar"),footer);
  header.before(side,backdrop);
  header.prepend(opener,title);
  header.append($("export-btn"),$("sampling-btn"));
  $("sampling-btn").className = "st-btn st-btn--icon";
  $("sampling-btn").querySelector("svg").classList.remove("st-icon--sm");

  function updateTitle() {
    const current = document.querySelector(".st-tab[aria-selected=true]");
    // with the saved-chats list off there is no chat record: the single chat's name lives in the store
    const label = current === $("tab-btn-chat") ? H.chatTitle(chat || {messages, title: store.get("chatName", "")}, untitled()) : current.textContent.trim();
    if (title.textContent !== label) title.textContent = title.title = label;
  }
  const changes = new MutationObserver(updateTitle);
  changes.observe(nav,{subtree:true,attributes:true,attributeFilter:["aria-selected"],childList:true});
  changes.observe($("chat"),{childList:true});
  changes.observe($("sidebar-list"),{childList:true});
  document.addEventListener("strata:title", updateTitle);   // auto-naming posts the model's name when it arrives
  document.addEventListener("strata:language", () => {
    opener.title = tr("sidebar.expand","Open the chat list");
    search.title = tr("sidebar.search","Search chats");
    stats.title = tr("tab.monitor","Monitor");
    for (const btn of [opener,search,stats]) btn.setAttribute("aria-label",btn.title);
    updateTitle();
  });
  document.addEventListener("strata:metrics", ({detail:{hw,live,last,eng}}) => {
    $("pill").toggleAttribute("data-offline",live.state === "unloaded");
    const rate = live.state === "generating" ? live.tok_s : last?.decode_tok_s;
    // the input (prefill) rate, live like the output one: the instant read speed while
    // reading, the request's mean while generating, the last request's rate when idle.
    const prefill = live.state === "reading" ? (hw.prefill_tok_s_now || live.prefill_tok_s_mean)
      : live.state !== "idle" ? live.prefill_tok_s_mean
      : last && last.prompt_ms > 0 ? Math.max(0, last.prompt_tokens - (last.reused || 0)) / (last.prompt_ms / 1000) : null;
    const values = [hw.gpu_mem_used == null ? "–" : gb(hw.gpu_mem_used) + " GB",
      rate == null ? "–" : fmt(rate,1) + " tok/s",
      prefill == null ? "–" : kfmt(prefill) + " tok/s"];
    stats.querySelectorAll("span").forEach((el,i) => {
      if (el.textContent !== values[i]) el.textContent = values[i];
    });
    const name = eng.model || health.model;
    if (model.textContent !== name) model.textContent = model.title = name;
  });
  const syncRail = () => {
    const modal = narrow.matches && sidebarOpen;
    header.inert = document.querySelector("main").inert = modal || $("drawer").dataset.open === "true";
    if (!sidebarOpen && side.contains(document.activeElement)) opener.focus();
  };
  new MutationObserver(syncRail).observe($("sidebar"),{attributes:true,attributeFilter:["data-open"]});
}

// Top-layer popovers escape the empty state's scroll container and the mobile keyboard.
function popover(anchor, box, alignRight) {
  box.setAttribute("popover","auto");
  anchor.type = "button";
  anchor.setAttribute("popovertarget",box.id);
  anchor.after(box);
  function position(w, h) {
    const rect = anchor.getBoundingClientRect();
    const bw = w ?? box.offsetWidth, bh = h ?? box.offsetHeight;
    const x = alignRight ? rect.right - bw : rect.left;
    box.style.left = Math.max(8,Math.min(x,innerWidth - bw - 8)) + "px";
    const above = rect.top - bh - 8;
    box.style.top = Math.max(8,above >= 8 ? above : Math.min(rect.bottom + 8,innerHeight - bh - 8)) + "px";
  }
  box.addEventListener("beforetoggle", e => {
    if (e.newState === "open") {
      // place it before the first paint: the closed popover measures 0, so force one
      // synchronous layout here, then let the open state take the box back. Without
      // this the box shows a frame at its static spot inside the composer, scrollbar
      // and all, before jumping above the button.
      box.style.display = "block";
      const w = box.offsetWidth, h = box.offsetHeight;
      box.style.display = "";
      position(w, h);
    }
    requestAnimationFrame(() => position());
  });
  box.addEventListener("toggle", () => position());
  window.addEventListener("resize", () => position());
  document.querySelector(".chat-main").addEventListener("scroll", () => position());
  new ResizeObserver(() => position()).observe(box);
  document.addEventListener("strata:drawer", () => box.hidePopover());
  new MutationObserver(() => box.hidePopover()).observe($("view-chat"),{attributes:true,attributeFilter:["hidden"]});
}

// This shortcut changes local chat sampling only. Do not copy staged drawer
// fields or save defaults for external clients. Re-read a draft with the new mode.
export function setChatEffort(value) {
  if (settings.thinking === value) return;
  settings.thinking = value;
  store.set("sampling",settings);
  cancelWarm();
  warmKey = null;
  if ($("input").value.trim()) scheduleWarm(300);
}

function effort() {
  // Read order, API values and translations directly from the sampling drawer.  The drawer's buttons are rebuilt
  // from the server's /health "efforts" (the levels the model's chat template takes), so read them on every sync.
  const stops = () => Array.from($("s-thinking").children);
  const pill = node("button","effort");
  pill.id = "effort-button";
  $("stop-btn").before(pill);
  const box = node("div","effort-popup");
  box.id = "effort-popup";
  box.dir = "ltr";
  const fast = node("button","st-btn st-btn--icon");
  fast.innerHTML = glyph('<path d="M13 2 4 14h7l-1 8 10-13h-8z"/>');
  const reset = node("button","st-btn st-btn--icon");
  reset.innerHTML = glyph('<path d="M3 5v6h6M3.3 11a8.6 8.6 0 1 1 2.3 7"/>');
  fast.type = reset.type = "button";
  const level = node("strong");
  const model = node("div","effort-model");
  model.dir = "auto";
  const track = node("div","effort-track");
  const slider = node("input");
  slider.type = "range";
  slider.min = "0";
  slider.step = "1";
  track.append(slider);
  box.append(fast,level,reset,model,track);
  popover(pill,box,true);
  let ticks = -1;
  function syncTicks(n) {
    if (n === ticks) return;
    ticks = n;
    for (const tick of track.querySelectorAll("i")) tick.remove();
    for (let i = 0; i < n; i++) track.insertBefore(node("i"), slider);
    slider.max = String(Math.max(0, n - 1));
  }
  function sync() {
    const list = stops();
    if (!list.length) return;
    syncTicks(list.length);
    const selected = list.find(b => b.dataset.v === settings.thinking) || list.at(-1);
    slider.value = String(list.indexOf(selected));
    slider.setAttribute("aria-label",$("s-thinking").getAttribute("aria-label"));
    slider.setAttribute("aria-valuetext",selected.textContent);
    level.textContent = selected.textContent;
    pill.textContent = selected.textContent;
    pill.dir = "auto";
    pill.title = slider.getAttribute("aria-label");
    pill.setAttribute("aria-label",pill.title + " · " + selected.textContent);
    fast.title = list[0].textContent;
    reset.title = $("s-reset").textContent;
    for (const btn of [fast,reset]) btn.setAttribute("aria-label",btn.title);
    model.textContent = model.title = health.model;
    track.style.setProperty("--progress",slider.valueAsNumber / Number(slider.max));
  }
  function apply(value) {
    setChatEffort(value);
    sync();
  }
  slider.oninput = () => { const list = stops(); const b = list[slider.valueAsNumber]; if (b) apply(b.dataset.v); };
  fast.onclick = () => { const list = stops(); if (list.length) apply(list[0].dataset.v); };
  reset.onclick = () => { const list = stops(); const d = list.find(b => b.dataset.v === DEFAULTS.thinking) || list.at(-1); if (d) apply(d.dataset.v); };
  box.addEventListener("beforetoggle",sync);
  document.addEventListener("strata:health",sync);
  box.addEventListener("toggle", () => { if (box.matches(":popover-open")) slider.focus({preventScroll:true}); });
  document.addEventListener("strata:drawer",sync);
  document.addEventListener("strata:language",sync);
  sync();
}

function attachmentsMenu() {
  const add = node("button","st-btn st-btn--icon");
  add.id = "add-button";
  add.innerHTML = glyph('<path d="M12 3v18M3 12h18"/>');
  $("attach-btn").before(add);
  const box = node("div","add-popup");
  box.id = "add-popup";
  popover(add,box,false);
  $("attach-btn").insertAdjacentHTML("beforeend",'<span data-i18n="composer.attachLabel">Attach a file</span>');
  box.append($("attach-btn"),$("browser-mcp-btn"));
  document.addEventListener("strata:language", () => {
    add.title = [$("attach-btn").getAttribute("aria-label"),"MCP"].join(" · ");
    add.setAttribute("aria-label",add.title);
  });
  $("browser-mcp-card").addEventListener("close", () => {
    if (tab === "chat") add.focus({preventScroll:true});
  });
  box.addEventListener("click", e => { if (e.target.closest("button")) box.hidePopover(); });
}

export function mountChat() {
  rail();
  effort();
  attachmentsMenu();
  $("pill").setAttribute("data-offline","");
  $("send-btn").innerHTML = glyph('<path d="M12 20V4m-7 7 7-7 7 7"/>');
  const actions = node("div", "starters");
  $("composer").after(actions);
  const starter = (symbol, text, prompt) => {
    const btn = node("button", "starter");
    btn.type = "button";
    btn.innerHTML = icon(symbol, "st-icon st-icon--sm") + esc(text);
    btn.onclick = () => {
      const input = $("input");
      input.setRangeText(prompt, input.selectionStart, input.selectionEnd, "end");
      input.dispatchEvent(new Event("input", {bubbles: true}));
      input.focus();
    };
    actions.append(btn);
  };
  document.addEventListener("strata:language", () => {
    actions.replaceChildren();
    starter("tool", tr("modern.code", "Review code"), tr("modern.codeDraft", "Review this code for bugs and suggest fixes.\n\n"));
    starter("edit", tr("modern.write", "Improve writing"), tr("modern.writeDraft", "Rewrite this text for clarity while keeping its meaning.\n\n"));
    starter("layers", tr("modern.summary", "Summarize"), tr("modern.summaryDraft", "Summarize the key points of the following text.\n\n"));
    starter("thinking", tr("modern.ideas", "Brainstorm"), tr("modern.ideasDraft", "Suggest five different approaches to this problem.\n\n"));
  });
}
