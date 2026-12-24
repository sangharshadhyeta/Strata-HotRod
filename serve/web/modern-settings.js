// Server-provided choices can be booleans, counts or strings. Keep them typed
// and distinguish an explicit false/zero from null (remove this override).
export function choices(field) {
  if (field.kind === "bool") return [[true,"On"],[false,"Off"]];
  if (field.kind === "enum") return field.choices.map(v => [v,v]);
  return field.options || [];
}

export function readField(field, raw) {
  const text = raw.trim();
  if (!text) return null;
  if (field.kind === "number") {
    const value = Number(text);
    if (!Number.isFinite(value) || (field.whole && !Number.isInteger(value)) ||
        (field.min != null && (field.min_open ? value <= field.min : value < field.min))) {
      throw new Error(field.key + " · " + field.help);
    }
    return value;
  }
  const opts = choices(field);
  if (!opts.length) return text;
  if (!opts[Number(text)]) throw new Error(field.key);
  return opts[Number(text)][0];
}

function groups() {
  return {
    general: [tr("modern.general","General"),"settings"],
    system: [tr("tab.about","About"),"info"],
    model: [tr("ui.model_settings","Model settings"),"layers"],
    speed: [tr("ui.speed","Speed"),"gauge"],
    memory: [tr("modern.memory","Memory"),"memory"],
    drafting: [tr("modern.drafting","Drafting"),"bolt"],
    learning: [tr("modern.learning","Learning"),"experts"],
    quality: [tr("modern.quality","Quality"),"thinking"],
    serving: [tr("modern.serving","Serving"),"link"],
    debug: [tr("modern.debug","Diagnostics"),"tool"],
    other: [tr("ui.engine","Engine"),"cpu"],
    pending: [tr("modern.changes","Changes"),"edit"]
  };
}

export function mountSettings() {
  const view = $("view-about");
  const layout = view.querySelector(".about");
  const general = $("lang").closest(".st-card");
  const system = ["facts-engine","facts-hw","facts-api"].map(id => $(id).closest(".st-card"));
  const nav = node("div","settings-nav");
  const main = node("div","settings-content");
  const search = node("input","st-input");
  search.type = "search";
  search.autocomplete = "off";
  search.dir = "auto";
  search.id = "settings-search";
  nav.append(search);
  const links = node("div","settings-links");
  const notice = node("p","small muted");
  notice.setAttribute("role","status");
  nav.append(links, notice);
  const title = node("h1");
  const panel = node("div","st-card settings-panel");
  const summary = node("p","muted small");
  const restartNote = node("span","restart");
  const items = node("div","settings-rows");
  const toolbar = node("div","save-bar");
  const discard = node("button","st-btn st-btn--secondary");
  const save = node("button","st-btn st-btn--primary");
  save.id = "settings-save";
  const review = node("button","st-btn st-btn--secondary");
  const reload = $("eng-reload");
  reload.className = "st-btn st-btn--secondary";
  toolbar.append($("eng-msg"),review,discard,save,reload);
  panel.append(summary,restartNote,items);
  main.append(title,general,...system,panel,toolbar);
  layout.prepend(nav,main);
  const about = $("tab-btn-about");
  about.querySelector("use").setAttribute("href", SPRITE + "#i-settings");
  about.querySelector("span").dataset.i18n = "drawer.short";
  about.querySelector("span").textContent = "Settings";
  const appearance = general.querySelector(".card-title");
  appearance.remove();
  $("api-key").dir = "ltr";
  const info = general.querySelector("p");
  general.insertBefore($("api-key").closest(".st-field"), info);
  general.querySelector('a[target="_blank"]').href = "https://github.com/sangharshadhyeta/Strata-HotRod";

  let group = "general", rows = [], file = "", version = 0, saving = false;
  const dirty = new Map();
  const pending = () => saving || dirty.size > 0;
  function select(key) {
    group = key;
    search.value = "";
    view.scrollTop = 0;
    filter();
  }
  function navigation() {
    links.replaceChildren();
    for (const [key,[label,symbol]] of Object.entries(groups())) {
      if (!["general","system","pending"].includes(key) && !rows.some(r => r.group === key)) continue;
      const btn = node("button");
      btn.dataset.group = key;
      btn.innerHTML = icon(symbol,"st-icon st-icon--sm") + esc(label);
      btn.onclick = () => select(key);
      links.append(btn);
    }
  }
  function filter() {
    const query = search.value.trim().toLowerCase();
    const current = query ? "search" : group;
    general.hidden = current !== "general";
    system.forEach(card => { card.hidden = current !== "system"; });
    panel.hidden = !general.hidden || !system[0].hidden;
    for (const button of links.children) {
      button.setAttribute("aria-pressed", String(button.dataset.group === current));
      if (button.dataset.group === "pending") button.hidden = !dirty.size && group !== "pending";
    }
    const labels = groups();
    let count = 0, restarts = 0;
    for (const row of rows) {
      const match = query ? row.haystack.includes(query) || labels[row.group][0].toLowerCase().includes(query) :
        current === "pending" ? dirty.has(row.spec.key) : current === row.group;
      row.box.hidden = !match;
      if (match) {
        count++;
        if (row.spec.restart === "full") restarts++;
      }
    }
    restartNote.hidden = !restarts;
    restartNote.textContent = tr("ui.needs_a_full_restart","needs a full restart");

    title.textContent = current === "search" ? tr("modern.results","Search results") + " (" + count + ")" : groups()[group][0];
    summary.textContent = count ? file + " · " + tr("modern.scope","Changes apply to all clients. Blank fields use the default.") :
      tr("modern.empty","No matching settings");
    toolbar.hidden = !rows.length || (!dirty.size && !reloadNeeded && !reloading && !$("eng-msg").textContent);
    review.textContent = tr("modern.changes","Changes") + " ("+dirty.size+")";
    review.hidden = discard.hidden = !dirty.size;
    save.disabled = saving || !dirty.size || reloading;
    discard.disabled = saving;
    reload.hidden = !reloadNeeded && !reloading && !reloadDone;
    syncReloadKey();
    reload.disabled = saving || !!dirty.size;
  }

  function buildRow(spec, group, index) {
    const box = node("div","setting");
    const id = "option-" + index;
    const label = node("label");
    label.htmlFor = id;
    const name = spec.title || spec.key.replace(/^sampling\./,"").replace(/_/g," ").replace(/^./, c => c.toUpperCase());
    const heading = node("strong","",name);
    heading.dir = "auto";
    const note = node("span","help",spec.help);
    note.dir = "auto";
    const key = node("code","",spec.key);
    key.dir = "ltr";
    label.append(heading,key,note);
    const restart = node("span","restart-mark");
    if (spec.restart === "full") heading.after(restart);
    const opts = choices(spec);
    const input = node(opts.length ? "select" : "input","st-input");
    input.id = id;
    input.dir = "ltr";
    input.autocomplete = "off";
    const original = Array.isArray(spec.value) ? spec.value.join(", ") : (spec.value ?? null);
    if (opts.length) {
      input.add(new Option("", ""));
      opts.forEach(([value,text],i) => input.add(new Option(text,String(i))));
      const selected = opts.findIndex(([value]) => value === original);
      input.value = selected === -1 ? "" : String(selected);
    } else {
      input.type = spec.kind === "number" ? "number" : "text";
      if (input.type === "number") {
        input.step = spec.whole ? "1" : "any";
        input.min = String(spec.min ?? 0);
      }
      input.value = original ?? "";
    }
    // A convenient range for common values. Manual entry retains the
    // server's own limits. Blank still means "use model default".
    const range = {
      "sampling.temperature":[0,2,.01], "sampling.top_p":[0,1,.01],
      "sampling.top_k":[1,64,1], "sampling.min_p":[0,1,.01]
    }[spec.key];
    const slider = node("input","tune");
    const initial = input.value;
    const control = node("div","option-editor");
    const previous = node("small","muted");
    previous.dir = "auto";
    const reset = node("button","st-btn st-btn--icon");
    reset.innerHTML = icon("refresh","st-icon st-icon--sm");
    reset.type = "button";
    if (range && input.type === "number") {
      slider.type = "range";
      [slider.min,slider.max,slider.step] = range;
      slider.dir = "ltr";
      slider.setAttribute("aria-label",name);
      slider.oninput = () => { input.value = slider.value; input.oninput(); };
      control.append(slider);
      control.classList.add("tunable");
    }
    control.append(input,reset,previous);
    box.append(label,control);
    const translate = () => {
      const def = tr("ui.default","Default");
      const hint = def + (spec.default_label != null ? " · " + spec.default_label : "");
      if (opts.length) {
        input.options[0].text = hint;
        opts.forEach(([,text],i) => {
          input.options[i+1].text = text === "On" ? tr("ui.on","on") : text === "Off" ? tr("ui.off","off") : text;
        });
      } else input.placeholder = hint;
      restart.title = tr("ui.needs_a_full_restart","needs a full restart");
      restart.setAttribute("role","img");
      restart.setAttribute("aria-label",restart.title);
      reset.title = def;
      reset.setAttribute("aria-label",name+" · "+def);
    };
    translate();
    function changed() {
      let value, invalid = !input.validity.valid;
      try { value = readField(spec,input.value); } catch (_) { invalid = true; }
      if (slider.parentNode) {
        const blank = !input.value || invalid;
        slider.value = blank ? slider.min : input.value;
        const pct = 100*(Number(slider.value)-range[0])/(range[1]-range[0]);
        slider.style.setProperty("--amount",pct+"%");
        slider.classList.toggle("unset",blank);
        slider.setAttribute("aria-valuetext",blank ? tr("ui.default","Default") : input.value);
      }
      const modified = invalid || (input.value !== initial && value !== original);
      if (modified) dirty.set(spec.key,{value,invalid,input,spec});
      else dirty.delete(spec.key);
      if (modified) {
        const def = tr("ui.default","Default");
        previous.textContent = (original ?? def) + " → " + (invalid ? "–" : value ?? def);
      }
      previous.hidden = !modified;
      reset.hidden = !input.value && !invalid;
      input.setAttribute("aria-invalid",String(invalid));
      box.classList.toggle("changed",modified);
    }
    changed();
    input.oninput = () => { changed(); engMsg(""); filter(); };
    reset.onclick = () => { input.value = ""; input.oninput(); input.focus(); };
    return {box,spec,group,input,translate,haystack: [name,spec.key,spec.help,group].join(" ").toLowerCase(),
      restore() { input.value = initial; changed(); }};
  }

  function populate(config) {
    dirty.clear();
    file = config.file || "";
    const known = groups();
    rows = (config.keys || []).map((s,i) => buildRow(s,"model",i));
    const offset = rows.length;
    for (const [i,s] of (config.switches || []).entries()) {
      rows.push(buildRow(s, Object.hasOwn(known,s.group) ? s.group : "other",offset+i));
    }
    items.replaceChildren(...rows.map(r => r.box));
    if (group === "pending" || (!["general","system"].includes(group) && !rows.some(r => r.group === group))) group = "general";
    setReloadNeeded(config.reload_needed);
    navigation();
    filter();
  }
  async function load() {
    if (pending()) return;
    const mine = ++version;
    try {
      const result = await fetch("config",{headers:headers(),cache:"no-store"});
      const data = await result.json();
      if (mine !== version || pending()) return;
      if (!result.ok) {
        populate({});
        notice.textContent = result.status === 401 ? tr("pill.keyNeeded","API key needed") :
          data.error?.message || "HTTP " + result.status;
        return;
      }
      notice.textContent = "";
      populate(data);
    } catch (error) {
      if (mine === version) notice.textContent = String(error.message || error);
    }
  }
  save.onclick = async () => {
    if (!dirty.size || saving || reloading) return;
    const set = Object.create(null);
    for (const [key,change] of dirty) {
      if (change.invalid) {
        select("pending");
        change.input.focus();
        change.input.reportValidity();
        engMsg(change.spec.help);
        return;
      }
      set[key] = change.value;
    }
    ++version;
    saving = true;
    items.inert = true;
    filter();
    try {
      const result = await fetch("config", {method:"POST",headers:headers(true),body:JSON.stringify({set})});
      const data = await result.json();
      if (!result.ok) throw new Error(data.error?.message || "HTTP "+result.status);
      const full = [...dirty.values()].some(d => d.spec.restart === "full" && data.changed.includes(d.spec.key));
      populate(data);
      engMsg(data.changed.length ? tr("modern.saved","Saved") + (full ? " · "+tr("ui.needs_a_full_restart","needs a full restart") : "")
        : tr("ui.nothing_changed","Nothing changed."));
    } catch (error) {
      toast("error",tr("ui.not_saved","Not saved"),String(error.message || error),7000);
    } finally {
      saving = false;
      items.inert = false;
      filter();
    }
  };
  review.onclick = () => select("pending");
  discard.onclick = () => {
    rows.forEach(r => r.restore());
    engMsg("");
    if (group === "pending") select("general");
    else filter();
  };
  search.oninput = () => { view.scrollTop = 0; filter(); };
  // Prevent a draft being edited while the engine is applying another configuration.
  new MutationObserver(() => {
    items.inert = saving || reloading;
    if (reloading) save.disabled = true;
  }).observe(reload,{attributes:true,attributeFilter:["aria-pressed"]});
  $("api-key").addEventListener("change",load);
  window.addEventListener("beforeunload", e => {
    if (pending()) { e.preventDefault(); e.returnValue = ""; }
  });
  document.addEventListener("strata:language", () => {
    search.placeholder = tr("modern.search","Search settings");
    search.setAttribute("aria-label",search.placeholder);
    discard.textContent = tr("modern.discard","Discard");
    save.textContent = tr("hist.save","Save");
    rows.forEach(r => r.translate());
    navigation();
    filter();
  });
  return {load,pending};
}
