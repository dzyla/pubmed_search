/* Manuscript Search, the page. Plain JavaScript; text from the databases is only ever
   inserted as text (h() builds elements, never HTML strings). */
"use strict";

// ---------------------------------------------------------------- helpers
const $ = (sel, root = document) => root.querySelector(sel);
function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "value" || k === "checked" || k === "disabled") el[k] = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...kids.flat(3).filter(x => x != null && x !== false).map(x => x instanceof Node ? x : String(x)));
  return el;
}
const btn = (cls, text, onclick, attrs) => h("button", {type: "button", class: cls, onclick, ...attrs}, text);
const safe = url => /^https?:\/\//i.test(url || "") ? url : null;
const out = (url, text, cls) => safe(url) ? h("a", {href: url, target: "_blank", rel: "noopener", class: cls}, text) : null;
const fmt = n => Number(n).toLocaleString("en-US");
const millions = n => n >= 1e6 ? (n / 1e6).toFixed(1) + " million" : fmt(n);
const day = s => { const d = new Date(s); return isNaN(d) ? "" : d.toLocaleDateString("en-GB", {day: "numeric", month: "short", year: "numeric", timeZone: /^\d{4}-\d\d-\d\d$/.test(s) ? "UTC" : undefined}); };
const small = () => matchMedia("(max-width: 860px)").matches;
function lens() {
  const s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  for (const [k, v] of Object.entries({viewBox: "0 0 20 20", fill: "none", stroke: "currentColor", "stroke-width": 2, "stroke-linecap": "round", "aria-hidden": "true"})) s.setAttribute(k, v);
  const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
  p.setAttribute("d", "M15 9a6 6 0 1 1-12 0a6 6 0 0 1 12 0M13.5 13.5L18 18");
  s.append(p); return s;
}
const say = text => { const t = $("#status"); if (t) t.textContent = text; };          // for screen readers
// Redrawing replaces the control that was just used: put the focus on its successor
const keyOf = el => el.dataset.key || el.getAttribute("aria-label") || el.id || (el.labels && el.labels[0] ? el.labels[0].textContent : "") || (el.tagName === "BUTTON" ? el.textContent : "");
function redraw(draw) {
  const was = document.activeElement, key = was && was !== document.body ? keyOf(was) : "";
  draw();
  if (!key || was.isConnected) return;
  const next = [...document.querySelectorAll("#app button, #app input, #app select, #app textarea")].find(x => keyOf(x) === key);
  if (next) next.focus({preventScroll: true});
}
let toastTimer;
function toast(text) { const t = $("#toast"); t.textContent = text; clearTimeout(toastTimer); toastTimer = setTimeout(hush, 3500); }
function hush() { $("#toast").textContent = ""; }
async function copy(text, done) {
  try { await navigator.clipboard.writeText(text); }
  catch (e) { const t = h("textarea", {value: text}); document.body.append(t); t.select(); document.execCommand("copy"); t.remove(); }
  toast(done || "Copied");
}
async function api(path, body, method) {
  let r;
  try {
    r = await fetch("/api/" + path, {method: method || (body ? "POST" : "GET"),
      headers: {"X-MSS-Page": "1", ...(body ? {"Content-Type": "application/json"} : {})}, body: body ? JSON.stringify(body) : undefined});
  } catch (e) { throw new Error("No connection to the site. Check your network and try again."); }
  const type = r.headers.get("content-type") || "";
  const data = type.includes("json") ? await r.json() : await r.text();
  if (r.ok) return data;
  const detail = data && data.detail;
  throw Object.assign(new Error(typeof detail === "string" ? detail
    : r.status === 422 ? "Something in this request was not understood. Questions need at least 3 characters and at most 8,000."
    : "The search service did not answer. Try again in a minute."), {status: r.status});
}

// ---------------------------------------------------------------- saved in this browser (shared with the previous page)
const KEY = "mss_prefs_v1";
function prefs() { try { const p = JSON.parse(localStorage.getItem(KEY) || "{}"); return p && typeof p === "object" ? p : {}; } catch (e) { return {}; } }
function save(change) { try { localStorage.setItem(KEY, JSON.stringify({...prefs(), ...change})); return true; } catch (e) { return false; } }

// ---------------------------------------------------------------- state
const LINK_CHARS = 2000;                         // a longer question does not fit in a link; the browser history keeps all of it
let cfg = {species: [], scopes: [], names: {}, colors: {}, styles: [], providers: [], not_papers: [], updated: {}, total: 0, kinds: ""};
const blank = () => ({from: "", to: "", method: "", res: "", kind: "", samples: "", off: [], short: false, free: false});
const simple = () => !!prefs().simple;
const S = {q: "", scope: "Papers", f: blank(), top: 20, view: "home", kind: "search", refs: [], dir: "", onmap: false,
           data: null, sel: null, open: false, pane: "read", tick: new Set(), sort: "best", more: false, busy: false, error: ""};
const ai = {provider: "google", key: "", model: "", models: [], log: [], questions: [], busy: false, for: null};
let library = "", libraryNo = 0, seq = 0, asked = "", fresh = true;     // asked: key of the search on screen; fresh: the start page was just opened
const libraries = new Map();                     // the lists used on this visit, for Back
const answers = new Map();                       // recent answers, so Back is instant

const scope = () => cfg.scopes.find(s => s.name === S.scope) || cfg.scopes[0] || {name: "Papers", sources: [], examples: []};
const sources = () => { const by = TYPE_SOURCES[S.f.kind], on = scope().sources.filter(s => by ? by.includes(s) : !S.f.off.includes(s)); return on.length || by ? on : scope().sources; };
const isPaper = p => !cfg.not_papers.includes(p.source);
const idOf = p => p.ref || p.url || p.title;

function rows() {
  let r = S.data && S.data.results || [];
  if (S.sort === "new") r = [...r].sort((a, b) => String(b.date || b.year || "").localeCompare(String(a.date || a.year || "")));
  if (S.sort === "cited") r = [...r].sort((a, b) => (cites(b) ?? -1) - (cites(a) ?? -1));
  return r;
}
const cites = p => p.cited_by_count ?? p.citations;
const current = () => (S.data && S.data.results || []).find(p => idOf(p) === S.sel);
const chosen = () => { const r = rows(), t = r.filter(p => S.tick.has(idOf(p))); return t.length ? t : r; };

// ---------------------------------------------------------------- address bar: every search is a link
function address() {
  const p = new URLSearchParams();
  if (S.view === "explore") p.set("map", "1");
  if (S.view === "results") {
    if (S.kind === "search") { p.set("q", linked(S.q)); if (S.q.length > LINK_CHARS) p.set("cut", "1"); }
    if (S.kind === "similar") p.set("similar", S.refs.join(","));
    if (S.kind === "citations") { p.set("cites", S.refs[0]); p.set("dir", S.dir); }
    if (S.kind === "library") p.set("library", "1");
    if (S.scope !== "Papers") p.set("in", S.scope.toLowerCase());
    for (const [k, v] of [["from", S.f.from], ["to", S.f.to], ["method", S.f.method], ["res", S.f.res], ["kind", S.f.kind], ["samples", S.f.samples], ["not", S.f.off.join(",")]]) if (v) p.set(k, v);
    if (S.f.short) p.set("short", "1");
    if (S.f.free) p.set("free", "1");
    if (S.top !== 20) p.set("n", S.top);
    if (S.onmap) p.set("view", "map");
  }
  const s = p.toString();
  return s ? "/?" + s.replaceAll("%2C", ",").replaceAll("%3A", ":") : "/";
}
const linked = q => q.slice(0, LINK_CHARS).replace(/[\uD800-\uDBFF]$/, "");          // never half a character
function push(replace) {
  const a = address(), on = S.view === "results";
  const state = on && S.kind === "search" && S.q.length > LINK_CHARS ? {q: S.q} : on && S.kind === "library" ? {library: libraryNo} : null;
  if (a !== location.pathname + location.search || JSON.stringify(state) !== JSON.stringify(history.state)) history[replace ? "replaceState" : "pushState"](state, "", a);
}
function atRest() { seq++; clearTimeout(settle); S.busy = false; S.error = ""; S.data = null; asked = ""; say(""); }      // forget a search still under way
const absent = kind => !!TYPE_SOURCES[kind] && !kinds().some(([v]) => v === kind);
const ABSENT = "The database for this search is not available right now. Try again later.";
function fromAddress() {
  const p = new URLSearchParams(location.search), year = v => /^\d{4}$/.test(v || "") ? v : "";
  const wanted = (p.get("in") || "papers").toLowerCase();
  S.scope = (cfg.scopes.find(s => s.name.toLowerCase() === wanted) || cfg.scopes[0] || {name: "Papers"}).name;
  S.f = {...blank(), from: year(p.get("from")), to: year(p.get("to")), res: +p.get("res") > 0 ? p.get("res") : "", short: p.has("short"), free: p.has("free"),
         kind: kinds().some(k => k[0] === p.get("kind")) ? p.get("kind") : "", samples: /^\d{1,5}$/.test(p.get("samples") || "") ? p.get("samples") : "",
         method: ["X-ray", "Cryo-EM", "NMR"].includes(p.get("method")) ? p.get("method") : "", off: (p.get("not") || "").split(",").filter(Boolean)};
  const gone = (p.has("in") && S.scope.toLowerCase() !== wanted) || absent(p.get("kind"));
  tidy();
  S.top = [20, 50, 100].includes(+p.get("n")) ? +p.get("n") : 20;
  S.onmap = p.get("view") === "map"; S.refs = []; S.dir = "";
  if (p.get("similar")) { S.kind = "similar"; S.refs = p.get("similar").split(",").slice(0, 20); }
  else if (p.get("cites")) { S.kind = "citations"; S.refs = [p.get("cites")]; S.dir = p.get("dir") === "references" ? "references" : "cited_by"; }
  else if (p.has("library") && libraries.has((history.state || {}).library)) { S.kind = "library"; libraryNo = history.state.library; library = libraries.get(libraryNo); }
  else if ((p.get("q") || "").trim().length > 2) {
    const full = (history.state || {}).q || "";
    S.kind = "search"; S.q = full.startsWith(p.get("q")) ? full : p.get("q");
    if (p.has("cut") && S.q !== full) {              // half a question would give other results
      atRest(); S.view = "home"; fresh = true; render(); toast("This link holds only the first part of a long question. Add the rest, then search."); return;
    }
  }
  else { atRest(); S.view = p.has("map") ? "explore" : "home"; fresh = true; if (S.view === "home") S.q = ""; render(); return; }
  if (gone) { atRest(); S.view = "results"; S.error = ABSENT; render(); return; }      // not a wider search in its place
  run({keep: true});
}
const address2 = kind => JSON.stringify([kind, kind === "search" ? S.q : kind === "library" ? libraryNo : S.refs, S.dir, sources(), S.f.from, S.f.to, S.f.method, S.f.res, S.f.kind, S.f.samples, S.f.free, S.f.short, S.top, !!prefs().precise]);

// ---------------------------------------------------------------- searching
async function run({keep = false, more = false} = {}) {
  const mine = ++seq, key = address2(S.kind);
  asked = key; clearTimeout(settle);
  S.view = "results"; S.error = "";
  if (!keep) push();
  if (!more) { S.tick.clear(); S.open = false; S.sort = "best";}
  let data = answers.get(key);
  if (!data) {
    S.busy = true; if (!more) { S.data = null; S.sel = null; }      // old results must not pass for the new ones
    say("Searching"); render();
    const f = {top_k: S.top, high_quality_only: !S.f.short, sources: sources(),
               start_date: S.f.from ? S.f.from + "-01-01" : undefined, end_date: S.f.to ? S.f.to + "-12-31" : undefined};
    try {
      if (S.kind === "similar") data = await api("similar", {...f, refs: S.refs});
      else if (S.kind === "citations") data = await api("citations", {ref: S.refs[0], direction: S.dir});
      else if (S.kind === "library") data = await api("library", {...f, text: library});
      else data = await api("search", {...f, query: S.q, precise: !!prefs().precise, structure_method: S.f.method || undefined,
                                       max_resolution: +S.f.res > 0 ? +S.f.res : undefined,
                                       only: [!TYPE_SOURCES[S.f.kind] && S.f.kind, S.f.free && "free", +S.f.samples > 0 && "samples:" + S.f.samples].filter(Boolean)});
      data.results.forEach((p, i) => { p.n = i + 1; });
      answers.set(key, data); if (answers.size > 30) answers.delete(answers.keys().next().value);
      if (S.kind === "search" && !more && mine === seq) remember(data.results.length);
    } catch (e) {
      if (mine !== seq) return;
      S.busy = false; S.error = e.message; asked = ""; say(""); render(); return;
    }
  }
  if (mine !== seq) return;                       // a newer search took over
  S.busy = false; S.data = data;
  if (!more || !current()) S.sel = data.results[0] ? idOf(data.results[0]) : null;
  if (!more) { S.pane = "read"; ai.log = []; ai.questions = []; for (const l of [$(".list"), $(".pane")]) if (l) l.scrollTop = 0; }
  say(data.results.length ? `${data.results.length} results` : nothingText()); render(); countCitations(data);
}
function search(q) {
  q = q.trim();
  if (q.length < 3) { toast("Type at least 3 characters."); return; }
  S.q = q; S.kind = "search"; S.refs = []; run();
}
function similar(refs) { S.kind = "similar"; S.refs = refs.slice(0, 20); S.top = 20; run(); }
function citedBy(p, dir) { S.kind = "citations"; S.refs = [p.ref]; S.dir = dir; run(); }
function remember(n) {
  const p = prefs(); if (p.history_on === false) return;
  const e = {q: S.q, sources: sources(), start: S.f.from ? S.f.from + "-01-01" : null, end: S.f.to ? S.f.to + "-12-31" : null, n,
             t: new Date(Date.now() - new Date().getTimezoneOffset() * 6e4).toISOString().slice(0, 16)};
  if (S.f.method) e.method = S.f.method; if (+S.f.res > 0) e.res = +S.f.res;
  for (const k of ["kind", "samples", "free"]) if (S.f[k]) e[k] = S.f[k];
  save({history: [e, ...(p.history || []).filter(x => x.q !== e.q)].slice(0, 100)});
}
async function countCitations(data) {
  const ask = data.results.filter(p => isPaper(p) && p.source !== "arXiv" && /^10\./.test(p.doi || "") && cites(p) == null);
  if (!ask.length || data.counting) return;
  data.counting = true;
  try {
    const got = await api("counts", {dois: ask.map(p => p.doi)});
    ask.forEach((p, i) => { p.citations = got.counts[i]; });
    if (S.data === data) { if (S.sort === "cited") drawList(); if (S.pane === "read") drawPane(); }
  } catch (e) { /* counts are an extra */ } finally { data.counting = false; }
}

// ---------------------------------------------------------------- drawing
function render() { redraw(renderAll); }
function renderAll() {
  const app = $("#app");
  document.title = S.view === "results" && S.kind === "search" ? S.q.slice(0, 80) + " | Manuscript Search" : "Manuscript Search";
  if (S.view === "home") { dropMap(); app.replaceChildren(home()); return; }
  let r = $(".results");
  if (!r) {
    r = h("div", {class: "results"}, h("header", {class: "top"}), h("div", {class: "tools"}), h("div", {class: "filters", hidden: true}),
      h("main", {class: "work"}, h("div", {class: "map", role: "region", "aria-label": "Map of all papers"}),
        h("section", {class: "list", "aria-label": "Results", onkeydown: arrows}), h("section", {class: "pane", "aria-label": "Selected result"})));
    app.replaceChildren(r); drawTop();
  }
  const input = $("#q2"); if (input && document.activeElement !== input) input.value = S.kind === "search" || S.view === "explore" ? S.q : "";
  classes(); drawTools(); drawFilters(); drawList(); drawPane(); drawMap();
}
function classes() {
  const r = $(".results"); if (!r) return;
  r.classList.toggle("onmap", S.onmap || S.view === "explore"); r.classList.toggle("explore", S.view === "explore");
  r.classList.toggle("open", S.open);
}
const menu = () => h("nav", {"aria-label": "Your searches"}, btn("quiet", "History", historySheet), btn("quiet", "Alerts", alertsSheet), btn("quiet", "Settings", settingsSheet));
function goHome(e) { if (e) { if (e.metaKey || e.ctrlKey) return; e.preventDefault(); } seq++; S.view = "home"; S.q = ""; S.kind = "search"; S.busy = false; S.top = 20; S.f = blank(); fresh = true; push(); render(); }
const pills = pick => h("div", {class: "pills", role: "group", "aria-label": "Search in"},
  cfg.scopes.map(s => btn("pill", s.name, () => pick(s.name), {"aria-pressed": String(s.name === S.scope)})));

// what each "Search in" choice can be narrowed by; [value, label], read by record_filter.py
const KINDS = {
  Papers: ["Any type", [["journals", "Journal articles"], ["preprints", "Preprints"], ["registered", "Registered clinical trials"]]],
  Proteins: ["All proteins", [["structure", "With a known structure"], ["antibody", "Therapeutic antibodies"]]],
  Datasets: ["Any data type", [["expression-seq", "RNA-seq"], ["expression-array", "Expression arrays"], ["binding", "ChIP-seq and other binding"], ["methylation", "Methylation"], ["noncoding", "Non-coding RNA"]]],
  Patents: ["Any status", [["granted", "Granted"], ["application", "Applications"]]],
  Grants: ["Any funder", [["nih", "NIH"], ["eu", "European Commission"], ["ukri", "UKRI"], ["snsf", "Swiss SNSF"]]]};
const kinds = () => (KINDS[S.scope] || ["", []])[1].filter(([v]) => !TYPE_SOURCES[v] || TYPE_SOURCES[v].some(s => scope().sources.includes(s)));
const TYPE_SOURCES = {journals: ["PubMed", "OpenAlex"], preprints: ["BioRxiv", "MedRxiv", "arXiv", "Preprints"], registered: ["ClinicalTrials"]};   // the kinds that are whole databases
function typed() {                                 // a changed option also takes up a question typed but not sent yet
  const q = $("#q2"), t = q && q.value.trim();
  if (t && t !== S.q && t.length > 2 && S.view === "results") { S.q = t; S.kind = "search"; S.refs = []; }
}
function choice(name) {                            // another "Search in" choice keeps the years, drops what no longer applies
  S.scope = name; S.f = {...blank(), from: S.f.from, to: S.f.to, short: S.f.short, free: S.f.free}; hush(); tidy();
}
function tidy() {                                  // nothing may filter that the page does not show
  if (S.scope === "Proteins") S.f.from = S.f.to = "";
  if (!["Papers", "Everything"].includes(S.scope)) S.f.short = S.f.free = false;
  if (S.scope !== "Structures") S.f.method = S.f.res = "";
  if (S.scope !== "Datasets") S.f.samples = "";
  if (!kinds().some(([v]) => v === S.f.kind)) S.f.kind = "";
}
// Years: drag either end, or type them. The left end means "any earlier year", the right end "until today".
const FIRST = 1950, NOW = new Date().getFullYear();
let sliding = false, settle = 0;                   // sliding: a handle is held down
function settled() {                               // search once the handle is let go, or the arrow keys rest
  clearTimeout(settle);
  settle = setTimeout(() => { if (sliding) settled(); else if (S.view === "results") { typed(); if (address2(S.kind) !== asked) run(); } }, 350);
}
function years(changed) {
  const clamp = v => Math.min(NOW, Math.max(FIRST, v));
  const end = (k, label, rest) => {
    const range = h("input", {type: "range", min: FIRST, max: NOW, step: 1, "aria-label": label});
    const text = h("input", {type: "text", inputmode: "numeric", maxlength: 4, placeholder: k === "from" ? "Any year" : "today", "aria-label": label + ", typed"});
    const show = () => { range.value = S.f[k] ? clamp(+S.f[k]) : rest; range.setAttribute("aria-valuetext", S.f[k] || text.placeholder); if (document.activeElement !== text) text.value = S.f[k]; };
    const move = v => {
      const other = k === "from" ? (S.f.to ? clamp(+S.f.to) : NOW) : (S.f.from ? clamp(+S.f.from) : FIRST);
      v = k === "from" ? Math.min(clamp(v), other) : Math.max(clamp(v), other);
      S.f[k] = v === rest ? "" : String(v); hush(); draw(); settled();
    };
    range.addEventListener("input", () => move(+range.value));          // arrow keys
    text.addEventListener("focus", () => text.select());
    text.addEventListener("keydown", e => { if (e.key === "Enter") { e.preventDefault(); text.blur(); } });
    text.addEventListener("blur", () => {
      const v = text.value.trim(), other = +S.f[k === "from" ? "to" : "from"], was = S.f[k];
      if (v && !(/^\d{4}$/.test(v) && +v >= 1800 && +v <= NOW)) toast(`Type a year from 1800 to ${NOW}.`);
      else if (v && other && (k === "from" ? +v > other : +v < other)) toast("The start year must come before the end year.");
      else { S.f[k] = v; hush(); }
      text.value = S.f[k]; draw(); if (S.f[k] !== was) changed();
    });
    return {range, text, show, move};
  };
  const a = end("from", "From year", FIRST), b = end("to", "To year", NOW), track = h("span", {class: "track"}, a.range, b.range);
  // The pointer works on the whole track: it takes the nearer end, or, where both ends lie together, the one it is pulled towards
  track.addEventListener("pointerdown", e => {
    if (e.button) return;
    const r = track.getBoundingClientRect(), wide = r.width - 20, xOf = q => r.left + 10 + (q.range.value - FIRST) / (NOW - FIRST) * wide;
    const x0 = e.clientX, xa = xOf(a), xb = xOf(b), near = Math.abs(x0 - xa) <= Math.abs(x0 - xb) ? a : b;
    let held = Math.max(Math.abs(x0 - xa), Math.abs(x0 - xb)) < 14 ? null : near, moved = false;
    const go = ev => {
      if (!moved && Math.abs(ev.clientX - x0) < 3) return;
      moved = true; held = held || (ev.clientX < x0 ? a : b);
      held.move(FIRST + Math.round((ev.clientX - (Math.abs(x0 - xOf0(held)) < 22 ? x0 - xOf0(held) : 0) - r.left - 10) / wide * (NOW - FIRST)));
    };
    const xOf0 = q => q === a ? xa : xb;
    const done = ev => {
      sliding = false; track.removeEventListener("pointermove", go); track.removeEventListener("pointerup", done); track.removeEventListener("pointercancel", done);
      if (!moved && ev.type === "pointerup" && Math.abs(x0 - xOf0(near)) > 14) near.move(FIRST + Math.round((x0 - r.left - 10) / wide * (NOW - FIRST)));
      (held || near).range.focus({preventScroll: true});
    };
    sliding = true;
    if (document.activeElement === a.text || document.activeElement === b.text) document.activeElement.blur();      // a typed year counts first
    e.preventDefault(); track.setPointerCapture(e.pointerId);
    track.addEventListener("pointermove", go); track.addEventListener("pointerup", done); track.addEventListener("pointercancel", done);
  });
  const box = h("div", {class: "years", role: "group", "aria-label": "Years"}, a.text, track, b.text);
  function draw() {
    a.show(); b.show();
    const at = v => (v - FIRST) / (NOW - FIRST);
    track.style.setProperty("--a", at(+a.range.value)); track.style.setProperty("--b", at(+b.range.value));
    box.classList.toggle("on", !!(S.f.from || S.f.to));
  }
  draw();
  return box;
}
const viewSwitch = () => { const n = activeFilters(); return btn("quiet view", !simple() ? "Simple view" : n ? `Show options (${n} set)` : "Show options", () => { save({simple: !simple()}); hush(); render(); }, {"data-key": "view"}); };
// At most three quiet choices per database; whatever else exists is under "More" on the results.
function quick(changed) {
  const own = S.kind === "search" || S.view === "home", has = (...n) => n.includes(S.scope), out = [];
  const pick = (label, value, list, set) => {
    const box = h("select", {"aria-label": label, class: value ? "on" : "", onchange: e => { set(e.target.value); box.className = e.target.value ? "on" : ""; changed(); }},
      [["", label], ...list].map(([v, t]) => h("option", {value: v, selected: String(v) === String(value)}, t)));
    out.push(box);
  };
  const plain = (k, label, list) => pick(label, S.f[k], S.f[k] && !list.some(([v]) => String(v) === String(S.f[k])) ? [...list, [S.f[k], `${label.replace("Any ", "")}: ${S.f[k]}`]] : list, v => { S.f[k] = v; });
  if (own && has("Structures")) {
    plain("method", "Any method", ["X-ray", "Cryo-EM", "NMR"].map(m => [m, m]));
    plain("res", "Any resolution", ["2", "2.5", "3", "3.5", "4"].map(v => [v, `${v} Å or better`]));
  }
  if (own && kinds().length) plain("kind", KINDS[S.scope][0], kinds());
  if (own && has("Datasets")) plain("samples", "Any size", ["10", "50", "100"].map(v => [v, `${v} samples or more`]));
  if (!has("Proteins")) out.push(years(changed));
  if (own && has("Papers", "Everything")) pick("Any access", S.f.free ? "1" : "", [["1", "Free full text"]], v => { S.f.free = !!v; });
  return out;
}
function rest(changed) {
  const all = scope().sources, has = (...n) => n.includes(S.scope), out = [];
  if (has("Papers", "Everything")) out.push(h("label", {}, h("input", {type: "checkbox", checked: S.f.short, onchange: e => { S.f.short = e.target.checked; changed(); }}), "Include very short abstracts"));
  out.push(h("label", {}, "Show", h("select", {onchange: e => { S.top = +e.target.value; changed(); }}, [20, 50, 100].map(n => h("option", {value: n, selected: n === S.top}, `${n} results`)))));
  if (all.length > 1 && !TYPE_SOURCES[S.f.kind]) out.push(h("fieldset", {class: "dbs"}, h("legend", {class: "sr"}, "Databases"), all.map(s => h("label", {}, h("input", {type: "checkbox", checked: !S.f.off.includes(s), onchange: e => {
      const off = e.target.checked ? S.f.off.filter(x => x !== s) : [...S.f.off, s];
      if (off.length === all.length) { e.target.checked = true; toast("Keep at least one database."); return; }
      S.f.off = off; }}), cfg.names[s] || s)), btn("btn", "Search these databases", changed)));
  return out;
}

function home() {
  const box = h("textarea", {id: "q", rows: 2, value: S.q, maxlength: 8000, placeholder: "A question, a pasted abstract, or an ID such as 8UT2",
    oninput: e => { S.q = e.target.value; e.target.style.height = "auto"; e.target.style.height = e.target.scrollHeight + "px"; },
    onkeydown: e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); search(box.value); } }});
  const s = scope(), go = h("button", {type: "submit", class: "go"}, lens(), "Search"), label = h("label", {for: "q", class: "sr"}, "Your question");
  const choose = pills(name => { choice(name); render(); });
  const page = h("div", {class: "home"},
    h("div", {class: "bar"}, h("span", {class: "brand"}, "Manuscript Search"), menu()),
    h("form", {class: "ask", role: "search", onsubmit: e => { e.preventDefault(); search(box.value); }},
      h("h1", {}, "Describe what you want to find"),
      h("div", {class: "askbox"}, label, box, go),
      simple() ? h("div", {class: "quick"}, h("span", {}, `Searching ${S.scope === "Everything" ? "everything" : S.scope.toLowerCase()}`), viewSwitch())
        : h("div", {class: "narrow"}, choose, h("div", {class: "quick"}, quick(() => {}), viewSwitch())),
      s.examples.length && !simple() ? h("p", {class: "try"}, "Try ", btn("example", s.examples[0], () => search(s.examples[0]))) : null),
    h("footer", {}, h("nav", {"aria-label": "More"}, h("span", {}, cfg.total ? `${millions(cfg.total)} records` : ""),
        btn("link", "Start from your library", librarySheet), h("a", {href: "/developers"}, "API and MCP"), btn("link", "About", aboutSheet)),
      btn("link", "Explore the map", () => { S.view = "explore"; push(); render(); })));
  if (fresh && !small()) queueMicrotask(() => box.focus());
  fresh = false;
  return page;
}

function drawTop() {
  const input = h("input", {id: "q2", type: "search", enterkeyhint: "search", value: S.q, maxlength: 8000, placeholder: "Describe what you want to find"});
  $(".top").replaceChildren(h("a", {href: "/", class: "brand", onclick: goHome}, "Manuscript Search"),
    h("form", {class: "search", role: "search", onsubmit: e => { e.preventDefault(); input.blur(); search(input.value); }},
      h("label", {for: "q2", class: "sr"}, "Your question"), input, h("button", {type: "submit", class: "go", "aria-label": "Search"}, lens())), menu());
}
const activeFilters = () => [S.f.from || S.f.to, S.f.method, S.f.res, S.f.kind, S.f.samples, S.f.free, S.f.short, S.f.off.length].filter(Boolean).length;
function setView(map) { S.onmap = map; S.open = false; push(true); classes(); redraw(drawTools); drawList(); drawPane(); drawMap(); }
function drawTools() {
  const papers = (S.data && S.data.results || []).some(isPaper);
  $(".tools").replaceChildren(
    pills(name => { typed(); choice(name); if (S.kind === "citations") S.kind = "search"; if (S.kind === "search" && !S.q) goHome(); else run(); }),
    h("div", {class: "right"},
      simple() && S.kind !== "citations" ? viewSwitch() : null,
      h("label", {}, h("span", {class: "sr"}, "Sort by"), h("select", {onchange: e => { S.sort = e.target.value; drawList(); }},
        [["best", S.kind === "citations" ? "Listed order" : "Best match"], ["new", "Newest"], ...(papers ? [["cited", "Most cited"]] : [])].map(([v, t]) => h("option", {value: v, selected: v === S.sort}, t)))),
      h("div", {class: "switch", role: "group", "aria-label": "Show results as"},
        btn("", "List", () => setView(false), {"aria-pressed": String(!S.onmap)}), btn("", "Map", () => setView(true), {"aria-pressed": String(S.onmap)}))));
  const row = $(".tools .pills"), on = $('.pill[aria-pressed="true"]', row);
  if (on && row.scrollWidth > row.clientWidth) row.scrollLeft = on.offsetLeft - row.offsetLeft - (row.clientWidth - on.offsetWidth) / 2;
}
function drawFilters() {
  const box = $(".filters"); box.hidden = simple() || S.kind === "citations" || S.view === "explore";
  if (box.hidden || sliding || document.activeElement.matches(".filters .years input[type=text]")) return;      // never pull a control out from under the user
  const again = () => { typed(); run(); };
  box.replaceChildren(h("div", {class: "quick"}, quick(again),
      btn("quiet", S.more ? "Less" : "More", () => { S.more = !S.more; redraw(drawFilters); }, {"aria-expanded": String(S.more), "data-key": "more"}),
      activeFilters() ? btn("link", "Clear", () => { S.f = blank(); again(); }) : "", viewSwitch()),
    S.more ? h("div", {class: "rest"}, rest(again)) : "");
}

function headline() {
  const n = S.data.results.length, seeds = S.data.seeds || [];
  const title = {similar: `${n} results similar to ${seeds.length === 1 ? "“" + seeds[0].show.title + "”" : `these ${seeds.length} records`}`,
    citations: `${fmt(S.data.total_results)} papers ${S.dir === "references" ? "cited by" : "cite"} ${seeds[0] ? "“" + seeds[0].show.title + "”" : "this paper"}`,
    library: `${n} papers like your library`}[S.kind];
  const notes = [];
  if (S.kind === "citations") notes.push(`Showing ${n}. Citation data: OpenAlex.`);
  if (S.kind === "library") notes.push(`Based on ${seeds.length} of your papers${(S.data.not_found || []).length ? `; ${S.data.not_found.length} are not in the index` : ""}.`);
  if (S.kind === "search" && (S.data.understood || []).length) notes.push("Read from your question: " + S.data.understood.join("; ") + ".");
  return title || notes.length ? h("div", {class: "listhead"}, title ? h("h2", {}, title) : null, notes.map(t => h("p", {class: "muted"}, t)),
    title ? btn("link", "Back", () => history.back()) : null) : null;
}
const PREPRINTS = TYPE_SOURCES.preprints;
// Labels worth reading: "Published", "Has preprint" and the like are the rule, or stand on a button already
const notable = p => (p.labels || []).filter(l => !["Retracted", "Published", "Has preprint", "Free full text"].includes(l) && !(l === "Preprint" && PREPRINTS.includes(p.source)) && !(p.source === "Grants"));
// What kind of record it is, where papers and other records stand together; a journal's name already says "paper"
const KIND_OF = {ClinicalTrials: "Clinical trial", Structures: "Structure", Proteins: "Protein", GEO: "Dataset", Patents: "Patent", Grants: "Grant"};
const badge = p => KIND_OF[p.source] && (S.scope === "Everything" || (S.scope === "Papers" && p.source === "ClinicalTrials"))
  ? h("span", {class: "src", style: `color:${cfg.colors[p.source] || ""}`}, KIND_OF[p.source]) : null;
function meta(p) {
  const c = cites(p), extra = notable(p);
  return [p.retracted || (p.labels || []).includes("Retracted") ? h("span", {class: "bad"}, "Retracted") : null,
    badge(p),
    p.show.where ? h("span", {class: isPaper(p) && p.source !== "ClinicalTrials" ? "where journal" : "where"}, p.show.where) : null, p.show.year ? h("span", {class: "y2"}, p.show.year) : null,
    p.show.who ? h("span", {}, p.show.who) : null, p.source === "Structures" && p.show.journal ? h("span", {class: "journal"}, p.show.journal) : null, extra.length ? h("span", {}, extra.join(", ")) : null,
    (p.labels || []).includes("Free full text") ? h("span", {class: "free"}, "Free full text") : null,
    S.sort === "cited" && c != null ? h("span", {}, `Cited by ${fmt(c)}`) : null];
}
// Every author. Only lists of over 100 names (large consortia) are shortened here; the open paper shows them all
function authorLine(p) {
  const n = p.show.authors || [];
  if (!n.length) return null;
  return h("span", {class: "au"}, n.length > 100 ? `${n.slice(0, 60).join(", ")}, ${fmt(n.length - 61)} more, ${n[n.length - 1]}` : n.join(", "), p.show.whole ? "" : " and others");
}
const nothingText = () => activeFilters() ? "Nothing close to your question meets these choices. Loosen one of them, or clear the filters."
  : "Nothing matched. Describe the topic in a full sentence, or search in Everything.";
function drawList() {
  const list = $(".list"); if (!list) return;
  list.setAttribute("aria-busy", String(S.busy));
  if (S.error) { list.replaceChildren(h("div", {class: "note", role: "alert"}, h("p", {}, S.error), btn("btn", "Try again", () => S.error === ABSENT ? location.reload() : run({keep: true})))); return; }
  if (!S.data) { list.replaceChildren(h("p", {class: "note"}, S.busy ? `Searching${cfg.total ? " " + millions(cfg.total) + " records" : ""}…` : "")); return; }
  const r = rows(), themes = S.kind === "library" && S.sort === "best" ? S.data.themes || [] : [];
  const row = p => {
    const id = idOf(p), on = id === S.sel;
    return h("div", {class: "row" + (on ? " on" : ""), "data-id": id},
      h("span", {class: "y", "aria-hidden": "true"}, p.show.year),
      h("button", {type: "button", "aria-current": on ? "true" : null, onclick: () => pick(id)}, h("span", {class: "t"}, p.show.title), h("span", {class: "m"}, meta(p)), authorLine(p)),
      h("span", {class: "num", "aria-hidden": "true"}, p.n),
      h("label", {}, h("input", {type: "checkbox", checked: S.tick.has(id), "aria-label": "Select " + p.show.title,
        onchange: e => { e.target.checked ? S.tick.add(id) : S.tick.delete(id); drawSelected(); if (S.pane === "export") drawPane(); }})));
  };
  const body = themes.length ? themes.map((t, i) => { const mine = r.filter(p => p.theme === i); return mine.length ? [h("h3", {class: "theme"}, `Like “${t.label}”`), mine.map(row)] : ""; }) : r.map(row);
  const nothing = r.length ? "" : nothingText();
  list.replaceChildren(...[h("div", {class: "picked"}), headline(), ...body.flat(2), nothing ? h("p", {class: "note"}, nothing) : null,
    S.kind !== "citations" && S.data.results.length >= S.top && S.top < 100 ? btn("btn more", S.busy ? "Loading…" : "Show more results", () => { const more = address2(S.kind) === asked; S.top = S.top < 50 ? 50 : 100; push(true); run({keep: true, more}); }, {disabled: S.busy}) : null].filter(Boolean));
  drawSelected();
}
function drawSelected() {
  const box = $(".picked"); if (!box) return;
  const refs = rows().filter(p => S.tick.has(idOf(p)) && p.ref).map(p => p.ref);
  box.replaceChildren(...(S.tick.size ? [h("div", {class: "listhead"}, h("strong", {}, `${S.tick.size} selected`), h("div", {class: "pills"},
    refs.length ? btn("btn main", "Find similar to these", () => similar(refs)) : null, btn("btn", "Export", () => { S.pane = "export"; S.open = true; classes(); drawPane(); }),
    btn("quiet", "Clear", () => { S.tick.clear(); drawList(); drawPane(); })))] : []));
}
function pick(id, {focus = false} = {}) {
  S.sel = id; S.pane = "read"; S.open = true; classes();
  for (const r of document.querySelectorAll(".row")) {
    const on = r.dataset.id === id, b = $("button", r); r.classList.toggle("on", on);
    if (on) { b.setAttribute("aria-current", "true"); if (focus) b.focus(); r.scrollIntoView({block: "nearest"}); } else b.removeAttribute("aria-current");
  }
  drawPane(); $(".pane").scrollTop = 0; markPins();
  if (small() || S.onmap) { const b = $(".back"); if (b) b.focus({preventScroll: true}); }
}
function arrows(e) {
  if (!["ArrowDown", "ArrowUp"].includes(e.key) || e.target.type === "checkbox") return;
  const r = rows(), i = r.findIndex(p => idOf(p) === S.sel), next = r[i + (e.key === "ArrowDown" ? 1 : -1)];
  if (next) { e.preventDefault(); pick(idOf(next), {focus: true}); }
}

// ---------------------------------------------------------------- the paper, questions, export
function drawPane() { redraw(drawPaneAll); }
function drawPaneAll() {
  const pane = $(".pane"); if (!pane) return;
  if (!S.data || !S.data.results.length) { pane.replaceChildren(); return; }
  const tab = (k, t) => btn("", t, () => { S.pane = k; drawPane(); }, {"aria-pressed": String(S.pane === k), "data-key": "tab-" + k});
  pane.replaceChildren(h("div", {class: "tabs"}, btn("back", "‹ Results", () => { S.open = false; classes(); markPins(); const b = $(".row.on button"); if (b) b.focus({preventScroll: true}); }),
    tab("read", "Read"), tab("ask", "Ask the results"), tab("export", "Export")),
    S.pane === "ask" ? askPanel() : S.pane === "export" ? exportPanel() : paper(current()) || "");
}
function paper(p) {
  if (!p) return null;
  const c = cites(p), links = (p.links && p.links.length ? p.links : p.url ? [{label: "Open", url: p.url}] : []).filter(l => safe(l.url));
  const LINK = {DOI: "Open paper"}, paperlike = isPaper(p) || p.source === "Structures", lines = notable(p);
  if ((p.matched_terms || []).length) lines.push("Contains " + p.matched_terms.map(asTyped).join(", "));
  const names = p.show.authors || [];
  const owner = ["Patents", "ClinicalTrials"].includes(p.source) && p.authors !== "N/A" ? p.authors : "";      // owners, or the sponsor
  const people = h("p", {class: names.length > 80 ? "people many" : "people", tabindex: names.length > 80 ? "0" : null},
    names.join(", "), p.show.whole ? "" : " and others (the stored list ends here)");
  const art = h("article", {},
    p.retracted ? h("p", {class: "warn"}, "This paper has been retracted.") : null,
    h("p", {class: "from"}, badge(p), h("strong", {class: paperlike && p.show.journal && p.source !== "ClinicalTrials" ? "journal" : null}, (paperlike ? p.show.journal : p.show.where) || (p.source === "Structures" ? p.show.where : cfg.names[p.source] || p.source)), h("span", {}, p.date ? day(p.date) : p.show.year)),
    h("h2", {}, p.show.title),
    names.length ? people : owner ? h("p", {class: "people"}, owner) : null,
    lines.length ? h("p", {class: "facts"}, lines.join(", ")) : null,
    links.length ? h("div", {class: "links"}, links.map((l, i) => out(l.url, LINK[l.label] || l.label, i ? "also" : "btn main"))) : null,
    h("p", {class: "abstract"}, p.show.text ? ["Structures", "Proteins", "GEO"].includes(p.source) ? p.show.text : marked(p.show.text) : "No abstract is available for this record."),
    h("div", {class: "acts"},
      p.ref ? btn("link", "Find similar", () => similar([p.ref])) : null,
      p.ref && isPaper(p) ? [btn("link", c != null ? `Cited by ${fmt(c)}` : "Cited by", () => citedBy(p, "cited_by")), btn("link", "References", () => citedBy(p, "references"))] : null,
      btn("link", "Copy citation", async () => { try { copy((await api("cite", {papers: [p], style: style()})).text, `Citation copied (${style()})`); } catch (e) { toast(e.message); } })),
    h("div", {class: "study", hidden: true}));
  sameStudy(p, $(".study", art));
  return art;
}
// The sentence of the abstract that shares most words with the question: where to start reading
const COMMON = new Set("about after also among and are because been before being between both but can cause causes could did does during each effect effects find for from had has have how into its many may more most much not of on other over play role some studies study such than that the their them then there these they this those through under use used using was were what when where which while who why will with within without would".split(" "));
function marked(text) {
  if (S.kind !== "search") return text;
  const words = [...new Set((S.q.toLowerCase().match(/[\p{L}\p{N}][\p{L}\p{N}-]*/gu) || []).filter(w => w.length > 2 && !COMMON.has(w) && !/^\d+$/.test(w)))].slice(0, 40);
  if (!words.length || S.q.length > 400) return text;                       // a pasted abstract would mark everything
  const stem = w => (w.length > 5 ? w.replace(/(ies|es|s|y|ing|ed)$/, "") : w).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const re = new RegExp(`(?<![\\p{L}\\p{N}])((?:${words.map(stem).join("|")})[\\p{L}]{0,4})(?![\\p{L}\\p{N}])`, "giu");
  const parts = text.split(/(?<=[.!?])(\s+)(?=[\p{Lu}\p{N}(])/u);              // sentences, and the spaces between them
  if (parts.length < 5) return text;
  const score = parts.map(t => { const hit = new Set((t.match(re) || []).map(w => w.toLowerCase().slice(0, 5))); return hit.size + hit.size / (t.length + 1); });
  const best = Math.max(...score), at = score.indexOf(best);
  return best < Math.min(2, words.length) ? text : parts.map((t, i) => i === at ? h("mark", {title: "Closest to the words of your question"}, t) : t);
}
const asTyped = t => (S.q.match(/[A-Za-z0-9][A-Za-z0-9-]*/g) || []).find(w => w.replaceAll("-", "").toLowerCase() === t) || t;
const style = () => cfg.styles.includes(prefs().cite_style) ? prefs().cite_style : "APA";
async function sameStudy(p, box) {
  if (!isPaper(p) || !p.ref || !(/^10\./.test(p.doi || "") || p.pmid)) return;
  if (!p.study) p.study = new Promise(ok => setTimeout(ok, 350)).then(() => {
    if (S.sel !== idOf(p)) { p.study = null; return []; }           // only looked at in passing
    return api("related", {title: p.title, doi: p.doi, pmid: p.pmid}).then(d => d.results, () => { p.study = null; return []; });
  });
  const found = await p.study;
  if (!found.length || !box.isConnected) return;
  box.hidden = false;
  box.replaceChildren(h("h3", {}, "From the same study"), ...found.map(s => h("div", {}, h("p", {}, s.show.title),
    h("p", {class: "muted"}, (s.labels || []).join(", ")), h("div", {class: "links"}, (s.links || []).filter(l => !["Paper", "PubMed"].includes(l.label)).slice(0, 6).map(l => out(l.url, l.label, "btn"))))));
}
function exportPanel() {
  const some = rows().some(p => S.tick.has(idOf(p))), list = chosen(), n = list.length;
  const get = async format => {
    try {
      const text = await api("export", {papers: list, format});
      const a = h("a", {href: URL.createObjectURL(new Blob([text], {type: "text/plain"})), download: `manuscript_search_${new Date().toISOString().slice(0, 10)}.${format}`});
      document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 1e4);
    } catch (e) { toast(e.message); }
  };
  return h("div", {class: "panel"}, h("h2", {}, some ? `Export ${n} selected` : `Export ${n === 1 ? "this result" : `all ${n} results`}`),
    h("p", {class: "muted"}, some ? "Clear the ticks in the list to export everything." : "Tick results in the list to export only those."),
    h("div", {class: "links"}, btn("btn", "RIS for Zotero or EndNote", () => get("ris")), btn("btn", "BibTeX", () => get("bib")), btn("btn", "CSV", () => get("csv")),
      btn("btn", `Copy citations (${style()})`, async () => { try { copy((await api("cite", {papers: list, style: style()})).text, "Citations copied"); } catch (e) { toast(e.message); } })));
}

// AI answers: a small subset of Markdown, and [3] becomes a button that opens result 3
function inline(text) {
  return text.split(/(\*\*[^*]+\*\*|\[\d+(?:\s*,\s*\d+)*\])/).map(part => {
    if (/^\*\*/.test(part)) return h("strong", {}, part.slice(2, -2));
    if (/^\[\d/.test(part)) return part.match(/\d+/g).map((n, i) => [i ? ", " : "", btn("ref", `[${n}]`, () => { const p = S.data.results[n - 1]; if (p) pick(idOf(p)); }, {"aria-label": `Open result ${n}`})]);
    return part;
  });
}
function said(text) {
  return h("div", {class: "said"}, text.split(/\n\s*\n/).map(block => {
    const lines = block.split("\n").filter(l => l.trim());
    return lines.length && lines.every(l => /^\s*([-*]|\d+\.)\s/.test(l)) ? h("ul", {}, lines.map(l => h("li", {}, inline(l.replace(/^\s*([-*]|\d+\.)\s+/, "")))))
      : h("p", {}, inline(block.replace(/^#+\s*/, "")));
  }));
}
const aiBody = () => ({provider: ai.provider, key: ai.key, model: ai.model, papers: S.data.results.slice(0, 15)});
async function askAI(question) {
  const mine = ai.log, data = S.data;
  if (question) mine.push({role: "user", content: question});
  ai.busy = true; drawPane();
  try {
    if (question) mine.push({role: "assistant", content: (await api("ai/chat", {...aiBody(), messages: mine.filter(m => !m.summary)})).text});
    else { const r = await api("ai/summary", aiBody()); mine.push({role: "assistant", content: r.text, summary: true}); if (S.data === data) ai.questions = r.questions; }
  } catch (e) { mine.push({role: "assistant", content: e.message, summary: true}); }
  ai.busy = false; if (S.data === data && S.pane === "ask") { drawPane(); const p = $(".pane"); p.scrollTop = p.scrollHeight; }
}
function askPanel() {
  const label = (cfg.providers.find(p => p.id === ai.provider) || {}).label;
  if (!ai.key) return h("div", {class: "panel"}, h("h2", {}, "Ask about these results"),
    h("p", {}, "An AI model can summarize the results and answer questions using only their abstracts. It runs with your own key from Google, Anthropic, OpenAI or another provider."),
    h("div", {}, btn("btn main", "Add your key", settingsSheet)));
  const box = h("textarea", {rows: 3, id: "ask", placeholder: "What do these papers disagree on?",
    onkeydown: e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } }});
  const send = () => { const t = box.value.trim(); if (t && !ai.busy) askAI(t); };
  return h("div", {class: "panel"}, h("h2", {}, "Ask about these results"),
    h("p", {class: "muted"}, `Answers come from ${label} and use only the first ${Math.min(15, S.data.results.length)} abstracts. Numbers open the result.`),
    ai.log.map(m => m.role === "user" ? h("p", {class: "said you"}, m.content) : said(m.content)),
    ai.busy ? h("p", {class: "muted", role: "status"}, "Reading the abstracts…") : null,
    !ai.busy && ai.questions.length ? h("div", {class: "stack"}, ai.questions.filter(q => !ai.log.some(m => m.content === q)).map(q => btn("link", q, () => askAI(q)))) : null,
    h("label", {for: "ask", class: "sr"}, "Your question"), box,
    h("div", {class: "links"}, btn("btn main", "Ask", send, {disabled: ai.busy}), ai.log.length ? null : btn("btn", "Summarize the results", () => askAI(), {disabled: ai.busy})));
}

// ---------------------------------------------------------------- the map
let lmap = null, info = null, layers = null, pins = [], toLL, fromLL, labelSets, fitted = null;
function script(src) { return new Promise((ok, no) => { document.head.append(h("link", {rel: "stylesheet", href: "/map/static/leaflet.css"}), Object.assign(document.createElement("script"), {src, onload: ok, onerror: no})); }); }
function dropMap() { if (lmap) { lmap.remove(); lmap = null; layers = null; pins = []; fitted = null; } }
async function drawMap() {
  if (!(S.onmap || S.view === "explore")) return;
  const el = $(".map");
  if (!lmap) {
    try {
      if (!window.L) await (script.once = script.once || script("/map/static/leaflet.js"));
      info = info || await fetch("/v1/map").then(r => r.ok ? r.json() : Promise.reject());
    } catch (e) { script.once = null; toast("The map is not available right now."); if (S.view === "results") setView(false); else goHome(); return; }
    if (lmap || !el.isConnected) return;
    startMap(el);
  }
  lmap.invalidateSize();
  if (fitted !== S.data || S.view === "explore") place();
}
function startMap(el) {
  const Z = info.max_zoom, w = info.world, W = info.tile * 2 ** Z;
  lmap = L.map(el, {crs: L.CRS.Simple, minZoom: 0, maxZoom: Z + 2, zoomSnap: .5, attributionControl: false, zoomControl: false});
  L.control.zoom({position: "bottomright"}).addTo(lmap);
  toLL = (x, y) => lmap.unproject([(x - w.x0) / w.size * W, (1 - (y - w.y0) / w.size) * W], Z);
  fromLL = ll => { const p = lmap.project(ll, Z); return [w.x0 + p.x / W * w.size, w.y0 + (1 - p.y / W) * w.size]; };
  const world = L.latLngBounds(lmap.unproject([0, W], Z), lmap.unproject([W, 0], Z));
  L.tileLayer(info.tiles, {maxNativeZoom: Z, maxZoom: Z + 2, bounds: world, noWrap: true}).addTo(lmap);
  lmap.setMaxBounds(world.pad(.6)); lmap.setView(world.getCenter(), 2);
  labelSets = {}; layers = {labels: L.layerGroup().addTo(lmap), pins: L.layerGroup().addTo(lmap)};
  for (const level of ["coarse", "fine"]) labelSets[level] = (info.labels[level] || []).slice().sort((a, b) => b.n - a.n).map(l => {
    const lines = String(l.text).split("\n"), span = h("span", {}, lines.map((t, i) => i ? [h("br"), t] : t));
    return {ll: toLL(l.x, l.y), w: Math.max(...lines.map(t => t.length)) * 7 + 12, h: lines.length * 17 + 6,
            m: L.marker(toLL(l.x, l.y), {interactive: false, keyboard: false, icon: L.divIcon({className: "lbl", iconSize: null, html: span})})};
  });
  lmap.on("zoomend", () => { spread(); labels(); }); lmap.on("click", e => spot(e.latlng));
  new ResizeObserver(() => lmap && lmap.invalidateSize()).observe(el);
}
function place() {
  layers.pins.clearLayers(); pins = []; fitted = S.data;
  const at = [], shownRows = S.view === "explore" ? [] : rows();
  for (const p of shownRows) if (p.map_xy) {
    const id = idOf(p), ll = toLL(...p.map_xy); at.push(ll);
    const m = L.marker(ll, {riseOnHover: true, title: `${p.n}. ${p.show.title}`, alt: `Result ${p.n}`, icon: L.divIcon({className: "", iconSize: [28, 28], iconAnchor: [14, 14], html: h("div", {class: "pin"}, p.n)})})
      .on("click", () => pick(id)).addTo(layers.pins);
    pins.push({id, ll, m});
  }
  const q = S.view === "results" && S.data && S.data.query_map_xy;
  if (S.view === "explore" || !at.length) {
    const b = L.latLngBounds((info.labels.coarse || []).map(l => toLL(l.x, l.y))); lmap.setView(b.getCenter(), lmap.getBoundsZoom(b, true));
  } else {
    const wide = !small();
    lmap.fitBounds(L.latLngBounds(at).pad(.25), {maxZoom: 6, animate: false, paddingTopLeft: [wide ? 470 : 24, 40], paddingBottomRight: [40, 40]});
    if (q && !pins.some(p => lmap.latLngToLayerPoint(p.ll).distanceTo(lmap.latLngToLayerPoint(toLL(...q))) < 4)) pins.query = toLL(...q);
  }
  spread(); labels(); markPins();
}
function spread() {                                // pins sit at their true places, nudged apart when they would overlap
  const pts = pins.map(p => lmap.latLngToLayerPoint(p.ll)), true_ = pts.map(p => p.clone());
  for (let round = 0; round < 60; round++) {
    let moved = false;
    for (let i = 0; i < pts.length; i++) for (let j = i + 1; j < pts.length; j++) {
      let dx = pts[j].x - pts[i].x, dy = pts[j].y - pts[i].y, d = Math.hypot(dx, dy);
      if (d >= 32) continue;
      if (d < .01) { const a = (i * 7 + j) * 2.4; dx = Math.cos(a); dy = Math.sin(a); d = 1; }
      const push = (32 - Math.min(d, 32)) / 2 + .2; moved = true;
      pts[i].x -= dx / d * push; pts[i].y -= dy / d * push; pts[j].x += dx / d * push; pts[j].y += dy / d * push;
    }
    if (!moved) break;
  }
  pins.forEach((p, i) => p.m.setLatLng(true_[i].distanceTo(pts[i]) < 1 ? p.ll : lmap.layerPointToLatLng(pts[i])));
}
function labels() {
  const z = lmap.getZoom(), taken = pins.map(p => { const q = lmap.project(p.m.getLatLng(), z); return [q.x - 16, q.y - 16, q.x + 16, q.y + 16]; });
  layers.labels.clearLayers();
  for (const l of labelSets[z >= 4 ? "fine" : "coarse"]) {
    const p = lmap.project(l.ll, z), b = [p.x - l.w / 2, p.y - l.h / 2, p.x + l.w / 2, p.y + l.h / 2];
    if (taken.some(t => b[0] < t[2] && b[2] > t[0] && b[1] < t[3] && b[3] > t[1])) continue;
    taken.push(b); layers.labels.addLayer(l.m);
  }
}
function markPins() {
  for (const p of pins) { const el = p.m.getElement(), on = S.open && p.id === S.sel; if (el) $(".pin", el).classList.toggle("on", on); p.m.setZIndexOffset(on ? 1000 : 0); }
}
async function spot(ll) {
  const [x, y] = fromLL(ll), pop = L.popup({maxWidth: 340}).setLatLng(ll).setContent(h("div", {}, "Looking up papers here…")).openOn(lmap);
  try {
    const r = await fetch(`/v1/map/nearby?x=${x.toFixed(4)}&y=${y.toFixed(4)}&k=8`);
    if (!r.ok) throw new Error(r.status === 429 ? "Too many lookups at once. Wait a few seconds and click again." : "This spot could not be looked up. Try again in a moment.");
    const ps = (await r.json()).papers || [], refs = ps.map(p => p.ref).filter(Boolean).slice(0, 5);
    pop.setContent(!ps.length ? h("div", {}, "No papers here. Try a brighter area.") : h("div", {class: "spot"}, h("strong", {}, "Papers at this spot"),
      h("ol", {}, ps.map(p => h("li", {}, out(p.url, p.title) || p.title, h("div", {class: "muted"}, [cfg.names[p.source] || p.source, p.year].filter(Boolean).join(", "))))),
      refs.length ? btn("btn main", "Find papers like these", () => { lmap.closePopup(); S.onmap = true; similar(refs); }) : null));
  } catch (e) { pop.setContent(h("div", {}, /^(Too|This)/.test(e.message) ? e.message : "This spot could not be looked up. Try again in a moment.")); }
}

// ---------------------------------------------------------------- side sheet: history, alerts, settings, library, about
function sheet(title, ...body) {
  const d = $("#sheet");
  d.replaceChildren(h("div", {class: "sheet-head"}, h("h2", {id: "sheet-title"}, title), btn("quiet", "Close", () => d.close())), h("div", {class: "sheet-body"}, body));
  if (!d.open) d.showModal();
}
function names(list) {
  const s = cfg.scopes.find(s => s.sources.length === (list || []).length && s.sources.every(x => list.includes(x)));
  return s ? s.name : (list || []).map(x => cfg.names[x] || x).join(", ") || "Papers";
}
function again(e) {                                // a saved search, with its databases and filters
  $("#sheet").close();
  const list = e.sources && e.sources.length ? e.sources : null;
  const s = list ? cfg.scopes.find(s => list.every(x => s.sources.includes(x))) : null;
  S.scope = (s || cfg.scopes[0]).name;
  const known = cfg.scopes.flatMap(x => x.sources);
  S.f = {...blank(), from: (e.start || "").slice(0, 4), to: (e.end || "").slice(0, 4), method: e.method || "", res: e.res || "", kind: e.kind || "", samples: e.samples || "", free: !!e.free,
         off: s && list.some(x => known.includes(x)) ? s.sources.filter(x => !list.includes(x)) : []};
  if (absent(e.kind)) { toast(ABSENT); return; }
  tidy(); search(e.q);
}
function historySheet() {
  const all = prefs().history || [];
  if (prefs().history_on === false) return sheet("History", h("p", {}, "Search history is off."), h("div", {}, btn("btn", "Turn it on", () => { save({history_on: true}); historySheet(); })));
  if (!all.length) return sheet("History", h("p", {}, "Your searches will be listed here. They are kept only in this browser."));
  const box = h("div", {class: "stack"});
  const draw = f => box.replaceChildren(...all.filter(e => !f || e.q.toLowerCase().includes(f.toLowerCase())).map(e => h("div", {class: "saved"},
    btn("q", e.q.length > 220 ? e.q.slice(0, 220) + "…" : e.q, () => again(e)),
    h("span", {class: "muted"}, [names(e.sources), e.start || e.end ? `published ${(e.start || "").slice(0, 4) || "any year"} to ${(e.end || "").slice(0, 4) || "today"}` : "", day(e.t)].filter(Boolean).join(", ")),
    h("div", {class: "acts"}, btn("link", "Remove", () => { save({history: (prefs().history || []).filter(x => x.q !== e.q)}); historySheet(); })))));
  draw("");
  sheet("History", h("p", {class: "muted"}, "Kept only in this browser."), h("label", {class: "stack"}, h("span", {}, "Find in your searches"), h("input", {type: "search", oninput: e => draw(e.target.value)})),
    box, h("div", {}, btn("btn", "Clear history", () => { save({history: []}); historySheet(); })));
}
const CLOSE = {focused: ["Focused", "Only the closest matches."], balanced: ["Balanced", "Close matches. A good default."], broad: ["Broad", "Anything clearly related. Can be several papers a day for busy topics."]};
function alertSheet() {
  let level = "balanced";
  const go = btn("btn main", "Create alert", async () => {
    go.disabled = true; go.textContent = "Creating…";
    try {
      const r = await api("alerts", {query: S.q.slice(0, 2000), sources: sources(), sensitivity: level});
      save({alerts: [{token: r.token, query: S.q.slice(0, 500), sources: sources(), sensitivity: level, created: new Date().toISOString().slice(0, 16), feed_url: r.feed_url}, ...(prefs().alerts || [])]});
      sheet("Alert created", h("p", {}, "Paste this link into your feed reader (Feedly, Inoreader, Thunderbird, Outlook, Slack)."), h("div", {class: "feed"}, r.feed_url), h("div", {}, btn("btn main", "Copy link", () => copy(r.feed_url, "Link copied"))),
        h("p", {class: "muted"}, `Expect about ${r.per_month_estimate || 0} papers a month. ${r.seeded || 0} recent ones are already in the feed. Manage it under Alerts.`));
    } catch (e) { go.disabled = false; go.textContent = "Create alert"; err.textContent = e.message; }
  });
  const err = h("p", {class: "bad", role: "alert"});
  sheet("Create alert", h("p", {}, "Get new papers that match ", h("strong", {}, "“" + S.q.slice(0, 200) + "”"), " as a private feed, checked every night."),
    activeFilters() ? h("p", {class: "muted"}, "An alert uses your question and databases. Years and other filters do not apply to it.") : null,
    h("div", {role: "radiogroup", "aria-label": "How close should they be?"}, Object.entries(CLOSE).map(([k, [t, d]]) => h("label", {class: "check"}, h("input", {type: "radio", name: "level", checked: k === level, onchange: () => { level = k; }}), h("span", {}, t, h("small", {}, d))))),
    h("div", {}, go), err);
}
function alertsSheet() {
  const mine = prefs().alerts || [];
  const forget = t => { save({alerts: (prefs().alerts || []).filter(a => a.token !== t)}); alertsSheet(); };
  const link = h("input", {type: "text", placeholder: "https://…/feed.xml"}), err = h("p", {class: "bad", role: "alert"});
  sheet("Alerts", h("p", {class: "muted"}, "Each alert is a private feed of new papers, checked every night. Anyone with its link can read it. Alerts nobody reads for 6 months are removed."),
    S.view === "results" && S.kind === "search" ? h("div", {}, btn("btn main", "Create alert for this search", alertSheet)) : null,
    mine.length ? null : h("p", {}, "No alerts yet. ", S.view === "results" ? "" : "Search for something first, then come back here."),
    mine.map(a => {
      const news = h("div", {}, h("p", {class: "muted"}, "Loading…"));
      api("alerts/" + a.token).then(i => news.replaceChildren(i.items.length ? h("ul", {}, i.items.slice(0, 5).map(p => h("li", {}, out(p.url || (p.doi ? "https://doi.org/" + p.doi : ""), p.title) || p.title))) : h("p", {class: "muted"}, "No new papers yet.")),
        e => news.replaceChildren(h("p", {class: "bad"}, e.status === 404 ? "This alert no longer exists." : e.message), e.status === 404 ? btn("link", "Remove from this list", () => forget(a.token)) : ""));
      return h("div", {class: "saved"}, btn("q", a.query, () => again({q: a.query, sources: a.sources})), h("span", {class: "muted"}, [(CLOSE[a.sensitivity] || [""])[0], names(a.sources), "since " + day(a.created)].filter(Boolean).join(", ")), news,
        h("div", {class: "acts"}, btn("link", "Copy feed link", () => copy(a.feed_url, "Link copied")),
          btn("link", "Delete alert", async e => { const b = e.target; if (b.dataset.sure !== "1") { b.dataset.sure = "1"; b.textContent = "Delete for good?"; return; }
            try { await api("alerts/" + a.token, null, "DELETE"); } catch (x) { if (x.status !== 404) { toast(x.message); return; } } forget(a.token); toast("Alert deleted"); })));
    }),
    h("h3", {}, "Add an alert from another device"), h("label", {class: "stack"}, h("span", {}, "Its feed link"), link),
    h("div", {}, btn("btn", "Add alert", async () => {
      const m = link.value.trim().match(/([A-Za-z0-9_-]{16,64})(?:\/feed\.xml)?\/?$/);
      if (!m) { err.textContent = "That does not look like an alert's feed link."; return; }
      if (mine.some(a => a.token === m[1])) { err.textContent = "That alert is already in your list."; return; }
      try { const i = await api("alerts/" + m[1]); save({alerts: [{token: m[1], query: i.query, sources: i.sources, sensitivity: i.sensitivity, created: new Date(i.created * 1000).toISOString().slice(0, 16), feed_url: i.feed_url}, ...mine]}); alertsSheet(); }
      catch (e) { err.textContent = e.status === 404 ? "No alert with that link exists." : e.message; }
    })), err);
}
function settingsSheet() {
  const p = prefs(), chosenProvider = () => cfg.providers.find(x => x.id === ai.provider) || {label: "", url: "", note: "", model: ""};
  const check = (label, note, on, change) => h("label", {class: "check"}, h("input", {type: "checkbox", checked: on, onchange: e => change(e.target.checked)}), h("span", {}, label, h("small", {}, note)));
  const aiBox = h("div", {class: "stack"});
  const drawAI = () => {
    const c = chosenProvider(), key = h("input", {type: "password", autocomplete: "off", value: ai.key, onchange: async e => {
      ai.key = e.target.value.trim(); ai.model = c.model; ai.models = [];
      if (ai.key.length >= 8) { try { ai.models = (await api("ai/models", {provider: ai.provider, key: ai.key})).models; } catch (x) { toast(x.message); } }
      drawAI(); }});
    aiBox.replaceChildren(h("label", {class: "stack"}, h("span", {}, "Provider"), h("select", {onchange: e => { ai.provider = e.target.value; ai.key = ""; ai.model = ""; ai.models = []; drawAI(); }}, cfg.providers.map(x => h("option", {value: x.id, selected: x.id === ai.provider}, x.label)))),
      h("label", {class: "stack"}, h("span", {}, "Your API key"), key), h("small", {class: "muted"}, c.note ? c.note + " " : "", out(c.url, `Get a ${c.label} key`)),
      ai.key ? h("label", {class: "stack"}, h("span", {}, "Model"), h("input", {type: "text", list: "models", value: ai.model || c.model, onchange: e => { ai.model = e.target.value.trim(); }}), h("datalist", {id: "models"}, ai.models.map(m => h("option", {value: m})))) : "",
      h("small", {class: "muted"}, `The titles and abstracts of your results are sent to ${c.label}. The key is used only while this page is open and is not stored.`));
  };
  drawAI();
  sheet("Settings", h("label", {class: "stack"}, h("span", {}, "Citation style"), h("select", {onchange: e => { save({cite_style: e.target.value}); drawPane(); }}, cfg.styles.map(s => h("option", {value: s, selected: s === style()}, s)))),
    check("Simple view", "Only the question box to start, and only the list and the paper in the results.", simple(), v => { save({simple: v}); render(); }),
    check("Precise ranking", "A biomedical model re-reads the best matches with your question. Adds about half a second.", !!p.precise, v => save({precise: v})),
    check("Keep my search history", "Your last 100 searches, only in this browser.", p.history_on !== false, v => save(v ? {history_on: true} : {history_on: false, history: []})),
    h("h3", {}, "AI summaries and questions"), aiBox);
  $("#sheet").onclose = () => { $("#sheet").onclose = null; if (S.pane === "ask") drawPane(); };
}
function librarySheet() {
  const text = h("textarea", {rows: 6, placeholder: "10.1038/s41586-020-2012-7\n32015507"}), err = h("p", {class: "bad", role: "alert"});
  sheet("Start from your library", h("p", {}, "Add an export from Zotero, EndNote, Mendeley or PubMed, or paste DOIs and PubMed ids. You get papers like yours, grouped by theme, that you do not have yet."),
    h("label", {class: "stack"}, h("span", {}, "File (BibTeX, RIS, .nbib or CSV)"), h("input", {type: "file", accept: ".bib,.ris,.nbib,.txt,.csv,.enw", onchange: async e => { const f = e.target.files[0]; if (!f) return; if (f.size > 4.5e6) { err.textContent = "This file is over 4.5 MB. Export a smaller part of your library."; return; } err.textContent = ""; text.value = await f.text(); }})),
    h("label", {class: "stack"}, h("span", {}, "Or one id per line"), text),
    h("div", {}, btn("btn main", "Find papers like these", () => { if (!/\d{4,}/.test(text.value)) { err.textContent = "Add a file or paste at least one DOI or PubMed id."; return; } library = text.value; libraries.set(++libraryNo, library); S.scope = "Papers"; S.kind = "library"; S.refs = []; S.top = 20; S.f = blank(); $("#sheet").close(); run(); })), err,
    h("p", {class: "muted"}, "The list is used for this search and not stored."));
}
function aboutSheet() {
  sheet("About", h("p", {}, `Manuscript Search finds ${cfg.kinds} by meaning, not keywords. It reads your question, compares it with every record and shows the closest ones.`),
    h("p", {}, "Built by Dawid Zyla at the ", out("https://zylalab.org", "Zyla Lab"), ". Not affiliated with PubMed, bioRxiv, medRxiv, arXiv, ClinicalTrials.gov, wwPDB, EMDB, UniProt or any funder."),
    h("p", {}, "Search from your own code or from an AI assistant such as Claude: ", h("a", {href: "/developers"}, "API and MCP guide"), " (", h("a", {href: "/signup"}, "get a free API key"), "). ", out("https://www.buymeacoffee.com/dzyla", "Support the server costs"), "."),
    h("h3", {}, "Last updated"), h("ul", {}, Object.entries(cfg.updated).filter(([, d]) => d).map(([s, d]) => h("li", {}, `${cfg.names[s] || s}: ${day(d)}`))));
}

// ---------------------------------------------------------------- start
addEventListener("popstate", () => { $("#sheet").open && $("#sheet").close(); fromAddress(); });
addEventListener("keydown", e => { if (e.key === "/" && !/INPUT|TEXTAREA|SELECT/.test(document.activeElement.tagName) && !$("#sheet").open) { const q = $("#q2") || $("#q"); if (q) { e.preventDefault(); q.focus(); q.select(); } } });
$("#sheet").addEventListener("click", e => { if (e.target === e.currentTarget) e.currentTarget.close(); });
(async () => {
  try { cfg = await api("config"); } catch (e) { toast(e.message); }
  if (!cfg.scopes.length) cfg.scopes = [{name: "Papers", sources: ["PubMed"], examples: [], note: ""}];
  fromAddress();
})();
