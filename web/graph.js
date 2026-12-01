// Book graph page. Loads the precomputed variants from graph-data/ (built by graph/export.py) and drives
// the drawing in graph-draw.js. The URL (?model=&measure=&arrange=lcc&shapes=0&book=) is the single
// source of truth for what's on screen.

const DATA = "graph-data/";
const LCC_FILE = "lcc-itself-reference";
const N_COLORS = 8; // the 8 biggest classes get a color token each, the rest share --class-other (more is hard to tell apart)

// Display names and a short note on where each method comes from and how it works. Keys are the model and
// measure names in index.json.
const MODELS = {
  "bge-m3": ["BGE-M3", "Our search model. Trained on query and passage pairs in over 100 languages."],
  "mpnet-ml": ["Multilingual MPNet", "From Sentence Transformers. MPNet taught to place a sentence and its translations in the same spot."],
  "TF-IDF word overlap": ["TF-IDF", "Books are close if they share similar words."],
  "LCC": ["LCC categories", "Books are close if their call numbers share more levels, like D, then DS, then a number range."],
};
const MEASURES = {
  "Cosine": "Two books are close if their vectors point the same way.",
  "Shared neighbors": "Two books are close if the same books surround them.",
};

const $ = (id) => document.getElementById(id);
const state = { index: null, graphs: {}, hover: -1, highlight: "", lang: "", query: "", colorOf: {}, colorVar: {}, langOrder: [] };

function h(tag, props = {}, ...kids) {
  const el = document.createElement(tag);
  Object.assign(el, props);
  el.append(...kids.flat().filter((k) => k != null && k !== false));
  return el;
}

// ---- URL state ----
// Read on every dot of every redraw (through shapeOf), so it's cached until the URL or the data changes.
let paramsCache = {};

function params() {
  if (paramsCache.search === location.search && paramsCache.index === state.index) return paramsCache.value;
  const p = new URLSearchParams(location.search);
  const book = state.index?.books.findIndex((b) => String(b.id) === p.get("book")) ?? -1;
  const value = Object.freeze({ model: p.get("model") || "", measure: p.get("measure") || "",
                                arrange: p.get("arrange") || "", shapes: p.get("shapes") !== "0", book });
  paramsCache = { search: location.search, index: state.index, value };
  return value;
}

function setParams(next, { animate = true } = {}) {
  const p = { ...params(), ...next };
  const q = new URLSearchParams();
  if (p.model) q.set("model", p.model);
  if (p.measure) q.set("measure", p.measure);
  if (p.arrange) q.set("arrange", p.arrange);
  if (!p.shapes) q.set("shapes", "0");
  if (p.book >= 0) q.set("book", state.index.books[p.book].id);
  history.replaceState(null, "", `${location.pathname}?${q}`);
  render(animate);
}

// ---- data ----
async function loadGraph(file) {
  state.graphs[file] ||= await (await fetch(`${DATA}${file}.json`)).json();
  return state.graphs[file];
}

function current() {
  const { model, measure } = params();
  const all = state.index.variants.filter((v) => v.file !== LCC_FILE);
  const models = [...new Set(all.map((v) => v.model))];
  const m = models.includes(model) ? model : models[0];
  const options = all.filter((v) => v.model === m);
  return { models, model: m, options, variant: options.find((v) => v.measure === measure) || options[0] };
}

const book = (i) => state.index.books[i];
const classOf = (i) => book(i).classes[0] || "";
const className = (c) => state.index.classes[c] || c;
const langName = (l) => state.index.languages?.[l] || l;
// Colors show LCC; shapes show language (one shape per language, on by default when there's more than one).
const shapesOn = () => params().shapes && state.langOrder.length > 1;
// Short names for map labels: "Philosophy. Psychology. Religion" -> "Philosophy".
// E and F get their own: cutting at the first ". " would leave "U.S".
const SHORT_NAMES = { E: "U.S. History", F: "Local U.S., Latin America" };
const shortName = (c) => SHORT_NAMES[c] || className(c).split(". ")[0].split(" and ")[0];
const modelName = (m) => MODELS[m]?.[0] || m;
// "MPNet, shared neighbors"; acronyms like CSLS keep their capitals
const lowerFirst = (s) => (/^[A-Z][a-z]/.test(s) ? s[0].toLowerCase() + s.slice(1) : s);
const variantName = (v) => (v.file === LCC_FILE || !MEASURES[v.measure] ? modelName(v.model) : `${modelName(v.model)}, ${lowerFirst(v.measure)}`);
const explain = (v) => [MODELS[v.model]?.[1], MEASURES[v.measure]].filter(Boolean).join(" ");

function matches(i) {
  if (!state.query) return true;
  const b = book(i);
  return b.title.toLowerCase().includes(state.query) || (b.author || "").toLowerCase().includes(state.query);
}

// ---- views ----
const viewOpts = {
  colorOf: (i) => state.colorOf[classOf(i)] || state.colorOf[""],
  shapeOf: (i) => (shapesOn() ? state.langOrder.indexOf(book(i).lang) : -1),
  classOf,
  langOf: (i) => book(i).lang,
  titleOf: (i) => book(i).title,
  classLabel: shortName,
  matches,
  linkedState: () => ({ hover: state.hover, selected: params().book, highlight: state.highlight, lang: state.lang }),
  onHover(i, e) {
    if (i !== state.hover) {
      state.hover = i;
      view.requestDraw();
    }
    showBookTip(i, e);
  },
  onSelect(i) {
    select(i === params().book ? -1 : i);
  },
};
const view = new GraphView($("canvas-main"), viewOpts);

function select(i, { fly = false } = {}) {
  setParams({ book: i }, { animate: false });
  if (fly && i >= 0) view.focusOn(i);
}

// ---- floating tip (books on the map, rows of the leaderboard) ----
function tip() {
  return $("tip") || document.body.appendChild(h("div", { id: "tip", className: "graph-tip", hidden: true }));
}

function placeTip(el, x, y) {
  el.hidden = false;
  el.style.left = `${Math.min(x + 14, document.documentElement.clientWidth - el.offsetWidth - 8)}px`;
  el.style.top = `${y + 14}px`;
}

function showBookTip(i, e) {
  const el = tip();
  if (i < 0 || params().book >= 0 || !e) {
    el.hidden = true;
    return;
  }
  el.replaceChildren(h("strong", { textContent: book(i).title }),
    h("span", { textContent: [book(i).author, langName(book(i).lang)].filter(Boolean).join(", ") }),
    h("span", { textContent: book(i).classes.map((c) => `${className(c)} (${c})`).join(", ") || "No class" }));
  placeTip(el, e.pageX, e.pageY);
}

// ---- controls ----
function renderControls(cur) {
  const p = params();
  $("model").replaceChildren(...cur.models.map((m) =>
    h("option", { value: m, textContent: modelName(m), selected: m === cur.model })));
  $("measure").replaceChildren(...cur.options.map((v) =>
    h("option", { value: v.measure, textContent: v.measure, selected: v === cur.variant })));
  $("measure").disabled = cur.options.length < 2;
  $("model-tip").replaceChildren(h("strong", { textContent: modelName(cur.model) }), h("span", { textContent: MODELS[cur.model]?.[1] || "" }));
  $("measure-tip").replaceChildren(h("strong", { textContent: cur.variant.measure }), h("span", { textContent: MEASURES[cur.variant.measure] || "" }));
  $("arrange-model").setAttribute("aria-pressed", String(p.arrange !== "lcc"));
  $("arrange-lcc").setAttribute("aria-pressed", String(p.arrange === "lcc"));
  $("shapes").hidden = state.langOrder.length < 2;
  $("shapes").setAttribute("aria-pressed", String(p.shapes));
  $("shapes").classList.toggle("is-active", p.shapes);
  // Which shape is which language, on the map itself so it stays visible with a book selected. Clicking a
  // language fades the others, the same way the class legend does (both can be on at once).
  $("lang-key").hidden = !shapesOn();
  renderLangKey();
  $("kicker-main").textContent = p.arrange === "lcc" ? "Grouped by LCC, links from" : "Grouped by";
  $("caption-main").textContent = variantName(cur.variant);
}

function renderLangKey() {
  const counts = {};
  for (const b of state.index.books) counts[b.lang] = (counts[b.lang] || 0) + 1;
  $("lang-key").replaceChildren(...state.langOrder.map((l) => {
    const btn = h("button", { type: "button", className: "graph-lang-item", ariaPressed: String(state.lang === l) },
      shapeIcon(l), h("span", { textContent: langName(l) }), h("span", { className: "graph-count", textContent: counts[l] || 0 }));
    btn.addEventListener("click", () => {
      state.lang = state.lang === l ? "" : l;
      renderLangKey();
      view.draw();
    });
    return h("li", {}, btn);
  }));
}

function wireControls() {
  $("model").addEventListener("change", (e) => setParams({ model: e.target.value, measure: "" }));
  $("measure").addEventListener("change", (e) => setParams({ measure: e.target.value }));
  $("arrange-model").addEventListener("click", () => setParams({ arrange: "" }));
  $("arrange-lcc").addEventListener("click", () => setParams({ arrange: "lcc" }));
  $("shapes").addEventListener("click", () => {
    if (params().shapes) state.lang = ""; // the key hides with the shapes, so its highlight goes too
    setParams({ shapes: !params().shapes }, { animate: false });
  });
  $("find").addEventListener("input", (e) => {
    state.query = e.target.value.trim().toLowerCase();
    const n = state.query ? state.index.books.filter((_, i) => matches(i)).length : 0;
    $("find-count").textContent = state.query ? (n ? `${n} match${n === 1 ? "" : "es"}` : "No match") : "";
    if (params().book >= 0) select(-1); // a selected book would hide the matches
    else view.draw();
  });
  $("controls").addEventListener("submit", (e) => {
    e.preventDefault();
    const i = state.index.books.findIndex((_, j) => state.query && matches(j));
    if (i >= 0) select(i, { fly: true });
  });
  document.querySelectorAll("[data-zoom]").forEach((btn) => btn.addEventListener("click", () => {
    const z = btn.dataset.zoom;
    if (z === "reset") view.reset();
    else view.zoomBy(z === "in" ? 1.5 : 1 / 1.5);
  }));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && params().book >= 0) select(-1);
  });
}

// ---- side panel ----
function dot(c) {
  const el = h("span", { className: "graph-dot" });
  el.style.background = `var(${state.colorVar[c] || "--class-other"})`;
  return el;
}

function meter(value, text) {
  const fill = h("span", { className: "graph-meter-fill" });
  fill.style.width = `${value * 100}%`;
  return h("li", {}, h("span", { className: "graph-meter-value", textContent: `${Math.round(value * 100)}%` }),
    h("span", { className: "graph-meter-text", textContent: ` ${text}` }), h("span", { className: "graph-meter" }, fill));
}

// A shape next to a language name, as drawn on the map when zoomed in.
// colorVar: a class token to fill it with, as on the map (the key leaves it out and stays neutral)
function shapeIcon(lang, colorVar) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "graph-shape");
  svg.setAttribute("viewBox", "-7 -7 14 14");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", shapePath(state.langOrder.indexOf(lang), 60));
  if (colorVar) path.style.fill = `var(${colorVar})`;
  svg.append(path);
  return svg;
}

function legendItem(key, mark, text, count) {
  const btn = h("button", { type: "button", className: "graph-legend-item", ariaPressed: String(state.highlight === key) },
    mark, h("span", { textContent: text }), h("span", { className: "graph-count", textContent: count }));
  btn.addEventListener("click", () => {
    state.highlight = state.highlight === key ? "" : key;
    renderSide();
    view.draw();
  });
  return h("li", {}, btn);
}

function renderOverview(variant) {
  const counts = {};
  for (const b of state.index.books) for (const c of b.classes) counts[c] = (counts[c] || 0) + 1;
  const order = Object.keys(counts).sort((a, b) => counts[b] - counts[a]);
  return [
    h("h2", { className: "graph-side-head", textContent: "Match with LCC" }),
    h("ul", { className: "graph-meters" },
      variant.scores.p10_class != null ? meter(variant.scores.p10_class, "of a book's 10 closest books share its class") : null,
      variant.scores.p10_sub != null ? meter(variant.scores.p10_sub, "share its subclass") : null),
    h("h2", { className: "graph-side-head", textContent: "LCC categories" }),
    h("ul", { className: "graph-legend" }, order.map((c) => legendItem(c, dot(c), `${className(c)} (${c})`, counts[c]))),
  ];
}

function renderBook(i, variant) {
  const b = book(i);
  const nb = state.graphs[variant.file].nb[i];
  const lccNb = new Set(state.graphs[LCC_FILE]?.nb[i] || []);
  const shared = (j) => book(j).classes.some((c) => b.classes.includes(c));
  const otherLang = (j) => book(j).lang !== b.lang;
  // The class it shares with the picked book if any, else its own first one
  const classFor = (j) => book(j).classes.find((c) => b.classes.includes(c)) || classOf(j);
  const mark = (j) => (shapesOn() ? shapeIcon(book(j).lang, state.colorVar[classOf(j)] || "--class-other") : dot(classOf(j)));
  const img = h("img", { src: b.cover, alt: "", loading: "lazy" });
  img.addEventListener("error", () => img.replaceWith(h("span", { className: "graph-cover-fallback", textContent: b.title[0] })));
  const close = h("button", { type: "button", className: "graph-close", ariaLabel: "Close", textContent: "×" });
  close.addEventListener("click", () => select(-1));
  const list = nb.map((j, k) => {
    const c = classFor(j);
    const btn = h("button", { type: "button", className: "graph-nb" },
      h("span", { className: "graph-nb-num", textContent: k + 1 }), mark(j),
      h("span", { className: "graph-nb-text" },
        h("span", { className: "graph-nb-title", textContent: book(j).title }),
        h("span", { className: "graph-nb-meta" },
          c ? h("span", { className: shared(j) ? "is-shared" : "", textContent: `${shortName(c)} (${c})` }) : null,
          book(j).lang ? h("span", { textContent: `in ${langName(book(j).lang)}` }) : null)));
    btn.addEventListener("click", () => select(j, { fly: true }));
    btn.addEventListener("pointerenter", () => { state.hover = j; view.requestDraw(); });
    btn.addEventListener("pointerleave", () => { state.hover = -1; view.requestDraw(); });
    return h("li", {}, btn);
  });
  return [
    h("div", { className: "graph-book" }, h("div", { className: "graph-cover" }, img),
      h("div", {}, h("h2", { className: "graph-book-title", textContent: b.title }),
        h("p", { className: "graph-book-author", textContent: [b.author, langName(b.lang)].filter(Boolean).join(", ") }),
        h("p", { className: "graph-book-classes" }, b.classes.map((c) => h("span", { className: "chip chip-class" }, dot(c), ` ${className(c)} (${c})`))),
        h("a", { className: "graph-open", href: `./?book=${b.id}`, textContent: "Open in search →" })),
      close),
    h("h3", { className: "graph-side-sub", textContent: "10 closest books" }),
    h("p", { className: "graph-side-stat",
      textContent: `${nb.filter(shared).length} of 10 share its LCC class. LCC itself would pick ${nb.filter((j) => lccNb.has(j)).length} of the same 10.${
        nb.some(otherLang) ? ` ${nb.filter(otherLang).length} are in another language.` : ""}` }),
    h("ol", { className: "graph-nbs" }, list),
  ];
}

function renderSide() {
  const cur = current();
  const i = params().book;
  $("side").replaceChildren(...(i >= 0 ? renderBook(i, cur.variant) : renderOverview(cur.variant)));
}

// ---- leaderboard ----
function renderBars(cur) {
  const rows = state.index.variants.filter((v) => v.scores.p10_class != null)
    .sort((a, b) => b.scores.p10_class - a.scores.p10_class);
  if (state.index.random) rows.push({ model: "Random", measure: "", scores: state.index.random, file: "" });
  $("bars").replaceChildren(...rows.map((v) => {
    const isRef = v.file === LCC_FILE || !v.file;
    const name = v.file ? variantName(v) : "Fully random links";
    const fill = h("span", { className: "graph-bar-fill" });
    fill.style.width = `${v.scores.p10_class * 100}%`;
    const row = h(isRef ? "div" : "button", { className: "graph-bar" + (isRef ? " is-reference" : "") },
      h("span", { className: "graph-bar-name", textContent: name }),
      h("span", { className: "graph-bar-track" }, fill),
      h("span", { className: "graph-bar-value", textContent: `${Math.round(v.scores.p10_class * 100)}%` }));
    const why = v.file ? explain(v) : "Each book linked to 10 books picked at random.";
    row.addEventListener("pointerenter", (e) => {
      tip().replaceChildren(h("strong", { textContent: name }), h("span", { textContent: why }));
      placeTip(tip(), e.pageX, e.pageY);
    });
    row.addEventListener("pointerleave", () => { tip().hidden = true; });
    if (v === cur.variant) row.setAttribute("aria-current", "true");
    if (!isRef) {
      row.type = "button";
      row.setAttribute("aria-description", why);
      row.addEventListener("click", () => {
        setParams({ model: v.model, measure: v.measure });
        $("stage").scrollIntoView({ behavior: "smooth", block: "start" });
      });
    }
    return h("li", {}, row);
  }));
}

// ---- render ----
async function render(animate = true) {
  const cur = current();
  const p = params();
  renderControls(cur);
  renderBars(cur);
  const [g, lcc] = await Promise.all([loadGraph(cur.variant.file), loadGraph(LCC_FILE)]);
  view.setData(p.arrange === "lcc" ? lcc.pos : g.pos, g.nb, animate);
  renderSide();
}

async function init() {
  try {
    state.index = await (await fetch(`${DATA}index.json`)).json();
  } catch {
    $("side").textContent = "Graph data isn't built yet. Run python graph/export.py.";
    return;
  }
  const counts = {};
  for (const b of state.index.books) for (const c of b.classes) counts[c] = (counts[c] || 0) + 1;
  const style = getComputedStyle(document.documentElement);
  Object.keys(counts).sort((a, b) => counts[b] - counts[a]).forEach((c, i) => {
    state.colorVar[c] = i < N_COLORS ? `--class-${i + 1}` : "--class-other";
    state.colorOf[c] = style.getPropertyValue(state.colorVar[c]).trim();
  });
  state.colorOf[""] = style.getPropertyValue("--class-other").trim();
  const langCounts = {};
  for (const b of state.index.books) langCounts[b.lang] = (langCounts[b.lang] || 0) + 1;
  state.langOrder = Object.keys(langCounts).filter(Boolean).sort((a, b) => langCounts[b] - langCounts[a]);
  wireControls();
  await render(false);
  if (params().book >= 0) view.focusOn(params().book);
}

init();
