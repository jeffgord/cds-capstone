// Gutenberg Semantic Search UI. Talks only to /api (contract in api/README.md).
// The URL (?q=&lang=&published=&book=) is the one source of truth for what's on screen: every action writes it,
// render() reads it, so back/forward and shared links always show the same thing.
"use strict";

const PAGE_SIZE = 10;
const RECENT_KEY = "gss.recent";
const RECENT_MAX = 6;
// Checked against the BGE-base index on 2026-11-15 and the bge-m3 index (English results) on 2026-11-29:
// each returns an on-topic top 3. Recheck whenever the index changes.
const EXAMPLES = [
  "peaceful diplomacy without military conflict",
  "daily life of pioneer settlers on the American frontier",
  "home remedies and herbal medicine",
  "women fighting for the right to vote",
];
// Each language in its own name, in that order. Only shown on a multilingual server (health.multilingual).
const LANGUAGE_NAMES = {
  de: "Deutsch", en: "English", es: "Español", fr: "Français",
  it: "Italiano", nl: "Nederlands", pt: "Português", fi: "Suomi", el: "Ελληνικά", zh: "中文",
};
// On a multilingual server: one English example swapped for Spanish, plus German, Chinese and Greek ones, so
// the home page shows that other languages and scripts work. Checked against the bge-m3 index (2026-11-29,
// Chinese and Greek 2026-12-01): each is detected as its language and returns an on-topic top 3 of different
// books. Recheck whenever the index changes.
const MULTILINGUAL_EXAMPLES = [
  "peaceful diplomacy without military conflict",
  "daily life of pioneer settlers on the American frontier",
  "women fighting for the right to vote",
  "la vida de los indios de América",
  "geschichte der philosophie",
  "道家思想",
  "η φιλοσοφία του Σωκράτους",
];
// A publication year range as the URL writes it: published=1850-1899, or -1799 / 1850- for open ends.
const PUBLISHED_RE = /^(\d{3,4})?-(\d{3,4})?$/;
const ROLE_PHRASE = {
  Editor: "edited by", Translator: "translated by", Illustrator: "illustrated by",
  Compiler: "compiled by", "Author of introduction, etc.": "introduction by",
};

const $ = (id) => document.getElementById(id);
const els = {
  form: $("search-form"), q: $("q"), recent: $("recent"), guide: $("guide"), examples: $("examples"),
  status: $("status"), section: $("results-section"), title: $("results-title"), results: $("results"),
  more: $("more"), filter: $("filter"), panel: $("panel"), panelBody: $("panel-body"),
};

// `lang` is the language picked in the menu (the URL's lang=, "" = none picked); `language` is the one the API
// used (null = all) and `detected` the one it detected in the query.
const state = {
  query: "", shelf: "", lcc: "", lang: "", published: "", lccLabel: "", language: null, detected: null,
  results: [], hasMore: false, health: null, searchToken: 0, bookToken: 0,
  years: { key: null, data: null },  // the date histogram's counts, for the filters they were fetched with
  total: null,  // how many books pass the filters (every one is ranked)
  moreOpen: null,  // "More filters" open; null until first shown, then it starts open if the URL has a range
};

// ---------- small DOM helpers (text goes in via textContent only; data is never parsed as HTML) ----------
function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) if (c !== null && c !== undefined && c !== false) el.append(c);
  return el;
}

function svgChevron() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 10 10");
  svg.setAttribute("class", "chev");
  svg.setAttribute("aria-hidden", "true");
  const p = document.createElementNS(ns, "path");
  p.setAttribute("d", "M1 3l4 4 4-4");
  p.setAttribute("fill", "none");
  p.setAttribute("stroke", "currentColor");
  p.setAttribute("stroke-width", "1.6");
  svg.append(p);
  return svg;
}

function cover(book, id) {
  const box = h("div", { class: "cover", "aria-hidden": "true" });
  const fallback = () => { box.textContent = (book.title || "?").trim().charAt(0).toUpperCase(); };
  if (!book.cover_url) { fallback(); return box; }
  // A local cover ("/covers/...") lives on the API, which may be on another host than this page.
  const src = book.cover_url.startsWith("/") ? API_BASE + book.cover_url : book.cover_url;
  const img = h("img", { src, alt: "", loading: "lazy", decoding: "async", width: 56, height: 84 });
  // gutenberg.org goes down for maintenance now and then; its official mirror serves the same covers.
  const mirror = book.cover_url.replace("https://www.gutenberg.org/", "https://gutenberg.pglaf.org/");
  img.addEventListener("error", () => {
    if (img.src !== mirror && mirror !== book.cover_url) { img.src = mirror; return; }
    img.remove();
    fallback();
  });
  box.append(img);
  return box;
}

function authorLine(authors, max = 3) {
  if (!authors.length) return "Unknown author";
  const main = authors.filter((a) => a.role === "Author").map((a) => a.display);
  const others = authors.filter((a) => a.role !== "Author")
    .map((a) => (ROLE_PHRASE[a.role] ? `${ROLE_PHRASE[a.role]} ${a.display}` : `${a.display} (${a.role.toLowerCase()})`));
  const parts = [main.join(", "), ...others].filter(Boolean);
  const shown = parts.slice(0, max).join("; ");
  return parts.length > max ? `${shown}; and ${parts.length - max} more` : shown;
}

function lccText(locc) {
  return locc.map((l) => `${l.label} (${l.code})`).join(", ");
}

const displayCode = (code) => code.replace(/\*$/, "");

function renderLccTrails(locc) {
  if (!locc || !locc.length) return [];
  // Normalize: supports both [[{code, label}, ...]] and flat [{code, label}, ...]
  const trails = Array.isArray(locc[0]) ? locc : locc.map((item) => [item]);

  return trails.map((trail) =>
    h("span", { class: "lcc-trail", role: "group", "aria-label": "Classification path" },
      trail.flatMap((step, i) => {
        const active = step.code === state.lcc;
        const btn = h("button", {
          type: "button",
          class: `chip chip-class${active ? " is-active" : ""}`,
          title: `Show books in Library of Congress classification ${displayCode(step.code)}`,
          "aria-pressed": String(active),
          onclick: active ? null : () => setFilters({ lcc: step.code }),
        }, `${step.label} (${displayCode(step.code)})`);
        return i > 0 ? [h("span", { class: "lcc-sep", "aria-hidden": "true" }, "›"), btn] : [btn];
      })
    )
  );
}

// Library of Congress main class (filled) and Gutenberg bookshelves (outlined). Both are filter buttons;
// a chip that matches the active filter is highlighted and does nothing when clicked.
function shelfChips(b) {
  const trails = b.locc && b.locc.length ? b.locc : (b.classes || []).map((c) => [c]);
  const hasLcc = trails.length > 0;
  const hasShelves = b.subjects && b.subjects.length > 0;
  if (!hasLcc && !hasShelves) return null;

  const lccRow = hasLcc
    ? h("div", { class: "lcc-row", "aria-label": "Classification" }, renderLccTrails(trails))
    : null;

  const shelfList = hasShelves
    ? h("ul", { class: "chips", "aria-label": "Bookshelves" },
      b.subjects.map((s) => h("li", {}, h("button", {
        type: "button",
        class: `chip chip-shelf${s === state.shelf ? " is-active" : ""}`,
        title: `Show books on the "${s}" bookshelf`,
        "aria-pressed": String(s === state.shelf),
        onclick: s === state.shelf ? null : () => setFilters({ shelf: s }),
      }, s))))
    : null;

  return h("div", { class: "taxonomy-rows" }, lccRow, shelfList);
}

// "Technology (T) › Home economics (TX)": the main class on the result chip, then the book's own call number.
function loccPills(locc) {
  return renderLccTrails(locc);
}

// Change the filter, keep the search, and start again at the top like a new search. Only one filter at a
// time: picking a class clears the bookshelf and the other way round.
function setFilters(changes) {
  const only = changes.lcc ? { shelf: "" } : changes.shelf ? { lcc: "" } : {};
  writeUrl({ q: state.query, shelf: state.shelf, lcc: state.lcc, lang: state.lang, published: state.published, book: null, ...changes, ...only });
  render();
  window.scrollTo({ top: 0 });
}

// ---------- URL state ----------
function readUrl() {
  const p = new URLSearchParams(location.search);
  const book = Number.parseInt(p.get("book") || "", 10);
  return {
    q: (p.get("q") || "").trim(), shelf: (p.get("shelf") || "").trim(), lcc: (p.get("lcc") || "").trim().toUpperCase(),
    lang: (p.get("lang") || "").trim().toLowerCase(), book: Number.isFinite(book) ? book : null,
    published: PUBLISHED_RE.test(p.get("published") || "") && p.get("published") !== "-" ? p.get("published") : "",
  };
}

function writeUrl({ q, shelf, lcc, lang, published, book }, push = true) {
  const p = new URLSearchParams();
  if (q) p.set("q", q);
  if (lang) p.set("lang", lang);
  if (published) p.set("published", published);
  if (shelf) p.set("shelf", shelf);
  if (lcc) p.set("lcc", lcc);
  if (book) p.set("book", String(book));
  const url = `${location.pathname}${p.toString() ? `?${p}` : ""}`;
  if (url === `${location.pathname}${location.search}`) return;
  history[push ? "pushState" : "replaceState"](null, "", url);
}

// ---------- recent searches (per-browser convenience; storage may be unavailable) ----------
function loadRecent() {
  try { return JSON.parse(localStorage.getItem(RECENT_KEY) || "[]").filter((x) => typeof x === "string"); }
  catch { return []; }
}
function saveRecent(q) {
  const list = [q, ...loadRecent().filter((x) => x.toLowerCase() !== q.toLowerCase())].slice(0, RECENT_MAX);
  try { localStorage.setItem(RECENT_KEY, JSON.stringify(list)); } catch { /* private mode: skip */ }
}
function clearRecent() {
  try { localStorage.removeItem(RECENT_KEY); } catch { /* ignore */ }
}

let recentIndex = -1;
function showRecent() {
  const typed = els.q.value.trim().toLowerCase();
  const items = loadRecent().filter((x) => !typed || (x.toLowerCase().includes(typed) && x.toLowerCase() !== typed));
  els.recent.replaceChildren();
  recentIndex = -1;
  if (!items.length) { hideRecent(); return; }
  els.recent.append(h("li", { class: "recent-label", role: "presentation" }, "Recent searches"));
  items.forEach((text, i) => {
    els.recent.append(h("li", {
      role: "option", id: `recent-${i}`, "aria-selected": "false",
      onmousedown: (e) => { e.preventDefault(); pickRecent(text); },
    }, text));
  });
  els.recent.append(h("li", { role: "presentation", class: "recent-label" },
    h("button", { type: "button", class: "text-button", onmousedown: (e) => { e.preventDefault(); clearRecent(); hideRecent(); } }, "Clear recent searches")));
  els.recent.hidden = false;
  els.q.setAttribute("aria-expanded", "true");
}
function hideRecent() {
  els.recent.hidden = true;
  els.q.setAttribute("aria-expanded", "false");
  els.q.removeAttribute("aria-activedescendant");
  recentIndex = -1;
}
function moveRecent(step) {
  const options = [...els.recent.querySelectorAll('[role="option"]')];
  if (!options.length) return;
  recentIndex = (recentIndex + step + options.length) % options.length;
  options.forEach((o, i) => o.setAttribute("aria-selected", String(i === recentIndex)));
  els.q.setAttribute("aria-activedescendant", options[recentIndex].id);
}
function pickRecent(text) {
  els.q.value = text;
  hideRecent();
  submit(text);
}

// ---------- API ----------
// Empty means same origin (the API serves this page). config.js sets it when the UI is hosted separately.
const API_BASE = (window.GSS_CONFIG && window.GSS_CONFIG.apiBase || "").replace(/\/$/, "");

async function api(path) {
  const res = await fetch(API_BASE + path, { headers: { Accept: "application/json" } });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) { const err = new Error(body.detail || res.statusText); err.status = res.status; throw err; }
  return body;
}

function setStatus(node) {
  els.status.replaceChildren(...(node ? [node] : []));
}

function statusBox(...children) { return h("div", { class: "status-box" }, ...children); }

const API_DOWN = () => statusBox(
  h("strong", {}, "The search API isn't running. "),
  "Start it from the repo root with ", h("code", {}, "uvicorn api.app:app"), " and reload this page.",
);

async function checkHealth() {
  try {
    state.health = await api("/api/health");
  } catch {
    state.health = null;
    setStatus(API_DOWN());
    return false;
  }
  if (state.health.ready) return true;
  if (state.health.loading) {
    setStatus(statusBox("Loading the search model. This takes a few seconds the first time."));
    setTimeout(() => { checkHealth().then((ok) => ok && render()); }, 1500);
    return false;
  }
  setStatus(statusBox(h("strong", {}, "Search isn't available. "), state.health.error || "No search index is loaded."));
  return false;
}

// ---------- results ----------
// The box shows the matched text right away. Then it asks the API to score each sentence with the
// search model and highlights the closest one; if that fails, the plain quote stays.
function whyBox(r, id) {
  const quote = r.snippet ? h("blockquote", {}, r.snippet) : null;
  const caption = h("p", { class: "why-caption", hidden: true }, "Highlighted: the sentence closest to your search.");
  const box = h("div", { class: "why", id, hidden: true },
    quote,
    caption,
    h("p", { class: "why-note" },
      "The score is the cosine similarity between your search and the matched text. Higher is closer."),
  );
  let loaded = false;
  box.load = async () => {
    if (loaded || !quote) return;
    loaded = true;
    const params = { q: state.query };
    if (r.matched_via) params.matched_via = r.matched_via;
    if (r.passage_index !== null) params.passage_index = r.passage_index;
    try {
      const d = await api(`/api/books/${r.gutenberg_id}/why?${new URLSearchParams(params)}`);
      if (d.sentences.length < 2) return;  // highlighting the whole quote says nothing
      const best = d.sentences.reduce((a, b) => (b.score > a.score ? b : a));
      quote.replaceChildren(...d.sentences.flatMap((sent, i) => [
        i ? " " : "", sent === best ? h("mark", {}, sent.text) : sent.text,
      ]));
      caption.hidden = false;
    } catch (err) {
      loaded = false;  // try again next time the box opens
    }
  };
  return box;
}

// Up to 4 subject tags; "+N" is a button that shows the rest in place.
function tagList(subjects, max = 4) {
  const list = h("ul", { class: "tags", "aria-label": "Subjects" }, subjects.slice(0, max).map((s) => h("li", { class: "tag" }, s)));
  if (subjects.length > max) {
    const more = h("li", {}, h("button", {
      type: "button", class: "tag tag-more", "aria-label": `Show ${subjects.length - max} more subjects`,
      onclick: () => more.replaceWith(...subjects.slice(max).map((s) => h("li", { class: "tag" }, s))),
    }, `+${subjects.length - max}`));
    list.append(more);
  }
  return list;
}

// ---- result feedback: thumbs up, or thumbs down with an optional reason ----
const THUMB = "M7 10v12M15 5.88 14 10h5.83a2 2 0 0 1 1.92 2.56l-2.33 8A2 2 0 0 1 17.5 22H4a2 2 0 0 1-2-2v-8a2 2 0 0 1 2-2h2.76a2 2 0 0 0 1.79-1.11L12 2a3.13 3.13 0 0 1 3 3.88Z";

const HEART = "M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z";

function heartIcon() {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", "feedback-heart");
  svg.setAttribute("aria-hidden", "true");
  const p = document.createElementNS(ns, "path");
  p.setAttribute("d", HEART);
  svg.append(p);
  return svg;
}

function thumbIcon(down) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", down ? "thumb thumb-down" : "thumb");
  svg.setAttribute("aria-hidden", "true");
  const p = document.createElementNS(ns, "path");
  p.setAttribute("d", THUMB);
  svg.append(p);
  return svg;
}

// The main reason for a thumbs down, sent as a code. "Other" also catches "I don't like this book", so those
// votes can be kept out of relevance labels.
const REASONS = [["off_topic", "Off topic"], ["too_broad", "Too broad"], ["too_narrow", "Too narrow"],
  ["wrong_language", "Wrong language"], ["wrong_period", "Wrong time period"], ["wrong_details", "Wrong details shown"],
  ["other", "Other"]];

async function sendFeedback(r, vote, extra = {}) {
  const res = await fetch(API_BASE + "/api/feedback", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query: state.query, gutenberg_id: r.gutenberg_id, vote, rank: r.rank, score: r.score,
                           language: state.language || null, why_opened: Boolean(r.whyOpened), ...extra }),
  });
  if (!res.ok) throw new Error(res.statusText);
}

// Returns the "Good match?" thumbs (for the actions row) and the reason form (shown under it after a thumbs
// down). The question is about the match to the search, not the book, so the form repeats the query.
function feedbackControls(r) {
  const formId = `feedback-${r.gutenberg_id}`;
  // "Good match?" until a vote, then the thanks (or an error) in its place for a moment, so the row keeps its width
  const label = h("span", { class: "feedback-label", role: "status" }, "Good match?");
  const up = h("button", { type: "button", class: "thumb-button", "aria-pressed": "false", "aria-label": "Yes, a good match" }, thumbIcon(false));
  const down = h("button", { type: "button", class: "thumb-button", "aria-pressed": "false", "aria-label": "No, not a good match",
                             "aria-expanded": "false", "aria-controls": formId }, thumbIcon(true));
  let reasonCode = null;
  const chips = REASONS.map(([code, label]) => h("button", {
    type: "button", class: "reason-chip", "aria-pressed": "false",
    onclick: () => pickReason(reasonCode === code ? null : code),
  }, label));
  const text = h("textarea", { id: `${formId}-text`, rows: "2", maxlength: "1000" });
  const send = h("button", { type: "submit", class: "feedback-send", disabled: true }, "Send");
  const form = h("form", { class: "feedback-form", id: formId, hidden: true, "aria-labelledby": `${formId}-q` },
    h("p", { class: "feedback-question", id: `${formId}-q` }, `Why isn't this a good match for "${state.query}"?`),
    h("div", { class: "reason-chips", role: "group", "aria-label": "Main reason" }, chips),
    h("label", { for: `${formId}-text` }, "Anything else? (optional)"), text,
    h("div", { class: "feedback-form-actions" }, send,
      h("button", { type: "button", class: "text-button", onclick: () => closeForm(true) }, "Cancel")));
  let thanksTimer;

  function pickReason(code) {
    reasonCode = code;
    chips.forEach((c, i) => c.setAttribute("aria-pressed", String(REASONS[i][0] === code)));
    send.disabled = !code; // a reason is required, so relevance misses and other complaints stay apart
  }
  function closeForm(focusDown) {
    form.hidden = true;
    text.value = "";
    pickReason(null);
    down.setAttribute("aria-expanded", "false");
    if (focusDown) down.focus();
  }
  async function vote(kind, extra) {
    try {
      await sendFeedback(r, kind, extra);
    } catch {
      label.textContent = "Couldn't save that. Try again?";
      return;
    }
    up.setAttribute("aria-pressed", String(kind === "up"));
    down.setAttribute("aria-pressed", String(kind === "down"));
    label.replaceChildren(heartIcon(), " Thanks for the feedback!");
    clearTimeout(thanksTimer);
    thanksTimer = setTimeout(() => { label.textContent = "Good match?"; }, 2500);
  }

  up.addEventListener("click", () => {
    closeForm(false); // a thumbs up drops a half-written complaint
    vote("up");
  });
  down.addEventListener("click", () => {
    const open = form.hidden;
    form.hidden = !open;
    down.setAttribute("aria-expanded", String(open));
    if (open) chips[0].focus();
  });
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    if (!reasonCode) return;
    const extra = { reason_code: reasonCode, reason: text.value.trim() };
    closeForm(false);
    vote("down", extra);
  });
  form.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeForm(true);
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) form.requestSubmit();
  });
  const group = h("div", { class: "feedback", role: "group", "aria-label": "Good match for your search?" },
    label, up, down);
  return { group, form };
}

function resultItem(r) {
  const b = r.book;
  const whyId = `why-${r.gutenberg_id}`;
  const summaryId = `summary-${r.gutenberg_id}`;
  const subjects = b.topic_subjects;

  const summary = b.description
    ? h("p", { class: "summary clamped", id: summaryId, title: b.description }, b.description)
    : h("p", { class: "summary summary-missing" }, "No summary in the catalog.");

  // Browsing a shelf without a search has no scores, so there's nothing to explain.
  const hasScore = r.score !== null;
  const why = hasScore ? whyBox(r, whyId) : null;
  const whyButton = hasScore ? h("button", {
    type: "button", class: "why-button", "aria-expanded": "false", "aria-controls": whyId,
    onclick: () => {
      const open = whyButton.getAttribute("aria-expanded") !== "true";
      whyButton.setAttribute("aria-expanded", String(open));
      why.hidden = !open;
      if (open) r.whyOpened = true; // sent with a vote: did they check the evidence first
      if (open) why.load();
    },
  }, h("span", { class: "score" }, r.score.toFixed(3)), h("span", {}, "Why this book"), svgChevron()) : null;

  const actions = h("div", { class: "actions" }, whyButton);
  let more = null;
  if (b.description && b.description.length > 180) {
    more = h("button", {
      type: "button", class: "text-button summary-toggle", "aria-controls": summaryId, "aria-expanded": "false",
      onclick: () => {
        const el = $(summaryId);
        const open = el.classList.toggle("clamped") === false;
        more.textContent = open ? "Less" : "More";
        more.setAttribute("aria-expanded", String(open));
      },
    }, "More");
  }
  actions.append(h("a", { class: "read-link", href: b.url, target: "_blank", rel: "noopener" }, "Read on Gutenberg"));
  // Feedback only on search results: a vote needs the query it answers.
  const feedback = hasScore && state.query ? feedbackControls(r) : null;
  if (feedback) actions.append(feedback.group);

  return h("li", { class: "result", "data-id": r.gutenberg_id },
    cover(b, r.gutenberg_id),
    h("div", { class: "result-body" },
      h("h3", { class: "result-title" },
        h("a", {
          href: `?${new URLSearchParams({ ...filterParams(), book: r.gutenberg_id })}`,
          onclick: (e) => { if (e.metaKey || e.ctrlKey || e.shiftKey) return; e.preventDefault(); openBook(r.gutenberg_id); },
        }, b.title)),
      h("p", { class: "authors" }, authorLine(b.authors)),
      metaLine(b),
      shelfChips(b),
      summary,
      more,
      subjects.length ? tagList(subjects) : null,
      actions,
      feedback && feedback.form,
      why,
    ),
  );
}

// Language only when the results mix languages; when they're all one language it would repeat on every row.
function metaLine(b) {
  const showLanguage = state.health && state.health.multilingual && !state.language;
  const parts = [
    showLanguage ? h("span", { lang: b.language }, LANGUAGE_NAMES[b.language] || b.language) : null,
    b.published_year ? h("span", {}, `Published ${b.published_year}`) : null,
    b.added_year ? h("span", {}, `Added to Gutenberg ${b.added_year}`) : null,
  ].filter(Boolean);
  return parts.length ? h("p", { class: "meta" }, parts) : null;
}

function countText() {
  // A query alone ranks every book (there's no score cutoff), so it shows "10+" rather than the whole
  // collection; with a class, bookshelf or date filter the exact number of books in it means something.
  const filtered = Boolean(state.shelf || state.lcc || state.published);
  const n = filtered && state.total != null
    ? `${state.total.toLocaleString()} book${state.total === 1 ? "" : "s"}`
    : `${state.results.length}${state.hasMore ? "+" : ""} books`;
  return state.query ? `${n} for "${state.query}"` : n;  // the filter bar says which filters apply
}

// One chip per active filter, each with a × that removes just that filter.
// The language menu always shows; the date range sits behind "More filters". A range that's set shows as a
// chip like the class and bookshelf while the panel is closed; open, the histogram's own readout says it.
function renderFilter() {
  if (state.moreOpen === null) state.moreOpen = Boolean(state.published);
  const more = h("button", {
    type: "button", class: "more-filters", "aria-expanded": String(state.moreOpen), "aria-controls": "more-filters",
    onclick: () => { state.moreOpen = !state.moreOpen; renderFilter(); },
  }, "More filters");
  const panel = state.moreOpen ? h("div", { class: "more-filters-panel", id: "more-filters" }, yearFilter()) : null;
  const menu = [languageMenu(), more].filter(Boolean);
  const active = [];
  if (state.published && !state.moreOpen) active.push(["Published", publishedText(state.published), { published: "" }]);
  if (state.lcc) active.push(["Class", `${state.lccLabel || displayCode(state.lcc)} (${displayCode(state.lcc)})`, { lcc: "" }]);
  if (state.shelf) active.push(["Bookshelf", state.shelf, { shelf: "" }]);
  els.filter.hidden = !active.length && !menu.length;
  els.filter.replaceChildren(...menu, ...active.map(([kind, text, clear]) => h("span", { class: "filter-item" },
    h("span", { class: "filter-label" }, `${kind}:`),
    h("span", { class: "chip chip-active" }, text,
      h("button", {
        type: "button", class: "chip-remove", "aria-label": `Remove the ${kind.toLowerCase()} filter "${text}"`,
        onclick: () => setFilters(clear),
      }, "\u00d7")))), panel || "");
}

// "1850 to 1899", "Up to 1799" or "1850 and later", from the URL's published=1850-1899.
function publishedText(published) {
  const [from, to] = published.split("-");
  return from && to ? `${from} to ${to}` : from ? `${from} and later` : `Up to ${to}`;
}

// "Language: Español (detected)". Picking the detected language drops lang= from the URL again, so the
// URL only says something when it differs from what detection would pick.
function languageMenu() {
  if (!state.health || !state.health.multilingual) return null;
  const option = (value, text, lang) => h("option", { value, lang, selected: (state.language || "all") === value }, text);
  const select = h("select", {
    id: "lang-select",
    onchange: (e) => {
      const automatic = state.detected || "all";  // what the API picks without lang=: browsing shows all
      setFilters({ lang: e.target.value === automatic ? "" : e.target.value });
    },
  },
  option("all", "All languages"),
  Object.entries(LANGUAGE_NAMES).map(([code, name]) => option(code, code === state.detected ? `${name} (detected)` : name, code)));
  return h("span", { class: "filter-item lang-field" }, h("label", { class: "filter-label", for: "lang-select" }, "Language:"), select);
}

// "Published": a small histogram of books per decade with a draggable range under it. The bars count the
// books that match the language, bookshelf and class filters, so you can see where the books are before
// picking a range. Books without an estimated year can't be placed, so a range hides them, and it says so.
function yearFilter() {
  const field = h("span", { class: "filter-item year-field" }, h("span", { class: "filter-label" }, "Published:"));
  const key = new URLSearchParams({
    ...(state.language && { lang: state.language }), ...(state.shelf && { shelf: state.shelf }), ...(state.lcc && { lcc: state.lcc }),
  }).toString();
  if (state.years.key === key && state.years.data) field.append(...yearHistogram(state.years.data));
  else {
    state.years = { key, data: null };
    api(`/api/published-years?${key}`).then((data) => {
      if (state.years.key !== key) return;  // the filters changed while this was loading
      state.years.data = data;
      field.append(...yearHistogram(data));
    }).catch(() => field.remove());
  }
  return field;
}

// from and to are the first and last year in the range. The thumbs move by year; the bars stay per decade.
// The first bar also holds every earlier book and the last every later one, so a thumb at either end means
// no limit on that side.
function yearRangeText(from, to, min, max) {
  if (from <= min && to >= max) return "Any time";
  if (from <= min) return `Up to ${to}`;
  if (to >= max) return `${from} and later`;
  return `${from} to ${to}`;
}

function yearHistogram({ decades, unknown }) {
  const min = decades[0].decade, max = decades[decades.length - 1].decade + 9;
  const [fromText, toText] = (state.published || "-").split("-");
  const clamp = (y) => Math.min(max, Math.max(min, y));
  let from = fromText ? clamp(Number(fromText)) : min;
  let to = toText ? clamp(Number(toText)) : max;
  const most = Math.max(1, ...decades.map((d) => d.count));
  const bars = decades.map((d, i) => {
    const when = i === 0 ? `Before ${d.decade + 10}` : i === decades.length - 1 ? `${d.decade} and later` : `${d.decade}s`;
    const bar = h("span", { class: "year-bar", title: `${when}: ${d.count} book${d.count === 1 ? "" : "s"}` });
    bar.style.height = d.count ? `${Math.max(6, (d.count / most) * 100)}%` : "0";  // a few books still show
    return bar;
  });
  const readout = h("span", { class: "year-readout" });
  const slider = (label, value) => h("input", { type: "range", min, max, step: 1, value, "aria-label": label, class: "year-thumb" });
  const lo = slider("Published from", from), hi = slider("Published until", to);
  const paint = () => {
    const all = from <= min && to >= max;  // blue only means a filter is on, so no range shows no blue
    bars.forEach((bar, i) => bar.classList.toggle("is-in", !all && decades[i].decade + 9 >= from && decades[i].decade <= to));
    readout.textContent = yearRangeText(from, to, min, max);
    lo.setAttribute("aria-valuetext", String(from));
    hi.setAttribute("aria-valuetext", String(to));
  };
  let timer = null;
  const commit = () => {  // waits a moment, so holding an arrow key runs one search, not one per year
    clearTimeout(timer);
    timer = setTimeout(() => setFilters({
      published: from <= min && to >= max ? "" : `${from <= min ? "" : from}-${to >= max ? "" : to}`,
    }), 350);
  };
  lo.addEventListener("input", () => { from = Math.min(Number(lo.value), to); lo.value = from; paint(); });
  hi.addEventListener("input", () => { to = Math.max(Number(hi.value), from); hi.value = to; paint(); });
  lo.addEventListener("change", commit);
  hi.addEventListener("change", commit);
  paint();
  const chart = h("span", { class: "year-chart" }, h("span", { class: "year-bars", "aria-hidden": "true" }, bars), lo, hi);
  const note = state.published && unknown
    ? h("span", { class: "filter-label" }, `${unknown.toLocaleString()} with no publication year hidden`)
    : null;
  return [chart, readout, note].filter(Boolean);  // append() would print a null as "null"
}

function renderResults() {
  els.section.hidden = false;
  renderFilter();
  els.title.replaceChildren("Results", h("span", { class: "count" }, state.results.length ? countText() : ""));
  els.results.replaceChildren(...state.results.map(resultItem));
  els.more.hidden = !state.hasMore;
  markOpen();
}

function filterParams() {
  return {
    ...(state.query && { q: state.query }), ...(state.lang && { lang: state.lang }),
    ...(state.published && { published: state.published }),
    ...(state.shelf && { shelf: state.shelf }), ...(state.lcc && { lcc: state.lcc }),
  };
}

function searchParams(offset) {
  const { published, ...rest } = filterParams();
  const [from, to] = (published || "-").split("-");
  return new URLSearchParams({
    ...rest, ...(from && { published_from: from }), ...(to && { published_to: to }), k: PAGE_SIZE, offset,
  });
}

async function runSearch(q, shelf, lcc, lang, published) {
  const token = ++state.searchToken;
  state.query = q;
  state.shelf = shelf;
  state.lcc = lcc;
  state.lang = lang;
  state.published = published;
  els.q.value = q;
  els.guide.hidden = true;
  els.results.setAttribute("aria-busy", "true");
  setStatus(document.createTextNode("Searching..."));
  try {
    const data = await api(`/api/search?${searchParams(0)}`);
    if (token !== state.searchToken) return;
    state.results = data.results;
    state.hasMore = data.has_more;
    state.total = data.total ?? null;
    state.lccLabel = data.lcc_label || "";
    state.language = data.language || null;
    state.detected = data.detected_language || null;
    setStatus(data.results.length
      ? h("span", { class: "visually-hidden" }, `${data.results.length} results`)
      : statusBox("No books matched. Try describing the topic another way."));
    renderResults();
  } catch (err) {
    if (token !== state.searchToken) return;
    if (err.status === 503) await checkHealth();
    else if (!err.status) setStatus(API_DOWN());
    else setStatus(statusBox(h("strong", {}, "Search failed. "), err.message));
  } finally {
    if (token === state.searchToken) els.results.removeAttribute("aria-busy");
  }
}

async function showMore() {
  els.more.disabled = true;
  els.more.textContent = "Loading...";
  try {
    const data = await api(`/api/search?${searchParams(state.results.length)}`);
    const seen = new Set(state.results.map((r) => r.gutenberg_id));
    const fresh = data.results.filter((r) => !seen.has(r.gutenberg_id));
    state.results.push(...fresh);
    state.hasMore = data.has_more;
    els.results.append(...fresh.map(resultItem));
    els.title.querySelector(".count").textContent = countText();
    els.more.hidden = !state.hasMore;
    setStatus(h("span", { class: "visually-hidden" }, `${fresh.length} more results`));
    markOpen();
  } catch {
    setStatus(API_DOWN());
  } finally {
    els.more.disabled = false;
    els.more.textContent = "Show more";
  }
}

function showHome() {
  state.searchToken++;
  state.query = "";
  state.shelf = "";
  state.lcc = "";
  state.lang = "";
  state.published = "";
  state.results = [];
  els.q.value = "";
  els.guide.hidden = false;
  els.section.hidden = true;
  els.results.replaceChildren();
  if (state.health && state.health.ready) setStatus(null);
}

// ---------- detail panel ----------
function isNarrow() { return window.matchMedia("(max-width: 1023px)").matches; }

function markOpen() {
  const id = readUrl().book;
  for (const li of els.results.children) li.classList.toggle("is-open", Number(li.dataset.id) === id);
}

function factRow(label, value) {
  if (value === null || value === undefined || value === "" || (Array.isArray(value) && !value.length)) return null;
  const cell = Array.isArray(value) ? h("ul", {}, value.map((v) => h("li", {}, v))) : value;
  return h("tr", {}, h("th", { scope: "row" }, label), h("td", {}, cell));
}

function renderBook(d) {
  const toc = d.table_of_contents || [];
  const tocList = h("ol", { class: "toc" }, toc.slice(0, 25).map((t) => h("li", {}, t)));
  const tocMore = toc.length > 25 ? h("button", {
    type: "button", class: "text-button",
    onclick: (e) => { tocList.replaceChildren(...toc.map((t) => h("li", {}, t))); e.currentTarget.remove(); },
  }, `Show all ${toc.length} entries`) : null;

  const intro = d.introduction || "";
  const introShort = intro.length > 1200 ? `${intro.slice(0, 1200).replace(/\s+\S*$/, "")}...` : intro;
  const introP = h("p", {}, introShort);
  const introMore = intro.length > 1200 ? h("button", {
    type: "button", class: "text-button",
    onclick: (e) => { introP.textContent = intro; e.currentTarget.remove(); },
  }, "Show the whole excerpt") : null;

  // Built inside h() so the optional sections (arrays or null) are flattened and skipped; the DOM's own
  // replaceChildren would print them as "[object HTMLHeadingElement]" and "null".
  els.panelBody.replaceChildren(h("div", {},
    h("div", { class: "panel-top" },
      cover(d, d.gutenberg_id),
      h("div", {},
        h("h2", { class: "panel-title", id: "panel-title" }, d.title),
        d.subtitle ? h("p", { class: "panel-subtitle" }, d.subtitle) : null),
      h("button", { type: "button", class: "close-button", "aria-label": "Close details", onclick: closeBook }, "×")),
    h("table", { class: "facts" }, h("tbody", {},
      factRow("Authors", d.authors.map((a) => (a.role === "Author" ? a.display : `${a.display}, ${a.role.toLowerCase()}`))),
      factRow("Subjects", d.topic_subjects),
      factRow("Bookshelves", d.subjects),
      factRow("Classification", d.locc.length ? loccPills(d.locc) : null),
      factRow("Language", h("span", { lang: d.language }, LANGUAGE_NAMES[d.language] || d.language)),
      factRow("Published", d.published_year
        ? `${d.published_year} (from the ${d.published_year_source === "summary" ? "catalog summary" : "title page"})` : null),
      factRow("Added to Gutenberg", d.added_year ? String(d.added_year) : null),
      factRow("Gutenberg ID", h("a", { href: d.url, target: "_blank", rel: "noopener" }, `#${d.gutenberg_id}, read or download`)),
    )),
    d.published_year ? h("p", { class: "facts-note" },
      "Publication years are estimated from the summary or the title page. For translations and reprints they're often that edition's year.") : null,
    h("h3", {}, "Summary", h("span", { class: "label-note" }, "auto-generated by Project Gutenberg")),
    h("p", {}, d.description || "No summary in the catalog."),
    toc.length ? [h("h3", {}, "Contents"), tocList, tocMore] : null,
    intro ? [h("h3", {}, "From the introduction"), introP, introMore] : null,
    !d.has_text ? h("p", {}, "No text was extracted from this book, only its catalog record.") : null,
  ));
  els.panelBody.hidden = false;
}

async function showBook(id) {
  const token = ++state.bookToken;
  els.panel.classList.add("is-open");
  document.body.classList.toggle("sheet-open", isNarrow());
  els.panel.setAttribute("aria-labelledby", "panel-title");
  els.panelBody.hidden = false;
  els.panelBody.replaceChildren(h("p", {}, "Loading..."));
  try {
    const d = await api(`/api/books/${id}`);
    if (token !== state.bookToken) return;
    renderBook(d);
    els.panel.scrollTop = 0;
    if (isNarrow()) els.panel.focus();
  } catch (err) {
    if (token !== state.bookToken) return;
    els.panelBody.replaceChildren(
      h("div", { class: "panel-top" }, h("p", {}, err.status === 404 ? "That book isn't in the dataset." : "Couldn't load this book."),
        h("button", { type: "button", class: "close-button", "aria-label": "Close details", onclick: closeBook }, "×")));
  }
  markOpen();
}

function hideBook() {
  state.bookToken++;
  els.panel.classList.remove("is-open");
  document.body.classList.remove("sheet-open");
  els.panel.removeAttribute("aria-labelledby");
  els.panelBody.hidden = true;
  markOpen();
}

function openBook(id) {
  writeUrl({ q: state.query, shelf: state.shelf, lcc: state.lcc, lang: state.lang, published: state.published, book: id });
  render();
}

function closeBook() {
  const { q, shelf, lcc, lang, published, book } = readUrl();
  writeUrl({ q, shelf, lcc, lang, published, book: null });
  render();
  // Return focus to the title that opened the panel, so keyboard users don't lose their place.
  const link = els.results.querySelector(`[data-id="${CSS.escape(String(book))}"] .result-title a`);
  if (link) link.focus();
}

// ---------- render from URL ----------
let lastBook = null;
async function render() {
  const { q, shelf, lcc, lang, published, book } = readUrl();
  if (!q && !shelf && !lcc && !published) showHome();
  else if (q !== state.query || shelf !== state.shelf || lcc !== state.lcc || lang !== state.lang
    || published !== state.published || !state.results.length) {
    // Browsing by filter needs no model, so it doesn't wait for the search model to load.
    if (!q || (state.health && state.health.ready)) await runSearch(q, shelf, lcc, lang, published);
    else { els.q.value = q; els.guide.hidden = true; }
  }
  if (book && book !== lastBook) showBook(book);
  else if (!book && lastBook) hideBook();
  lastBook = book;
}

function submit(q) {
  q = q.trim().replace(/\s+/g, " ");
  if (!q) { els.q.focus(); return; }
  saveRecent(q);
  hideRecent();
  const { shelf, lcc, published } = readUrl();
  writeUrl({ q, shelf, lcc, published, book: null });  // a new search keeps the active filters, but detects the language again
  state.query = ""; // force a fresh search even when the query is unchanged
  render();
}

// ---------- wiring ----------
els.form.addEventListener("submit", (e) => {
  e.preventDefault();
  const options = [...els.recent.querySelectorAll('[role="option"]')];
  if (!els.recent.hidden && recentIndex >= 0 && options[recentIndex]) { pickRecent(options[recentIndex].textContent); return; }
  submit(els.q.value);
});
els.q.addEventListener("focus", showRecent);
els.q.addEventListener("input", showRecent);
els.q.addEventListener("blur", () => setTimeout(hideRecent, 100));
els.q.addEventListener("keydown", (e) => {
  if (e.key === "ArrowDown") { if (els.recent.hidden) showRecent(); moveRecent(1); e.preventDefault(); }
  else if (e.key === "ArrowUp" && !els.recent.hidden) { moveRecent(-1); e.preventDefault(); }
  else if (e.key === "Escape" && !els.recent.hidden) { hideRecent(); e.stopPropagation(); }
});
els.more.addEventListener("click", showMore);
document.addEventListener("keydown", (e) => {
  const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName);
  if (e.key === "/" && !typing) { e.preventDefault(); els.q.focus(); els.q.select(); }
  else if (e.key === "Escape" && readUrl().book) closeBook();
});
window.addEventListener("popstate", render);

function renderExamples() {
  const examples = state.health && state.health.multilingual ? MULTILINGUAL_EXAMPLES : EXAMPLES;
  els.examples.replaceChildren(...examples.map((ex) => h("button", { type: "button", class: "example", onclick: () => submit(ex) }, ex)));
  $("guide-languages").hidden = !(state.health && state.health.multilingual);
}

renderExamples();
checkHealth().then(() => { renderExamples(); render(); });
