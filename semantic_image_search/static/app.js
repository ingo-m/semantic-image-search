"use strict";

const PAGE = 200;
const $ = (id) => document.getElementById(id);

const els = {
  q: $("q"), folder: $("folder"), from: $("from"), to: $("to"),
  folders: $("folders"), clearFilters: $("clear-filters"), tileSize: $("tile-size"),
  summary: $("summary"), grid: $("grid"), sentinel: $("sentinel"), empty: $("empty"),
  chip: $("chip"), chipImg: $("chip-img"), chipLabel: $("chip-label"), chipClear: $("chip-clear"),
  topBtn: $("top-btn"), topPanel: $("top-panel"), topList: $("top-list"),
  reindex: $("reindex"), viewer: $("viewer"), viewerImg: $("viewer-img"),
  viewerPath: $("viewer-path"), viewerMeta: $("viewer-meta"), drop: $("drop"), toast: $("toast"),
};

const state = {
  q: "",
  similar: null,      // image id for "find similar"
  upload: null,       // token of a dropped / pasted image
  chipThumb: "", chipText: "",
  folder: "", from: "", to: "",
  // Top-level folders left out of all results; kept between visits.
  excludeTop: new Set(JSON.parse(localStorage.getItem("excludeTop") || "[]")),
  results: [], total: 0, mode: "", tookMs: 0,
  loading: false, done: false,
  request: 0,         // increments to discard stale responses
  viewing: -1,        // index into results shown in the viewer
};
let controller = null;
let topFolders = [];  // [{name, count}] of the photo root's top-level folders

// ---------------------------------------------------------------- helpers

function fmtDate(ts) {
  if (!ts) return "";
  return new Date(ts * 1000).toLocaleString(undefined, {
    year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit",
  });
}

function fileName(path) {
  return path.split("/").pop();
}

let toastTimer = null;
function toast(msg) {
  els.toast.textContent = msg;
  els.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (els.toast.hidden = true), 2200);
}

function debounce(fn, ms) {
  let t = null;
  const wrapped = (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
  wrapped.flush = (...args) => { clearTimeout(t); fn(...args); };
  return wrapped;
}

// --------------------------------------------------------------- URL state

function writeUrl(push) {
  const p = new URLSearchParams();
  if (state.similar !== null) p.set("similar", state.similar);
  else if (state.q) p.set("q", state.q);
  if (state.folder) p.set("folder", state.folder);
  if (state.from) p.set("from", state.from);
  if (state.to) p.set("to", state.to);
  const hash = p.toString() ? "#" + p.toString() : location.pathname;
  if (("#" + p.toString()) === location.hash) return;
  if (push) history.pushState(null, "", hash);
  else history.replaceState(null, "", hash);
}

async function readUrl() {
  const p = new URLSearchParams(location.hash.slice(1));
  state.q = p.get("q") || "";
  state.folder = p.get("folder") || "";
  state.from = p.get("from") || "";
  state.to = p.get("to") || "";
  state.upload = null;
  const sim = p.get("similar");
  state.similar = sim !== null && /^\d+$/.test(sim) ? Number(sim) : null;
  els.q.value = state.similar !== null ? "" : state.q;
  els.folder.value = state.folder;
  els.from.value = state.from;
  els.to.value = state.to;
  if (state.similar !== null) {
    try {
      const info = await (await fetch(`/api/info/${state.similar}`)).json();
      state.chipThumb = info.thumb;
      state.chipText = "Similar to " + fileName(info.path);
    } catch {
      state.chipThumb = ""; state.chipText = "Similar photos";
    }
  }
  updateChip();
}

// ------------------------------------------------------------------ search

function endpoint(offset) {
  const p = new URLSearchParams({ offset, limit: PAGE });
  if (state.folder) p.set("folder", state.folder);
  if (state.from) p.set("date_from", state.from);
  if (state.to) p.set("date_to", state.to);
  for (const name of state.excludeTop) p.append("exclude_top", name);
  if (state.upload) return `/api/search_upload/${state.upload}?${p}`;
  if (state.similar !== null) return `/api/similar/${state.similar}?${p}`;
  if (state.q) p.set("q", state.q);
  return `/api/search?${p}`;
}

async function fetchPage(offset) {
  const req = state.request;
  controller = new AbortController();
  state.loading = true;
  try {
    const res = await fetch(endpoint(offset), { signal: controller.signal });
    const data = await res.json();
    if (req !== state.request) return;
    if (!res.ok) {
      showMessage(data.detail || "Search failed");
      state.done = true;
      return;
    }
    state.total = data.total;
    state.mode = data.mode;
    state.tookMs = data.took_ms;
    const start = state.results.length;
    state.results.push(...data.results);
    state.done = state.results.length >= data.total || data.results.length === 0;
    appendTiles(data.results, start);
    updateSummary();
  } catch (e) {
    if (e.name !== "AbortError") showMessage("Could not reach the server");
  } finally {
    if (req === state.request) state.loading = false;
  }
  // Keep filling until the sentinel is off-screen.
  if (req === state.request && !state.done && sentinelVisible()) loadMore();
}

function runSearch() {
  state.request++;
  if (controller) controller.abort();
  state.results = [];
  state.done = false;
  state.loading = false;
  els.grid.replaceChildren();
  els.empty.hidden = true;
  els.clearFilters.hidden = !(state.folder || state.from || state.to);
  window.scrollTo(0, 0);
  fetchPage(0);
}

function loadMore() {
  if (state.loading || state.done) return;
  fetchPage(state.results.length);
}

function sentinelVisible() {
  return els.sentinel.getBoundingClientRect().top < window.innerHeight + 1500;
}

function showMessage(msg) {
  els.empty.textContent = msg;
  els.empty.hidden = false;
}

function updateSummary() {
  const n = state.total.toLocaleString();
  const label = {
    browse: `${n} photos, newest first`,
    text: `${n} photos ranked`,
    similar: `${n} photos ranked by similarity`,
    upload: `${n} photos ranked by similarity`,
  }[state.mode] || `${n} photos`;
  els.summary.textContent = `${label} · ${state.tookMs} ms`;
  if (!state.total) {
    const noneSelected = topFolders.length && topFolders.every((f) => state.excludeTop.has(f.name));
    showMessage(noneSelected ? "No folders selected. Choose some under Folders."
      : "No photos match these filters.");
  }
}

function appendTiles(items, start) {
  const frag = document.createDocumentFragment();
  items.forEach((it, k) => {
    const tile = document.createElement("a");
    tile.className = "tile";
    tile.href = `/api/image/${it.id}`;
    tile.dataset.index = start + k;
    tile.title = it.path;
    const img = document.createElement("img");
    img.loading = "lazy";
    img.decoding = "async";
    img.src = it.thumb;
    img.alt = "";
    const badge = document.createElement("div");
    badge.className = "badge";
    const date = it.taken ? new Date(it.taken * 1000).toLocaleDateString() : "";
    badge.textContent = state.mode === "browse" ? `${date} · ${fileName(it.path)}`
      : `${it.score.toFixed(3)} · ${date}`;
    tile.append(img, badge);
    frag.append(tile);
  });
  els.grid.append(frag);
}

// --------------------------------------------------------------- modes

function updateChip() {
  const active = state.similar !== null || state.upload !== null;
  els.chip.hidden = !active;
  if (active) {
    els.chipImg.src = state.chipThumb;
    els.chipLabel.textContent = state.chipText;
    els.q.placeholder = "Type to search by text instead";
  } else {
    els.q.placeholder = 'Describe a photo, e.g. "computer keyboard" (use -word to exclude)';
  }
}

function findSimilar(item) {
  state.similar = item.id;
  state.upload = null;
  state.q = "";
  els.q.value = "";
  state.chipThumb = item.thumb;
  state.chipText = "Similar to " + fileName(item.path);
  updateChip();
  closeViewer(false);
  writeUrl(true);
  runSearch();
}

function clearImageQuery() {
  state.similar = null;
  state.upload = null;
  updateChip();
  writeUrl(true);
  runSearch();
}

async function searchByFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    toast("That is not an image");
    return;
  }
  toast("Embedding image…");
  try {
    const res = await fetch("/api/upload", { method: "POST", body: file });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail);
    state.upload = data.token;
    state.similar = null;
    state.q = "";
    els.q.value = "";
    state.chipThumb = URL.createObjectURL(file);
    state.chipText = "Similar to " + (file.name || "pasted image");
    updateChip();
    closeViewer(false);
    els.toast.hidden = true;
    runSearch();
  } catch (e) {
    toast(e.message || "Upload failed");
  }
}

// ---------------------------------------------------------------- viewer

function openViewer(index) {
  const item = state.results[index];
  if (!item) return;
  state.viewing = index;
  els.viewer.hidden = false;
  document.body.style.overflow = "hidden";
  // Show the thumbnail at once, then swap in the original when it arrives.
  els.viewerImg.src = item.thumb;
  const full = new Image();
  full.onload = () => { if (state.viewing === index) els.viewerImg.src = full.src; };
  full.src = `/api/image/${item.id}`;
  // The box is right-to-left so long paths are cut at the start; the path
  // itself must stay left-to-right.
  const bdi = document.createElement("bdi");
  bdi.dir = "ltr";
  bdi.textContent = item.path;
  els.viewerPath.replaceChildren(bdi);
  els.viewerPath.title = item.path;
  const bits = [fmtDate(item.taken), item.width && `${item.width} × ${item.height}`];
  if (state.mode !== "browse") bits.push(`score ${item.score.toFixed(3)}`);
  bits.push(`${index + 1} of ${state.total.toLocaleString()}`);
  els.viewerMeta.textContent = bits.filter(Boolean).join(" · ");
  $("v-open").href = `/api/image/${item.id}`;
  // Preload neighbours for instant arrow navigation.
  for (const n of [index + 1, index - 1]) {
    if (state.results[n]) new Image().src = `/api/image/${state.results[n].id}`;
  }
  if (index > state.results.length - 20) loadMore();
}

function closeViewer(scroll = true) {
  if (els.viewer.hidden) return;
  els.viewer.hidden = true;
  document.body.style.overflow = "";
  els.viewerImg.removeAttribute("src");
  const tile = els.grid.querySelector(`[data-index="${state.viewing}"]`);
  if (tile && scroll) {
    tile.scrollIntoView({ block: "nearest" });
    tile.focus({ preventScroll: true });
  }
  state.viewing = -1;
}

function step(delta) {
  const next = state.viewing + delta;
  if (next >= 0 && next < state.results.length) openViewer(next);
}

async function copyPath(item) {
  const status = await (await fetch("/api/status")).json();
  const full = status.root.replace(/\/$/, "") + "/" + item.path;
  try {
    await navigator.clipboard.writeText(full);
    toast("Path copied");
  } catch {
    window.prompt("Copy the path:", full);
  }
}

// ------------------------------------------------------------- reindexing

let statusTimer = null;
async function pollStatus() {
  clearTimeout(statusTimer);
  try {
    const s = await (await fetch("/api/status")).json();
    const r = s.reindex;
    if (r.running) {
      els.reindex.disabled = true;
      els.reindex.textContent = r.phase === "embedding" && r.total
        ? `Indexing ${r.done.toLocaleString()} / ${r.total.toLocaleString()}`
        : `Indexing (${r.phase.replace("_", " ")})…`;
      statusTimer = setTimeout(pollStatus, 1000);
    } else {
      if (els.reindex.disabled) {
        if (r.phase === "error") toast(r.error || "Indexing failed");
        else toast(`Index updated: ${r.indexed ?? 0} added, ${r.deleted ?? 0} removed`);
        loadFolders();
        loadTopFolders();
        runSearch();
      }
      els.reindex.disabled = false;
      els.reindex.textContent = "Re-index";
      els.reindex.title = `${s.images.toLocaleString()} photos indexed in ${s.root}`;
    }
  } catch {
    statusTimer = setTimeout(pollStatus, 5000);
  }
}

async function loadFolders() {
  const folders = await (await fetch("/api/folders")).json();
  const frag = document.createDocumentFragment();
  for (const f of folders) {
    const opt = document.createElement("option");
    opt.value = f.path;
    opt.label = `${f.count.toLocaleString()} photos`;
    frag.append(opt);
  }
  els.folders.replaceChildren(frag);
}

// ------------------------------------------------------ top-level folders

const topLabel = (name) => name || "(main folder)";

function updateTopButton() {
  const included = topFolders.filter((f) => !state.excludeTop.has(f.name)).length;
  const all = included === topFolders.length;
  els.topBtn.textContent = all ? "Folders: all ▾" : `Folders: ${included} of ${topFolders.length} ▾`;
  els.topBtn.classList.toggle("active", !all);
}

function renderTopList() {
  const frag = document.createDocumentFragment();
  for (const f of topFolders) {
    const label = document.createElement("label");
    label.className = "top-item";
    label.title = `${topLabel(f.name)}: ${f.count.toLocaleString()} photos`;
    const box = document.createElement("input");
    box.type = "checkbox";
    box.checked = !state.excludeTop.has(f.name);
    box.dataset.name = f.name;
    const name = document.createElement("span");
    name.className = "name";
    name.textContent = topLabel(f.name);
    const only = document.createElement("button");
    only.className = "only";
    only.type = "button";
    only.textContent = "only";
    only.dataset.name = f.name;
    only.title = `Show only ${topLabel(f.name)}`;
    const count = document.createElement("span");
    count.className = "count";
    count.textContent = f.count.toLocaleString();
    label.append(box, name, only, count);
    frag.append(label);
  }
  els.topList.replaceChildren(frag);
}

const searchAfterTopChange = debounce(() => runSearch(), 250);

function setExcludedTop(names) {
  state.excludeTop = new Set(names);
  localStorage.setItem("excludeTop", JSON.stringify([...state.excludeTop]));
  updateTopButton();
  searchAfterTopChange();
}

async function loadTopFolders() {
  topFolders = await (await fetch("/api/top_folders")).json();
  renderTopList();
  updateTopButton();
}

function toggleTopPanel(open = els.topPanel.hidden) {
  els.topPanel.hidden = !open;
  els.topBtn.setAttribute("aria-expanded", String(open));
}

els.topBtn.addEventListener("click", () => toggleTopPanel());
els.topList.addEventListener("change", (e) => {
  const name = e.target.dataset.name;
  const next = new Set(state.excludeTop);
  if (e.target.checked) next.delete(name);
  else next.add(name);
  setExcludedTop(next);
});
els.topList.addEventListener("click", (e) => {
  if (!e.target.classList.contains("only")) return;
  e.preventDefault();  // Do not toggle the checkbox of the surrounding label.
  setExcludedTop(topFolders.map((f) => f.name).filter((n) => n !== e.target.dataset.name));
  renderTopList();
});
$("top-all").addEventListener("click", () => {
  setExcludedTop([]);
  renderTopList();
});
$("top-none").addEventListener("click", () => {
  setExcludedTop(topFolders.map((f) => f.name));
  renderTopList();
});
document.addEventListener("click", (e) => {
  if (!els.topPanel.hidden && !e.target.closest(".top-picker")) toggleTopPanel(false);
});

// ---------------------------------------------------------------- events

const onType = debounce(() => {
  const q = els.q.value.trim();
  if (q === state.q && state.similar === null && state.upload === null) return;
  state.q = q;
  state.similar = null;
  state.upload = null;
  updateChip();
  writeUrl(false);
  runSearch();
}, 250);

els.q.addEventListener("input", () => onType());
els.q.addEventListener("keydown", (e) => {
  if (e.key === "Enter") onType.flush();
  if (e.key === "Escape" && !els.q.value && (state.similar !== null || state.upload)) {
    clearImageQuery();
  }
});

const onFilter = debounce(() => {
  state.folder = els.folder.value.trim().replace(/^\/+|\/+$/g, "");
  state.from = els.from.value.trim();
  state.to = els.to.value.trim();
  writeUrl(false);
  runSearch();
}, 300);
for (const el of [els.folder, els.from, els.to]) {
  el.addEventListener("input", () => onFilter());
  el.addEventListener("keydown", (e) => { if (e.key === "Enter") onFilter.flush(); });
}
els.clearFilters.addEventListener("click", () => {
  els.folder.value = els.from.value = els.to.value = "";
  onFilter.flush();
});

els.chipClear.addEventListener("click", clearImageQuery);

els.tileSize.value = localStorage.getItem("tileSize") || 200;
document.documentElement.style.setProperty("--tile", els.tileSize.value + "px");
els.tileSize.addEventListener("input", () => {
  document.documentElement.style.setProperty("--tile", els.tileSize.value + "px");
  localStorage.setItem("tileSize", els.tileSize.value);
});

els.grid.addEventListener("click", (e) => {
  const tile = e.target.closest(".tile");
  if (!tile || e.ctrlKey || e.metaKey || e.shiftKey || e.button !== 0) return;
  e.preventDefault();
  openViewer(Number(tile.dataset.index));
});

$("prev").addEventListener("click", () => step(-1));
$("next").addEventListener("click", () => step(1));
$("v-close").addEventListener("click", () => closeViewer());
$("v-similar").addEventListener("click", () => findSimilar(state.results[state.viewing]));
$("v-copy").addEventListener("click", () => copyPath(state.results[state.viewing]));
$("v-reveal").addEventListener("click", async () => {
  await fetch(`/api/reveal/${state.results[state.viewing].id}`, { method: "POST" });
  toast("Opened in file manager");
});
els.viewer.addEventListener("click", (e) => {
  if (e.target === els.viewer || e.target.tagName === "FIGURE") closeViewer();
});

document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !els.topPanel.hidden) {
    toggleTopPanel(false);
    els.topBtn.focus();
    return;
  }
  if (!els.viewer.hidden) {
    if (e.key === "Escape") closeViewer();
    else if (e.key === "ArrowRight") step(1);
    else if (e.key === "ArrowLeft") step(-1);
    else if (e.key === "s" || e.key === "S") findSimilar(state.results[state.viewing]);
    else return;
    e.preventDefault();
    return;
  }
  const typing = ["INPUT", "TEXTAREA"].includes(document.activeElement.tagName);
  if (e.key === "/" && !typing) {
    e.preventDefault();
    els.q.focus();
    els.q.select();
  }
});

els.reindex.addEventListener("click", async () => {
  await fetch("/api/reindex", { method: "POST" });
  els.reindex.disabled = true;
  pollStatus();
});

new IntersectionObserver((entries) => {
  if (entries.some((e) => e.isIntersecting)) loadMore();
}, { rootMargin: "1500px" }).observe(els.sentinel);

// Drag and drop: a file searches by image; a tile from the grid finds similar.
let dragDepth = 0;
const isExternalDrag = (e) => [...e.dataTransfer.types].some((t) => t === "Files" || t === "text/uri-list");
window.addEventListener("dragenter", (e) => {
  if (!isExternalDrag(e)) return;
  dragDepth++;
  els.drop.hidden = false;
});
window.addEventListener("dragleave", () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) els.drop.hidden = true;
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => {
  e.preventDefault();
  dragDepth = 0;
  els.drop.hidden = true;
  const file = e.dataTransfer.files[0];
  if (file) return searchByFile(file);
  const uri = e.dataTransfer.getData("text/uri-list") || e.dataTransfer.getData("text/plain");
  const m = uri && uri.match(/\/api\/(?:thumb|image)\/(\d+)/);
  if (m) {
    const item = state.results.find((r) => r.id === Number(m[1]));
    if (item) findSimilar(item);
  }
});
window.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) {
    e.preventDefault();
    searchByFile(item.getAsFile());
  }
});

window.addEventListener("popstate", async () => {
  closeViewer(false);
  await readUrl();
  runSearch();
});

// ------------------------------------------------------------------ start

(async () => {
  await Promise.all([readUrl(), loadTopFolders()]);
  runSearch();
  loadFolders();
  pollStatus();
})();
