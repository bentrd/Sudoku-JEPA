import { conflicts, parseGrid, revisions, validSolution } from "./grid.mjs";
import { Trace } from "./trace.mjs";
import "./menu.js?v=6";

const el = id => document.getElementById(id);
const model = () => document.querySelector('input[name="model"]:checked').value;
const speed = () => Number(el("speed").value);
const runText = el("run").querySelector("span");
const seed = el("seed");
const limit = el("limit");
const models = {
  tiny: {seed: "53", trainable: "7,072", stored: "9,684"},
  base: {seed: "17", trainable: "61,152", stored: "79,388"},
  large: {seed: "71", trainable: "963,456", stored: "994,580"},
};
const advanced = el("advanced");
const sample = el("sample");
const scrub = el("scrub");
const board = el("board");
const canvas = el("chart");

let givens = new Uint8Array(81);
let frames = [];
let trace = new Trace();
let cursor = 0;
let job = null;
let mode = "idle"; // idle, loading, live, paused, replay
let result = "";
let timer;
let draft;
let inputError = false;
let single = false;
let focusedCell = 0;
let hasSamples = false;
const end = () => frames.length - 1;
const active = () => mode === "loading" || mode === "live";
const stopTimer = () => clearTimeout(timer);
const period = () => speed() ? 1000 / speed() : 0;
const nextLimit = () => [...limit.options].find(option => Number(option.value) > end());

const cells = Array.from({length: 81}, (_, index) => {
  const input = document.createElement("input");
  input.className = "cell";
  input.type = "text";
  input.inputMode = "numeric";
  input.autocomplete = "off";
  input.readOnly = true;
  input.tabIndex = -1;
  input.setAttribute("aria-label", "Row " + (1 + Math.floor(index / 9)) + ", column " + (1 + index % 9));
  input.addEventListener("focus", () => {
    if (!draft) return;
    cells[focusedCell].tabIndex = -1;
    focusedCell = index;
    input.tabIndex = 0;
    input.select();
  });
  input.addEventListener("keydown", event => editKey(event, index));
  input.addEventListener("input", () => {
    if (!draft) return;
    const value = input.value.slice(-1);
    if (/^[0-9.]?$/.test(value)) changeCell(index, Number(value) || 0, Boolean(value));
    else input.value = draft[index] || "";
  });
  input.addEventListener("paste", event => {
    if (!draft) return;
    const text = event.clipboardData.getData("text");
    if (text.trim().length <= 1) return;
    event.preventDefault();
    el("import").value = text;
    importText();
  });
  board.append(input);
  return input;
});

function announce(text, warning = false) {
  const status = el("status");
  if (status.textContent !== text) status.textContent = text;
  status.toggleAttribute("data-warning", warning);
}

function draw() {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const scale = window.devicePixelRatio || 1;
  if (canvas.width !== Math.round(width * scale) || canvas.height !== Math.round(height * scale)) {
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
  ctx.clearRect(0, 0, width, height);
  const css = getComputedStyle(document.documentElement);
  ctx.strokeStyle = css.getPropertyValue("--rule").trim();
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let i = 0; i <= 4; i++) {
    if (i === 2 && (!end() || draft)) continue;
    const y = Math.floor((height - 1) * i / 4) + .5;
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
  }
  ctx.stroke();
  if (end() < 1 || draft) return;
  const x = i => 3 + (width - 6) * i / end();
  const y = i => height - 4 - (height - 8) * frames[i].rms / trace.max;
  ctx.strokeStyle = css.getPropertyValue("--accent").trim();
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(x(1), y(1));
  for (const {low, high} of trace.buckets) {
    const first = Math.min(low, high), last = Math.max(low, high);
    ctx.lineTo(x(first), y(first));
    if (last !== first) ctx.lineTo(x(last), y(last));
  }
  ctx.lineTo(x(end()), y(end()));
  ctx.stroke();
  if (cursor) {
    ctx.fillStyle = ctx.strokeStyle;
    ctx.beginPath();
    ctx.arc(x(cursor), y(cursor), 3, 0, Math.PI * 2);
    ctx.fill();
  }
}

function render() {
  const frame = frames[cursor];
  const editing = Boolean(draft);
  const current = draft || frame.digits;
  const changed = revisions(cursor > 1 ? frames[cursor - 1].digits : null, current);
  const bad = conflicts(current);
  let conflicting = 0;
  cells.forEach((cell, i) => {
    cell.readOnly = !editing;
    cell.tabIndex = editing && focusedCell === i ? 0 : -1;
    const value = String(current[i] || "");
    if (cell.value !== value) cell.value = value;
    const prediction = !editing && !givens[i] && cursor > 0;
    const conflict = (editing || prediction) && bad.has(i);
    if (conflict) conflicting++;
    cell.classList.toggle("predicted", prediction);
    cell.classList.toggle("revised", !editing && changed.includes(i));
    cell.classList.toggle("conflict", conflict);
    cell.setAttribute("aria-invalid", String(conflict));
    const label = editing ? "Edit given" : givens[i] ? "Given" :
      !cursor ? "Blank" : changed.includes(i) ? "Revised prediction" : "Prediction";
    cell.setAttribute("aria-description", label + (conflict ? ", conflict" : ""));
  });

  el("pass").textContent = editing ? 0 : cursor;
  el("total").textContent = !editing && !active() && end() > 0 ? " / " + end() : "";
  el("rms").textContent = cursor && !editing ? Number(frame.rms.toPrecision(4)).toString() : "—";
  el("chart-hint").hidden = end() > 0 && !editing;
  scrub.max = Math.max(1, end());
  scrub.value = editing ? 0 : cursor;
  const locked = !end() || editing || mode === "loading";
  const extend = job && result === "Pass limit";
  limit.disabled = editing || Boolean(job && !extend);
  for (const option of limit.options) option.disabled = Boolean(job && Number(option.value) < end());
  scrub.disabled = locked;
  el("first").disabled = el("prev").disabled = locked || cursor === 0;
  el("next").disabled = locked || (cursor === end() && (!job || job.busy || extend));
  el("last").disabled = locked || cursor === end();
  el("play").disabled = locked;
  el("play").textContent = active() || mode === "replay" ? "Pause" : cursor < end() ? "Play" : "Replay";
  runText.textContent = mode === "loading" ? "Cancel" : extend ? "Continue" :
    job ? active() ? "Stop" : "Resume" : end() ? "Run again" : "Run model";
  el("run").disabled = editing || !givens.some(Boolean);
  el("run").querySelector("path").setAttribute("d", active() ? "M4 4h12v12H4Z" : "M5 3l11 7-11 7Z");
  if (editing) announce("Editing");
  else if (mode === "loading") announce("Loading model…");
  else if (mode === "live") announce("Running");
  else if (mode === "replay") announce("Replaying");
  else if (cursor < end()) announce("Review");
  else if (result) announce(result, result !== "Solved");
  else if (job) announce("Paused");
  else announce("Ready");
  let detail = "Each pass predicts all blank cells together.";
  if (sample.dataset.collection === "challenges" && !cursor) {
    detail = "Some challenges need more passes. Adjust the limit in Advanced settings.";
  }
  if (cursor) {
    const changes = cursor === 1 ? "First prediction" : changed.length + (changed.length === 1 ? " revision" : " revisions");
    detail = changes + " · " + conflicting + (conflicting === 1 ? " conflicting prediction" : " conflicting predictions");
  }
  if (cursor === end() && !job && result === "Solved") detail = "Exact state repeat. The grid satisfies all Sudoku rules and givens.";
  if (cursor === end() && result === "Invalid grid") detail = "The state repeated, but the grid violates Sudoku rules.";
  if (cursor === end() && result === "Pass limit") {
    detail = "No exact repeat by pass " + end().toLocaleString("en-US") + ".";
    if (extend) detail += " Continue from here up to " + nextLimit().textContent + " passes.";
  }
  if (cursor === end() && result === "Stopped") detail = "Run stopped. You can replay the recorded passes.";
  el("detail").textContent = editing ? "Use the arrow keys to move between cells." : detail;
  draw();
}

function closeWorker() {
  job?.worker.terminate();
  job = null;
  single = false;
}

function reset() {
  stopTimer();
  closeWorker();
  cursor = 0;
  result = "";
  mode = "idle";
  frames = [{digits: givens}];
  trace = new Trace();
  el("error").textContent = "";
  render();
}

function fail(message) {
  closeWorker();
  stopTimer();
  mode = "idle";
  result = "Error";
  el("error").textContent = message;
  render();
}

function requestStep() {
  if (!job || job.busy) return;
  job.busy = true;
  job.worker.postMessage({type: "step", fast: !single && speed() === 0, limit: Number(limit.value)});
}

function receive(owner, data) {
  if (owner !== job) return;
  if (data.type === "error") return fail(data.message);
  job.busy = false;
  if (data.type === "ready") {
    mode = "live";
    requestStep();
    render();
    return;
  }
  for (const frame of data.frames) {
    frames.push(frame);
    trace.append(frames, end());
  }
  if (single) cursor++;
  else if (mode === "live") cursor = end();
  single = false;
  if (data.done) {
    result = data.fixed ? validSolution(frames[end()].digits, givens) ? "Solved" : "Invalid grid" : "Pass limit";
    if (data.fixed || !nextLimit()) closeWorker();
    if (mode !== "replay") mode = "idle";
  } else if (mode === "live") {
    timer = setTimeout(requestStep, period());
  }
  render();
}

function start() {
  reset();
  mode = "loading";
  render();
  try {
    const worker = new Worker(new URL("./worker.js?v=6", import.meta.url));
    const owner = {worker, busy: true};
    job = owner;
    worker.onmessage = ({data}) => receive(owner, data);
    worker.onerror = () => {
      if (job === owner) fail("Cannot start the local solver. Reload the page and try again.");
    };
    worker.postMessage({type: "start", grid: givens, seed: seed.value, model: model()});
  } catch {
    fail("The browser could not start a local worker.");
  }
}

function pause() {
  stopTimer();
  single = false;
  mode = job ? "paused" : "idle";
}

function seek(index) {
  pause();
  cursor = Math.min(end(), Math.max(0, index));
  render();
}

function replay() {
  if (active() || mode === "replay") return seek(cursor);
  if (cursor === end()) cursor = 0;
  mode = "replay";
  function tick() {
    if (cursor >= end()) pause();
    render();
    if (mode === "replay") {
      timer = setTimeout(() => {
        cursor = Math.min(end(), cursor + (speed() ? 1 : 16));
        tick();
      }, period() || 16);
    }
  }
  tick();
}

el("run").onclick = () => {
  const previous = mode;
  pause();
  if (!job) return start();
  if (previous === "loading") return reset();
  if (previous === "live") {
    closeWorker();
    result = "Stopped";
  } else {
    if (result === "Pass limit") {
      limit.value = nextLimit().value;
      result = "";
    }
    cursor = end();
    mode = "live";
    requestStep();
  }
  render();
};
el("first").onclick = () => seek(0);
el("last").onclick = () => seek(end());
el("prev").onclick = () => seek(cursor - 1);
el("next").onclick = () => {
  if (cursor < end()) return seek(cursor + 1);
  pause();
  single = true;
  requestStep();
  render();
};
scrub.oninput = () => seek(Number(scrub.value));
el("play").onclick = replay;
advanced.onclick = () => {
  const settings = el("seed-settings");
  settings.hidden = !settings.hidden;
  advanced.setAttribute("aria-expanded", String(!settings.hidden));
};
function selectModel() {
  const config = models[model()];
  seed.value = config.seed;
  const noun = document.createElement("span");
  noun.textContent = " parameters";
  el("spec").replaceChildren(config.trainable + " trainable", noun, " · " + config.stored + " stored values");
  reset();
}
seed.onchange = reset;
limit.onchange = () => {
  if (job && result === "Pass limit" && Number(limit.value) > end()) result = "";
  render();
};
document.querySelectorAll('input[name="model"]').forEach(radio => radio.onchange = selectModel);
new ResizeObserver(draw).observe(canvas);

function validate() {
  const error = inputError ? "Enter 81 digits or dots, one row after another."
    : conflicts(draft).size ? "Remove repeated givens in the highlighted cells."
    : !draft.some(Boolean) ? "Add at least one given."
    : !draft.includes(0) ? "Leave at least one cell blank." : "";
  el("use").disabled = Boolean(error);
  el("error").textContent = error;
  render();
}

function changeCell(index, value, advance) {
  draft[index] = value;
  inputError = false;
  el("import").value = "";
  validate();
  if (advance && index < 80) cells[index + 1].focus();
}

function editKey(event, index) {
  if (!draft || event.ctrlKey || event.metaKey || event.altKey) return;
  const key = event.key;
  const delta = {ArrowUp: -9, ArrowDown: 9, ArrowLeft: -1, ArrowRight: 1}[key];
  if (delta) {
    event.preventDefault();
    cells[index + delta]?.focus();
  } else if (key === "Backspace" || key === "Delete") {
    event.preventDefault();
    const target = key === "Backspace" && !draft[index] && index ? index - 1 : index;
    changeCell(target, 0, false);
    cells[target].focus();
  } else if (/^[0-9.]$/.test(key)) {
    event.preventDefault();
    changeCell(index, Number(key) || 0, true);
  }
}

function importText() {
  const text = el("import").value;
  inputError = false;
  if (text.trim()) {
    try { draft = parseGrid(text); }
    catch { inputError = true; }
  }
  validate();
}

function edit(enable) {
  if (mode === "loading") reset();
  else pause();
  focusedCell = 0;
  draft = enable ? new Uint8Array(81) : null;
  inputError = false;
  el("import").value = "";
  el("editor").hidden = !enable;
  el("legend").hidden = enable;
  for (const control of [sample, seed, limit, el("custom"), ...document.querySelectorAll('input[name="model"]')]) {
    control.disabled = enable;
  }
  sample.disabled = enable || !hasSamples;
  el("error").textContent = "";
  if (enable) {
    if (sample.dataset.id === "custom") draft.set(givens);
    el("use").disabled = !draft.some(Boolean);
  }
  render();
  if (enable) cells[0].focus({preventScroll: true});
  else el("custom").focus({preventScroll: true});
}

el("import").oninput = importText;
el("custom").onclick = () => edit(true);
el("clear").onclick = () => {
  draft.fill(0);
  el("import").value = "";
  inputError = false;
  validate();
  cells[0].focus();
};
el("cancel").onclick = () => edit(false);
el("use").onclick = () => {
  if (el("use").disabled) return;
  const custom = makeOption("custom", "Custom", draft.join(""));
  el("puzzle-list").querySelector('[data-id="custom"]')?.remove();
  el("samples").append(custom);
  el("samples-tab").disabled = false;
  hasSamples = true;
  edit(false);
  selectPuzzle(custom);
  el("run").focus({preventScroll: true});
};

let manualSpeed = false;
el("speed").onchange = () => { manualSpeed = true; };

function selectPuzzle(item) {
  givens = parseGrid(item.dataset.grid);
  sample.dataset.id = item.dataset.id;
  sample.dataset.collection = item.parentElement.id;
  const count = document.createElement("span");
  count.textContent = "· " + item.dataset.count;
  sample.replaceChildren(item.dataset.label, count);
  sample.setAttribute("aria-label", "Puzzle, " + item.getAttribute("aria-label"));
  if (!manualSpeed) el("speed").value = item.parentElement.id === "challenges" ? "0" : "12";
  for (const option of el("puzzle-list").querySelectorAll("[data-id]")) {
    option.setAttribute("aria-pressed", String(option === item));
  }
  reset();
}

function makeOption(id, label, grid) {
  const option = document.createElement("button");
  option.type = "button";
  option.dataset.id = id;
  option.dataset.label = label;
  option.dataset.grid = grid;
  const n = parseGrid(grid).filter(Boolean).length;
  option.dataset.count = n + (n === 1 ? " clue" : " clues");
  option.setAttribute("aria-label", label + ", " + option.dataset.count);
  option.textContent = label;
  if (typeof id === "number" || id === "custom") {
    const count = document.createElement("span");
    count.textContent = option.dataset.count;
    option.append(count);
  }
  option.onclick = () => selectPuzzle(option);
  return option;
}

const params = new URLSearchParams(location.search);
for (const radio of document.querySelectorAll('input[name="model"]')) {
  if (radio.value === params.get("model")) radio.checked = true;
}
selectModel();
const collections = ["samples", "challenges"];
Promise.allSettled(collections.map(async collection => {
  const response = await fetch(collection + ".json");
  if (!response.ok) throw new Error("Missing puzzle collection");
  const puzzles = await response.json();
  if (!puzzles.length) throw new Error("Empty puzzle collection");
  el(collection).replaceChildren(...puzzles.map(p => makeOption(p.id, p.label, p.grid)));
})).then(results => {
  results.forEach((result, i) => {
    el(collections[i] + "-tab").disabled = result.status === "rejected";
  });
  const items = [...el("puzzle-list").querySelectorAll("[data-id]")];
  if (!items.length) throw new Error("No puzzles available");
  hasSamples = true;
  sample.disabled = false;
  selectPuzzle(items.find(item => item.dataset.id === params.get("puzzle")) ||
    items.find(item => item.dataset.id === "8521") || items[0]);
  if (results.some(result => result.status === "rejected")) {
    el("error").textContent = "One puzzle collection failed to load. Reload the page to try again.";
  }
}).catch(() => {
  sample.textContent = "Custom grid";
  hasSamples = false;
  sample.disabled = true;
  el("error").textContent = "The puzzles failed to load. Enter a puzzle or reload the page.";
}).finally(() => {
  el("custom").disabled = false;
});
