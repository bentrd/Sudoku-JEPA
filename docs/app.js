import { conflicts, parseGrid, revisions, validSolution } from "./grid.mjs";
import "./menu.js";

const el = id => document.getElementById(id);
const model = () => document.querySelector('input[name="model"]:checked').value;
const speed = () => Number(el("speed").value);
const runText = el("run").querySelector("span");
const seed = el("seed");
const defaultSeeds = {tiny: "53", base: "17"};
const advanced = el("advanced");
const sample = el("sample");
const scrub = el("scrub");
const board = el("board");
const canvas = el("chart");

let givens = new Uint8Array(81);
let frames = [];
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
  const max = frames.reduce((value, frame) => Math.max(value, frame.rms || 0), 1e-8);
  const y = i => height - 4 - (height - 8) * frames[i].rms / max;
  ctx.strokeStyle = css.getPropertyValue("--accent").trim();
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.moveTo(x(1), y(1));
  for (let i = 2; i <= end(); i++) ctx.lineTo(x(i), y(i));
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

  el("spec").textContent = model() === "base"
    ? "61,152 trainable parameters · 79,388 stored values"
    : "7,072 trainable parameters · 9,684 stored values";
  el("pass").textContent = editing ? 0 : cursor;
  el("total").textContent = !editing && !active() && end() > 0 ? " / " + end() : "";
  el("rms").textContent = cursor && !editing ? Number(frame.rms.toPrecision(4)).toString() : "—";
  el("chart-hint").hidden = end() > 0 && !editing;
  scrub.max = Math.max(1, end());
  scrub.value = editing ? 0 : cursor;
  const locked = !end() || editing || mode === "loading";
  scrub.disabled = locked;
  el("first").disabled = el("prev").disabled = locked || cursor === 0;
  el("next").disabled = locked || (cursor === end() && (!job || job.busy));
  el("last").disabled = locked || cursor === end();
  el("play").disabled = locked;
  el("play").textContent = active() || mode === "replay" ? "Pause" : cursor < end() ? "Play" : "Replay";
  runText.textContent = mode === "loading" ? "Cancel" : job ? active() ? "Stop" : "Resume" : end() ? "Run again" : "Run model";
  el("run").disabled = editing || !givens.some(Boolean);
  el("run").querySelector("path").setAttribute("d", active() ? "M4 4h12v12H4Z" : "M5 3l11 7-11 7Z");
  if (editing) announce("Editing");
  else if (mode === "loading") announce("Loading model…");
  else if (mode === "live") announce("Running");
  else if (mode === "replay") announce("Replaying");
  else if (cursor < end()) announce("Review");
  else if (job) announce("Paused");
  else if (result) announce(result, result !== "Solved");
  else announce("Ready");
  let detail = "Each pass predicts all blank cells together.";
  if (cursor) {
    const changes = cursor === 1 ? "First prediction" : changed.length + (changed.length === 1 ? " revision" : " revisions");
    detail = changes + " · " + conflicting + (conflicting === 1 ? " conflicting prediction" : " conflicting predictions");
  }
  if (cursor === end() && !job && result === "Solved") detail = "Exact state repeat. The grid satisfies all Sudoku rules and givens.";
  if (cursor === end() && result === "Invalid grid") detail = "The state repeated, but the grid violates Sudoku rules.";
  if (cursor === end() && result === "Pass limit") detail = "No exact repeat by pass 5,120. The last prediction is shown.";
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
  job.worker.postMessage({type: "step", fast: !single && speed() === 0});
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
  frames.push(...data.frames);
  if (single) cursor++;
  else if (mode === "live") cursor = end();
  single = false;
  if (data.done) {
    result = data.fixed ? validSolution(frames[end()].digits, givens) ? "Solved" : "Invalid grid" : "Pass limit";
    closeWorker();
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
    const worker = new Worker(new URL("./worker.js", import.meta.url));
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
  seed.value = defaultSeeds[model()];
  reset();
}
seed.onchange = reset;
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
  for (const control of [sample, seed, el("custom"), ...document.querySelectorAll('input[name="model"]')]) {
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
  el("puzzle-list").append(custom);
  edit(false);
  selectPuzzle(custom);
  el("run").focus({preventScroll: true});
};

function selectPuzzle(item) {
  givens = parseGrid(item.dataset.grid);
  sample.dataset.id = item.dataset.id;
  sample.textContent = item.textContent;
  sample.setAttribute("aria-label", "Puzzle: " + item.textContent);
  for (const option of el("puzzle-list").children) {
    option.setAttribute("aria-checked", String(option === item));
  }
  reset();
}

function makeOption(id, label, grid) {
  const option = document.createElement("button");
  option.type = "button";
  option.setAttribute("role", "menuitemradio");
  option.dataset.id = id;
  option.dataset.grid = grid;
  const n = parseGrid(grid).filter(Boolean).length;
  const count = document.createElement("span");
  count.textContent = " · " + n + (n === 1 ? " clue" : " clues");
  option.append(label, count);
  option.onclick = () => selectPuzzle(option);
  return option;
}

selectModel();
fetch("samples.json").then(response => response.json()).then(samples => {
  const items = samples.map(p => makeOption(p.id, p.label, p.grid));
  el("puzzle-list").replaceChildren(...items);
  hasSamples = true;
  sample.disabled = false;
  selectPuzzle(items.find(item => item.dataset.id === "8521") || items[0]);
}).catch(() => {
  sample.textContent = "Custom grid";
  hasSamples = false;
  sample.disabled = true;
  el("error").textContent = "The samples failed to load. Enter a puzzle or reload the page.";
}).finally(() => {
  el("custom").disabled = false;
});
