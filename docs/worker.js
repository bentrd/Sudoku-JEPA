// The page requests updates on demand. One worker owns one checkpoint and one grid.
let engine;
let pass = 0;

async function fetchFile(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error("Could not load the inference files. Reload the page and try again.");
  return response;
}

async function start({model, seed, grid}) {
  const name = model + "-" + seed + ".bin";
  const [wasm, params, manifest] = await Promise.all([
    fetchFile("solver.wasm?v=6").then(r => r.arrayBuffer()),
    fetchFile("models/" + name).then(r => r.arrayBuffer()),
    fetchFile("models/manifest.json?v=6").then(r => r.json()),
  ]);
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", params));
  const hex = Array.from(hash, b => b.toString(16).padStart(2, "0")).join("");
  if (hex !== manifest[name]) throw new Error("The model failed its integrity check. Try a hard refresh.");
  try {
    engine = (await WebAssembly.instantiate(wasm, {})).instance.exports;
  } catch {
    throw new Error("This viewer requires a browser with WebAssembly SIMD.");
  }
  engine._initialize?.();
  const memory = engine.memory.buffer;
  const length = {tiny: 9684, base: 79388, large: 994580}[model] * 4;
  if (params.byteLength !== length || grid.length !== 81) throw new Error("Invalid input shape.");
  new Uint8Array(memory, engine.weights(), length).set(new Uint8Array(params));
  new Uint8Array(memory, engine.grid(), 81).set(grid);
  if (engine.start(length) !== 0) throw new Error("Unable to initialize the predictor.");
  postMessage({type: "ready"});
}

function advance(fast, limit) {
  if (![5120, 32768, 131072].includes(limit) || pass >= limit) throw new Error("Invalid pass limit.");
  const frames = [];
  const until = performance.now() + 16;
  let fixed = false;
  do {
    const status = engine.step();
    if (status < 0) throw new Error("Inference stopped after a numerical error.");
    const digits = new Uint8Array(engine.memory.buffer, engine.answer(), 81).slice();
    frames.push({digits, rms: engine.movement()});
    pass++;
    fixed = status === 1;
    if (fixed && engine.step() !== 1) throw new Error("A state repeat could not be confirmed.");
  } while (fast && !fixed && pass < limit && frames.length < 32 && performance.now() < until);
  postMessage({type: "frames", frames, fixed, done: fixed || pass === limit});
}

self.onmessage = async ({data}) => {
  try {
    if (data.type === "start") await start(data);
    else if (data.type === "step") advance(data.fast, data.limit);
  } catch (error) {
    postMessage({type: "error", message: error.message});
  }
};
