import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import test from "node:test";

const read = (file) => readFileSync(new URL("../" + file, import.meta.url));
const manifest = JSON.parse(read("docs/models/manifest.json"));
const samples = JSON.parse(read("docs/samples.json"));
const rows = read("benchmark/puzzles.csv").toString().trim().split(/\r?\n/);
const models = { tiny: 9684, base: 79388, large: 994580 };
const seeds = [17, 29, 41, 53, 71];
const sampleSeeds = { tiny: [17, 53], base: [17], large: [71] };

// Reuse a single instance to exercise state resets across grids and widths.
const wasm = new WebAssembly.Module(read("docs/solver.wasm"));
const api = new WebAssembly.Instance(wasm).exports;
api._initialize();
const memory = api.memory.buffer;
const givens = new Uint8Array(memory, api.grid(), 81);
const answer = new Uint8Array(memory, api.answer(), 81);
const gaps = new Float32Array(memory, api.margins(), 81);

function load(model, seed) {
  const file = `${model}-${seed}.bin`;
  const data = read("docs/models/" + file);
  assert.equal(data.length, 4 * models[model]);
  assert.equal(createHash("sha256").update(data).digest("hex"), manifest[file], file);
  new Uint8Array(memory, api.weights(), data.length).set(data);
  return data.length;
}

function puzzle(id) {
  const [number, grid, solution] = rows[id].split(",");
  assert.equal(Number(number), id);
  assert.match(grid, /^[0-9]{81}$/);
  assert.match(solution, /^[1-9]{81}$/);
  return { grid, solution };
}

function solve(bytes, grid, solution, limit, checkPass) {
  givens.set(Array.from(grid, Number));
  assert.equal(api.start(bytes), 0);
  for (let pass = 1; pass <= limit; pass++) {
    const status = api.step();
    assert.ok(status === 0 || status === 1);
    assert.ok(Number.isFinite(api.movement()));
    assert.ok(gaps.every((gap) => Number.isFinite(gap) && gap >= 0));
    assert.ok(answer.every((digit, i) => !givens[i] || digit === givens[i]));
    checkPass?.(pass);
    if (status === 1) {
      assert.equal(answer.join(""), solution);
      assert.equal(api.movement(), 0);
      assert.equal(api.step(), 1, "Fixed point moved on confirmation");
      assert.equal(answer.join(""), solution);
      return pass;
    }
  }
  assert.fail(`No fixed point after ${limit} passes for ${grid}`);
}

test("malformed input invalidates the run", () => {
  for (const model of Object.keys(models)) {
    const bytes = load(model, 17);
    givens.set(Array.from(puzzle(1).grid, Number));
    for (const size of [0, bytes - 1, bytes + 1]) {
      assert.equal(api.start(bytes), 0);
      assert.equal(api.start(size), -1);
      assert.equal(api.step(), -1);
    }
    assert.equal(api.start(bytes), 0);
    givens[80] = 10;
    assert.equal(api.start(bytes), -2);
    assert.equal(api.step(), -1);
    givens[80] = 0;
    assert.equal(api.start(bytes), 0);
    new Float32Array(memory, api.weights(), 1)[0] = NaN;
    assert.equal(api.start(bytes), -3);
    assert.equal(api.step(), -1);
  }
});

test("all released checkpoints solve benchmark puzzle 1", () => {
  const { grid, solution } = puzzle(1);
  assert.equal(Object.keys(manifest).length, Object.keys(models).length * seeds.length);
  for (const model of Object.keys(models)) {
    for (const seed of seeds) solve(load(model, seed), grid, solution, 64);
  }
});

test("Large 71 solves AI Escargot with the challenge givens", () => {
  const challenges = read("benchmark/challenges.csv").toString().trim().split(/\r?\n/);
  const [, grid, solution] = challenges.find(row => row.startsWith("AI Escargot,")).split(",");
  assert.equal(solve(load("large", 71), grid, solution, 5120), 79);
});

// Reference trajectory from MLX, seed 17. Float reductions can differ in WASM.
// Each tuple is [RMS hidden change, cosine gap at r1c3, gap at r2c3].
const traces = {
  tiny: [
    [0.6184122, 0.4606398, 0.0550618],
    [0.3292455, 0.6674933, 0.4590870],
    [0.2149717, 0.7943163, 0.8333454],
  ],
  base: [
    [0.4695821, 0.3236128, 0.2386122],
    [0.2229268, 0.6453692, 0.8290693],
    [0.1479246, 1.0550295, 1.0050175],
  ],
  large: [
    [0.4703558, 0.3359866, 0.2285395],
    [0.2224565, 0.6601441, 0.8197022],
    [0.1472924, 1.0563813, 1.0013859],
  ],
};

for (const model of Object.keys(models)) {
  test(`${model} matches the early MLX trajectory on seed 17`, () => {
    const grid = "530070000600195000098000060800060003400803001700020006060000280000419005000080079";
    const solution = "534678912672195348198342567859761423426853791713924856961537284287419635345286179";
    const steps = solve(load(model, 17), grid, solution, 8, (pass) => {
      const expected = traces[model][pass - 1];
      if (!expected) return;
      const actual = [api.movement(), gaps[2], gaps[11]];
      for (const [i, value] of actual.entries()) {
        assert.ok(Math.abs(value - expected[i]) < 1e-5, `Pass ${pass}: ${value} vs ${expected[i]}`);
      }
    });
    assert.equal(steps, 8);
  });

  for (const seed of sampleSeeds[model]) {
    test(`${model} solves all ten benchmark samples on seed ${seed}`, (t) => {
      const bytes = load(model, seed);
      assert.equal(samples.length, 10);
      assert.equal(new Set(samples.map((s) => s.id)).size, samples.length);
      for (const sample of samples) {
        const { grid, solution } = puzzle(sample.id);
        assert.equal(sample.grid, grid);
        const steps = solve(bytes, grid, solution, 5120);
        t.diagnostic(`${sample.label} (ID ${sample.id}) took ${steps} passes`);
      }
    });
  }
}
