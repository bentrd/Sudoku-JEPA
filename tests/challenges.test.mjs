import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import test from "node:test";
import {parseGrid, validSolution} from "../docs/grid.mjs";
import {Trace} from "../docs/trace.mjs";

const read = file => readFileSync(new URL("../" + file, import.meta.url), "utf8");
const rows = file => read("benchmark/" + file).trim().split(/\r?\n/).slice(1).map(row => row.split(","));

test("the challenge picker has the ten evaluation grids and no solutions", () => {
  const challenges = JSON.parse(read("docs/challenges.json"));
  const reference = rows("challenges.csv");
  assert.equal(reference.length, 10);
  assert.equal(challenges.length, 10);
  assert.equal(new Set(challenges.map(p => p.id)).size, 10);
  assert.equal(new Set(challenges.map(p => p.grid)).size, 10);
  for (const [label, grid, solution] of reference) {
    const id = label.toLowerCase().replaceAll(" ", "-");
    assert.deepEqual(challenges.find(p => p.id === id), {id, label, grid});
    assert.ok(validSolution(parseGrid(solution), parseGrid(grid)));
  }
});

test("Large pass counts reproduce the published limits on both panels", () => {
  const benchmark = rows("results.csv");
  const extended = new Map(rows("large-extended.csv").map(([id, ...passes]) => [id, passes.map(Number)]));
  assert.equal(benchmark.length, 10000);
  assert.equal(extended.size, 15);
  const full = benchmark.map(row => {
    const first = row.slice(-5).map(Number);
    const counts = extended.get(row[0]) || first;
    assert.equal(first.includes(0), extended.has(row[0]));
    assert.deepEqual(first, counts.map(n => Math.abs(n) <= 5120 ? n : 0));
    return counts;
  });
  const extra = rows("challenges.csv").map(row => row.slice(-5).map(Number));
  const score = (data, limit) => data[0].map((_, i) => data.filter(row => row[i] > 0 && row[i] <= limit).length);
  assert.deepEqual(score(full, 5120), [9999, 9993, 9997, 9995, 10000]);
  assert.deepEqual(score(full, 32768), [10000, 9999, 10000, 9998, 10000]);
  assert.deepEqual(score(full, 131072), [10000, 9999, 10000, 10000, 10000]);
  assert.deepEqual(score(extra, 5120), [8, 6, 8, 7, 8]);
  assert.deepEqual(score(extra, 32768), [10, 9, 9, 7, 10]);
  assert.deepEqual(score(extra, 131072), [10, 10, 10, 8, 10]);
});

test("long traces preserve each interval’s extrema and exact replay data", () => {
  const trace = new Trace(), frames = [{}];
  for (let i = 1; i <= 131072; i++) {
    frames.push({rms: i === 513 ? 999 : (i * 13) % 103});
    trace.append(frames, i);
    if (![1024, 1025, 131072].includes(i)) continue;
    assert.equal(trace.max, 999);
    assert.ok(trace.buckets.length <= 1024);
    assert.equal(frames.length, i + 1);
    assert.equal(trace.buckets.length, Math.ceil(i / trace.interval));
    trace.buckets.forEach(({low, high}, j) => {
      const start = 1 + j * trace.interval;
      const values = frames.slice(start, start + trace.interval).map(f => f.rms);
      assert.equal(low, start + values.indexOf(Math.min(...values)));
      assert.equal(high, start + values.indexOf(Math.max(...values)));
    });
  }
});
