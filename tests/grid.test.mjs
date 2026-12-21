import test from "node:test";
import assert from "node:assert/strict";
import { conflicts, parseGrid, revisions, validSolution } from "../docs/grid.mjs";

const solution = "534678912672195348198342567859761423426853791713924856961537284287419635345286179";

test("text import preserves positions and restricts symbols", () => {
  const text = solution.slice(0, 9) + "\n" + ".".repeat(72);
  assert.equal(parseGrid(text).join(""), solution.slice(0, 9) + "0".repeat(72));
  assert.throws(() => parseGrid("1".repeat(80)));
  assert.throws(() => parseGrid("1".repeat(82)));
  assert.throws(() => parseGrid("0".repeat(80) + "x"));
});

test("conflicts identify both givens in each unit", () => {
  for (const other of [8, 72, 10]) {
    const grid = new Uint8Array(81);
    grid[0] = grid[other] = 4;
    assert.deepEqual(conflicts(grid), new Set([0, other]));
  }
});

test("fixed-point validity also requires a complete board and agreement with clues", () => {
  const board = parseGrid(solution);
  const givens = new Uint8Array(81);
  assert.ok(validSolution(board, givens));
  assert.ok(!validSolution(givens, givens));
  givens[0] = 7;
  assert.ok(!validSolution(board, givens));
  const next = board.slice();
  next[12] = next[13];
  assert.ok(!validSolution(next, new Uint8Array(81)));
  assert.deepEqual(revisions(board, next), [12]);
});
