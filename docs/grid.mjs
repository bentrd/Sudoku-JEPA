/** The grid validator is independent of model inference. */
export function parseGrid(text) {
  const clean = text.replace(/[\s|+\-]/g, "").replaceAll(".", "0");
  if (!/^[0-9]{81}$/.test(clean)) throw new Error("Enter 81 digits or dots, one row after another.");
  return Uint8Array.from(clean, Number);
}

export function conflicts(grid) {
  const seen = new Map(), bad = new Set();
  grid.forEach((value, i) => {
    if (!value) return;
    const r = Math.floor(i / 9), c = i % 9;
    const box = 3 * Math.floor(r / 3) + Math.floor(c / 3);
    for (const unit of [r, 9 + c, 18 + box]) {
      const key = unit * 10 + value;
      if (seen.has(key)) bad.add(i).add(seen.get(key));
      else seen.set(key, i);
    }
  });
  return bad;
}

export function validSolution(board, givens) {
  return board.length === 81 &&
    board.every((v, i) => v >= 1 && v <= 9 && (!givens[i] || v === givens[i])) &&
    conflicts(board).size === 0;
}

export function revisions(previous, current) {
  if (!previous) return [];
  const changed = [];
  current.forEach((v, i) => {
    if (previous[i] !== v) changed.push(i);
  });
  return changed;
}
