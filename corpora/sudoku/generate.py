#!/usr/bin/env python3
"""Generate a CC0 sudoku corpus: N puzzles with unique solutions + solutions,
as JSONL. Each line: {"id": int, "puzzle": "81-char string, 0=blank",
"solution": "81-char string", "clues": int}.
Deterministic given SEED so the corpus is reproducible.

Uses bitmask row/col/box constraints + most-constrained-cell (MRV) ordering
so uniqueness checking during digging stays fast even near-minimal.
"""
import json
import random

SEED = 20260818
N_PUZZLES = 200
MIN_CLUES = 30  # dig target; stop removing once clue count would drop below this
OUT_PATH = "sudoku_puzzles.jsonl"

BOX_OF = [(r // 3) * 3 + (c // 3) for r in range(9) for c in range(9)]


def box_index(r, c):
    return (r // 3) * 3 + (c // 3)


def make_full_grid(rng):
    cells = [0] * 81
    rows = [0] * 9
    cols = [0] * 9
    boxes = [0] * 9

    def fill(pos):
        if pos == 81:
            return True
        r, c = divmod(pos, 9)
        b = box_index(r, c)
        used = rows[r] | cols[c] | boxes[b]
        cand = [v for v in range(1, 10) if not (used >> v) & 1]
        rng.shuffle(cand)
        for v in cand:
            bit = 1 << v
            cells[pos] = v
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            if fill(pos + 1):
                return True
            cells[pos] = 0
            rows[r] &= ~bit
            cols[c] &= ~bit
            boxes[b] &= ~bit
        return False

    fill(0)
    return cells


def count_solutions(cells, limit=2):
    """Count solutions of an 81-cell list (0=blank), stopping at `limit`.
    Uses bitmask constraints + most-constrained-cell ordering for speed."""
    rows = [0] * 9
    cols = [0] * 9
    boxes = [0] * 9
    empties = []
    for pos, v in enumerate(cells):
        r, c = divmod(pos, 9)
        b = box_index(r, c)
        if v == 0:
            empties.append(pos)
        else:
            bit = 1 << v
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit

    count = 0

    def candidates(pos):
        r, c = divmod(pos, 9)
        b = box_index(r, c)
        used = rows[r] | cols[c] | boxes[b]
        return [v for v in range(1, 10) if not (used >> v) & 1]

    def solve(remaining):
        nonlocal count
        if count >= limit:
            return
        if not remaining:
            count += 1
            return
        # pick most-constrained empty cell
        best_pos, best_cand = None, None
        for pos in remaining:
            cand = candidates(pos)
            if best_cand is None or len(cand) < len(best_cand):
                best_pos, best_cand = pos, cand
                if len(cand) <= 1:
                    break
        if not best_cand:
            return  # dead end
        r, c = divmod(best_pos, 9)
        b = box_index(r, c)
        rest = [p for p in remaining if p != best_pos]
        for v in best_cand:
            bit = 1 << v
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            solve(rest)
            rows[r] &= ~bit
            cols[c] &= ~bit
            boxes[b] &= ~bit
            if count >= limit:
                return

    solve(empties)
    return count


def make_puzzle(rng, min_clues=MIN_CLUES):
    solution = make_full_grid(rng)
    puzzle = solution[:]

    positions = list(range(81))
    rng.shuffle(positions)

    removed = 0
    for pos in positions:
        clues_left = 81 - removed
        if clues_left <= min_clues:
            break
        saved = puzzle[pos]
        puzzle[pos] = 0
        if count_solutions(puzzle, limit=2) == 1:
            removed += 1
        else:
            puzzle[pos] = saved

    clues = 81 - removed
    return (
        "".join(str(x) for x in puzzle),
        "".join(str(x) for x in solution),
        clues,
    )


def main():
    rng = random.Random(SEED)
    with open(OUT_PATH, "w") as f:
        for i in range(1, N_PUZZLES + 1):
            puzzle, solution, clues = make_puzzle(rng)
            rec = {
                "id": i,
                "puzzle": puzzle,
                "solution": solution,
                "clues": clues,
            }
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
            if i % 10 == 0:
                print(f"{i}/{N_PUZZLES} generated (clues={clues})", flush=True)


if __name__ == "__main__":
    main()
