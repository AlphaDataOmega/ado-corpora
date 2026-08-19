# ado-corpora

Public corpus + model-lens registry for Alpha Data Omega benchmarks and the ΑΔΩ field organism.

**Public to read, locked down to write.** `main` is branch-protected: contributions come by pull request, never direct push or force-push.

- `corpora.json` — the corpus registry (id, kind, size, sha256, source).
- `corpora/<id>/` — corpus data (public-domain texts, generated puzzles/math).
- `models.json` — the model-lens registry (work down the list: feed → hash → rm).
- `lenses/<model>/` — model-lens fingerprints + hashes only (never raw model weights).

Rights: individual corpora keep their own rights (public-domain texts are public-domain; generated sets are CC0). See each entry's `source`/`rights` field.

## corpora.json schema

`corpora.json` is `{"schema": "1", "corpora": [...]}`. Each entry:

| field     | meaning                                                                 |
|-----------|--------------------------------------------------------------------------|
| `id`      | short slug, matches its `corpora/<id>/` directory                       |
| `name`    | human-readable title                                                    |
| `kind`    | `text` (plain prose) or `jsonl` (one JSON record per line)              |
| `path`    | path to the corpus file, relative to repo root                          |
| `size`    | file size in bytes                                                      |
| `records` | line count, for `jsonl` corpora only                                    |
| `sha256`  | content hash of the file at `path` — verify before trusting a checkout  |
| `source`  | provenance: upstream Gutenberg ebook, or the in-repo generator + seed   |
| `rights`  | `public-domain` for upstream texts, `CC0-1.0` for generated sets        |

To verify a corpus after cloning: `sha256sum <path>` and compare against the registry entry.

## Current corpora

- **`pride-and-prejudice`, `moby-dick`, `frankenstein`** — public-domain excerpts (~90KB each) from Project Gutenberg, used as long-context text corpora for benchmarking.
- **`sudoku`** — 200 generated 9x9 sudoku puzzles (30 clues each, checked for a unique solution during generation) with solutions, as JSONL. CC0. Regenerate with `python3 corpora/sudoku/generate.py`.
- **`arithmetic`** — 600 generated add/subtract/multiply/exact-divide problems across 1-6 digit operand sizes, as JSONL. CC0. Regenerate with `python3 corpora/arithmetic/generate.py`.
