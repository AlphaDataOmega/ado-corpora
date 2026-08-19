# ado-corpora

Public corpus + model-lens registry for Alpha Data Omega benchmarks and the ΑΔΩ field organism.

**Public to read, locked down to write.** `main` is branch-protected: contributions come by pull request, never direct push or force-push.

- `corpora.json` — the corpus registry (id, kind, size, sha256, source).
- `corpora/<id>/` — corpus data (public-domain texts, generated puzzles/math).
- `models.json` — the model-lens registry (work down the list: feed → hash → rm).
- `lenses/<model>/` — model-lens fingerprints + hashes only (never raw model weights).

Rights: individual corpora keep their own rights (public-domain texts are public-domain; generated sets are CC0). See each entry's `source`/`rights` field.
