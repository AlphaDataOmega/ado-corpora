# ado-corpora

Public corpus + model-lens registry for Alpha Data Omega benchmarks and the ΑΔΩ field organism.

**Public to read, locked down to write.** `main` is branch-protected: contributions come by pull request, never direct push or force-push.

- `corpora.json` — the corpus registry (id, kind, size, sha256, source).
- `corpora/<id>/` — corpus data (public-domain texts, generated puzzles/math).
- `models.json` — the model-lens registry (work down the list: feed → hash → rm).
- `lenses/<model>/` — model-lens fingerprints + hashes only (never raw model weights).
- `tools/` — the model-lens pipeline (`lens_pipeline.py`, `lens_probe.js`, the vendored
  engine under `tools/engine/`, and the frozen `probe_corpus.txt`).

Rights: individual corpora keep their own rights (public-domain texts are public-domain; generated sets are CC0). See each entry's `source`/`rights` field.

---

## Model-lens pipeline — "work down the list"

Every model is turned into a compact **byte-lens fingerprint**: never its weights, only a
hash of the weights plus a reproducible signature of how the model reads bytes. Storage
stays flat — the pipeline **never keeps more than one raw model on disk**.

For each entry in `models.json`, top to bottom:

1. **download** the weights from HuggingFace (skipped if already cached);
2. **derive a byte-lens** from the model's token embeddings — 256 byte vectors projected
   onto their own top-64 principal axes, shaped to drop straight into the ΑΔΩ field's
   encoder slot (`Organism.feed(src, lens)` in `tools/engine/omega.js`);
3. **feed the fixed probe corpus** (`tools/probe_corpus.txt`) *through that lens* with the
   vendored engine, producing a fingerprint (byte-address signature, the field's own
   recognition poles, and a leftover/novelty probe battery);
4. **record** `model_sha256` + `lens_sha256` + `fingerprint.json`;
5. **`rm` the raw weights**, then move to the next model.

### Run it

```bash
python3 tools/lens_pipeline.py --only gpt2      # one model by id
python3 tools/lens_pipeline.py                  # the next pending model
python3 tools/lens_pipeline.py --all            # every pending model, one at a time
```

Flags: `--force` re-lens an already-done model · `--rm-precached` also purge a model that
was in the HF cache before the run (default: leave pre-existing caches alone) ·
`--keep-weights` never delete. Requires `torch`, `transformers`, `safetensors`, `numpy`,
and `node`.

### What lands in git (and what never does)

Committed: `lenses/<id>/fingerprint.json`, `lenses/<id>/hashes.json`, the pipeline, the
vendored engine, the probe corpus. **Never committed** (see `.gitignore`): raw weights
(`*.safetensors`, `*.bin`, …) and the raw derived `*.lens.bin` — only their `sha256`
values are recorded. Anyone can reproduce a fingerprint from the recorded hashes.

### The engine is vendored, not edited

`tools/engine/omega.js` and `tools/engine/tau.js` are **byte-identical copies** of the
ΑΔΩ organism from `Sites/ado.earth/ai/benchmarks/engine`. The pipeline only calls their
public API (`new Organism(); ω.feed(corpus, lens)`); it never modifies the organism. The
lens goes into the exact `feed(src, lens)` slot the engine already documents — the same
slot `bench.js` fills with its model-free `hashLens()`, here filled with a model's byte
geometry instead. `omega_sha256` is stamped into every fingerprint so a lens is always
tied to the engine that read it.

### Proof of concept

`lenses/gpt2/` is the first entry done end-to-end against the already-cached GPT-2:
byte-level-BPE exact byte embeddings (256/256 bytes covered), a 65,536-float lens, and a
reproducible `fingerprint_sha256`. Re-running the probe on the same lens reproduces the
same hash bit-for-bit.
