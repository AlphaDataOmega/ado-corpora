#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lens_pipeline.py — the storage-safe MODEL-LENS pipeline for ado-corpora.

Work down models.json, one model at a time, NEVER keeping more than one raw model on
disk:

    download (HuggingFace) if absent
      -> derive a compact byte-LENS from the model's token embeddings
      -> feed a fixed probe corpus THROUGH that lens via the vendored ΑΔΩ field
      -> record model_sha256 + lens_sha256 + fingerprint JSON
      -> rm the raw weights
      -> next model

What is pushed to git: fingerprints (lenses/<id>/fingerprint.json), hashes
(lenses/<id>/hashes.json), this script, the vendored engine, and the probe corpus.
NEVER the raw model weights, and NEVER the raw lens.bin (it is derived from weights;
only its sha256 is recorded). See .gitignore.

The LENS (reference: Sites/ado.earth/ai/benchmarks/engine/omega.js).
------------------------------------------------------------------
omega.js's Organism.feed(src, lens) takes an optional second argument: a
Float32Array(256*DIM) that REPLACES the corpus-derived byte encoder. Its own comment:

    "a lens lets you substitute a hash, a model's byte embeddings, or anything else that
     assigns 256 vectors, and measure what the encoder is actually worth."

bench.js fills that slot with hashLens() (a model-free PRNG encoder). We fill it with a
MODEL's byte-embedding geometry instead, built to mirror the derived encoder EXACTLY:

    derived:  EN[a*DIM + j] = V[a*FILL + j] * sqrt(|lam_j|)
              (V = unit eigenvectors of the corpus byte-coherence matrix, lam = eigenvalues)

    model:    EN[b*DIM + j] = U[b, j] * S_j        (j < FILL, else 0)
              (U,S from the SVD of the model's centered 256 byte-embeddings;
               U[:,j] is the unit axis over bytes, S_j = sqrt(energy) along it)

Same shape, same fill (FILL axes populated, the rest the null channel). We are NOT
editing the organism: omega.js/tau.js are vendored byte-identical under tools/engine/,
and the fingerprint is produced by tools/lens_probe.js calling the engine's public API.
tile() normalises each byte by its own mean|EN|, so the global scale of the lens cancels
— only the relational geometry of the model's byte space survives into the fingerprint.

Author: Alpha Data Omega, LLC.  License: CC0 (see LICENSE).
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

# ---- geometry constants, mirrored from omega.js (do NOT diverge) --------------------
DIM = 256    # omega.js: const DIM = 256
FILL = 64    # omega.js: const FILL = 64  (how many axes carry signal; the rest are null)

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ENGINE_DIR = HERE / "engine"
PROBE_CORPUS = HERE / "probe_corpus.txt"
LENSES_DIR = REPO / "lenses"
MODELS_JSON = REPO / "models.json"
WORK_DIR = HERE / ".lens_work"   # gitignored scratch for lens.bin


# ------------------------------------------------------------------ hashing helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_weights(model_dir: Path) -> tuple[str, list[str]]:
    """Content-address the raw weights: sha256 over the sorted weight files' bytes,
    domain-separated by filename so two models can never collide by concatenation."""
    weights = sorted(
        [p for p in model_dir.rglob("*") if p.is_file()
         and p.suffix in (".safetensors", ".bin", ".pt", ".gguf")
         and "tokenizer" not in p.name],
        key=lambda p: p.name,
    )
    if not weights:
        raise RuntimeError(f"no weight files found under {model_dir}")
    h = hashlib.sha256()
    names = []
    for w in weights:
        names.append(w.name)
        h.update(w.name.encode("utf-8"))
        h.update(b"\0")
        with open(w, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest(), names


# ------------------------------------------------------------------ HF cache plumbing
def hf_repo_dirname(repo_id: str) -> str:
    return "models--" + repo_id.replace("/", "--")


def cache_root() -> Path:
    from huggingface_hub.constants import HF_HUB_CACHE
    return Path(HF_HUB_CACHE)


def is_cached(repo_id: str) -> bool:
    d = cache_root() / hf_repo_dirname(repo_id)
    snaps = d / "snapshots"
    if not snaps.is_dir():
        return False
    # at least one snapshot with a weight file present (resolved through the symlink)
    for snap in snaps.iterdir():
        for p in snap.rglob("*"):
            if p.is_file() and p.suffix in (".safetensors", ".bin", ".pt", ".gguf"):
                return True
    return False


def download(repo_id: str) -> Path:
    from huggingface_hub import snapshot_download
    local = snapshot_download(
        repo_id,
        allow_patterns=[
            "*.safetensors", "*.json", "*.txt", "*.model",
            "tokenizer*", "merges.txt", "vocab.json",
        ],
    )
    return Path(local)


def resolve_snapshot(repo_id: str) -> Path:
    """Path to the resolved snapshot dir for an already-cached repo."""
    from huggingface_hub import snapshot_download
    local = snapshot_download(repo_id, local_files_only=True,
                              allow_patterns=["*.safetensors", "*.json", "*.txt",
                                              "*.model", "tokenizer*", "merges.txt",
                                              "vocab.json"])
    return Path(local)


def purge_repo(repo_id: str) -> None:
    """Remove the whole cached repo (weights + blobs) to reclaim disk."""
    d = cache_root() / hf_repo_dirname(repo_id)
    if d.is_dir():
        shutil.rmtree(d, ignore_errors=True)


# ------------------------------------------------------------------ byte embeddings
def _bytes_to_unicode():
    """Standard byte-level BPE (GPT-2) reversible byte<->unicode map."""
    bs = (list(range(ord("!"), ord("~") + 1))
          + list(range(ord("¡"), ord("¬") + 1))
          + list(range(ord("®"), ord("ÿ") + 1)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def load_embedding_matrix(model_dir: Path) -> np.ndarray:
    """Load the token embedding matrix [vocab, hidden] from safetensors, trying the
    common key names across architectures."""
    from safetensors import safe_open
    candidates = [
        "wte.weight", "transformer.wte.weight",
        "model.embed_tokens.weight", "embed_tokens.weight",
        "tok_embeddings.weight", "model.tok_embeddings.weight",
        "embeddings.word_embeddings.weight",
        "gpt_neox.embed_in.weight", "word_embeddings.weight",
        "shared.weight",  # T5
    ]
    st_files = sorted(model_dir.glob("*.safetensors"))
    # handle sharded models via the index
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        wm = json.loads(index.read_text())["weight_map"]
        for key in candidates:
            if key in wm:
                shard = model_dir / wm[key]
                with safe_open(shard, "np") as f:
                    return np.asarray(f.get_tensor(key), dtype=np.float64)
    for st in st_files:
        with safe_open(st, "np") as f:
            keys = set(f.keys())
            for key in candidates:
                if key in keys:
                    return np.asarray(f.get_tensor(key), dtype=np.float64)
            # last resort: any 2D tensor whose name ends in embed*.weight
            for key in f.keys():
                kl = key.lower()
                if kl.endswith("weight") and ("embed" in kl or "wte" in kl):
                    t = np.asarray(f.get_tensor(key), dtype=np.float64)
                    if t.ndim == 2:
                        return t
    raise RuntimeError(f"could not locate a token-embedding matrix in {model_dir}")


def byte_embeddings(model_dir: Path, repo_id: str) -> tuple[np.ndarray, dict]:
    """Return a (256, hidden) matrix: one embedding vector per byte value 0..255.
    Exact for byte-level BPE (GPT-2 family); a deterministic tokenizer-averaging
    fallback otherwise. Rows for bytes with no representation are left zero (they land
    in the null channel, exactly like the derived encoder's empty dims)."""
    emb = load_embedding_matrix(model_dir)          # [vocab, hidden]
    vocab_size, hidden = emb.shape
    out = np.zeros((256, hidden), dtype=np.float64)
    covered = 0
    method = None

    # --- byte-level BPE exact path -------------------------------------------------
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    vocab = tok.get_vocab()  # token-string -> id
    b2u = _bytes_to_unicode()
    if all(b2u[b] in vocab for b in range(256)):
        method = "byte-bpe-exact"
        for b in range(256):
            out[b] = emb[vocab[b2u[b]]]
            covered += 1
    else:
        # --- generic fallback: average the token embeddings the byte encodes to -----
        method = "tokenizer-average"
        for b in range(256):
            ch = bytes([b]).decode("latin1")
            try:
                ids = tok.encode(ch, add_special_tokens=False)
            except Exception:
                ids = []
            ids = [i for i in ids if 0 <= i < vocab_size]
            if ids:
                out[b] = emb[ids].mean(axis=0)
                covered += 1

    meta = {"vocab_size": int(vocab_size), "hidden": int(hidden),
            "byte_method": method, "bytes_covered": covered}
    return out, meta


# ------------------------------------------------------------------ lens construction
def build_lens(byte_emb: np.ndarray) -> np.ndarray:
    """Model byte-embeddings -> EN[256*DIM] float32, mirroring omega.js's derived
    encoder: unit axes over bytes (SVD U) scaled by sqrt(energy) (S), FILL axes filled,
    the rest zero. Deterministic (signs fixed)."""
    covered = np.abs(byte_emb).sum(axis=1) > 0
    mu = byte_emb[covered].mean(axis=0) if covered.any() else np.zeros(byte_emb.shape[1])
    X = byte_emb.copy()
    X[covered] -= mu                       # centre only the real rows; dead rows stay 0
    # SVD: X = U S Vt.  scores = U*S = X @ V.  U[:,j] is the unit axis over the 256 bytes.
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    k = min(FILL, Vt.shape[0])
    scores = U[:, :k] * S[:k]              # (256, k)  == X @ Vt[:k].T
    # deterministic sign: make the largest-|value| loading of each axis positive
    for j in range(k):
        row = Vt[j]
        s = np.sign(row[np.argmax(np.abs(row))])
        if s < 0:
            scores[:, j] *= -1.0
    EN = np.zeros((256, DIM), dtype=np.float32)
    EN[:, :k] = scores.astype(np.float32)
    return EN.reshape(-1)                   # row-major EN[b*DIM + j]


def run_probe(lens_bin: Path) -> dict:
    """Feed the fixed probe corpus through the lens with the vendored engine."""
    cmd = ["node", str(HERE / "lens_probe.js"),
           "--engine", str(ENGINE_DIR),
           "--lens", str(lens_bin),
           "--corpus", str(PROBE_CORPUS)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"lens_probe.js failed:\n{res.stderr}")
    return json.loads(res.stdout)


# ------------------------------------------------------------------ registry
def load_models() -> dict:
    return json.loads(MODELS_JSON.read_text())


def save_models(reg: dict) -> None:
    MODELS_JSON.write_text(json.dumps(reg, indent=2, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ per-model
def process_model(entry: dict, args) -> str:
    mid = entry["id"]
    repo_id = entry["hf_repo"]
    print(f"\n=== {mid}  ({repo_id}) ===", flush=True)

    was_cached = is_cached(repo_id)
    if was_cached:
        print("  cached: yes (present before this run)", flush=True)
        model_dir = resolve_snapshot(repo_id)
    else:
        print("  cached: no -> downloading ...", flush=True)
        model_dir = download(repo_id)
    print(f"  weights at {model_dir}", flush=True)

    downloaded_this_run = not was_cached
    try:
        model_sha, weight_files = sha256_weights(model_dir)
        print(f"  model_sha256 {model_sha[:16]}...  ({len(weight_files)} file(s))", flush=True)

        byte_emb, meta = byte_embeddings(model_dir, repo_id)
        print(f"  byte-emb: {meta['byte_method']}  covered {meta['bytes_covered']}/256  "
              f"hidden={meta['hidden']} vocab={meta['vocab_size']}", flush=True)

        EN = build_lens(byte_emb)
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        lens_bin = WORK_DIR / f"{mid}.lens.bin"
        EN.tofile(lens_bin)
        lens_sha = sha256_file(lens_bin)
        print(f"  lens_sha256  {lens_sha[:16]}...  ({lens_bin.stat().st_size} bytes)", flush=True)

        fp = run_probe(lens_bin)
        if fp["lens"]["sha256"] != lens_sha:
            raise RuntimeError("lens sha mismatch between python and node")
        print(f"  fingerprint  {fp['fingerprint_sha256'][:16]}...  "
              f"live={fp['feed']['live_bytes']} window={fp['feed']['window']} "
              f"speak_rate={fp['probes']['speak_rate']:.3f}", flush=True)

        out_dir = LENSES_DIR / mid
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "fingerprint.json").write_text(json.dumps(fp, indent=2, ensure_ascii=False) + "\n")

        hashes = {
            "id": mid,
            "hf_repo": repo_id,
            "model_sha256": model_sha,
            "model_weight_files": weight_files,
            "lens_sha256": lens_sha,
            "probe_corpus_sha256": fp["probe_corpus"]["sha256"],
            "omega_sha256": fp["engine"]["omega_sha256"],
            "fingerprint_sha256": fp["fingerprint_sha256"],
            "hidden": meta["hidden"],
            "vocab_size": meta["vocab_size"],
            "byte_method": meta["byte_method"],
            "bytes_covered": meta["bytes_covered"],
        }
        (out_dir / "hashes.json").write_text(json.dumps(hashes, indent=2, ensure_ascii=False) + "\n")

        entry["status"] = "lensed"
        entry["model_sha256"] = model_sha
        entry["lens_sha256"] = lens_sha
        entry["fingerprint_sha256"] = fp["fingerprint_sha256"]
        return "lensed"
    finally:
        # STRICT disk discipline: never keep more than one raw model on disk. Remove
        # what we downloaded; leave a pre-existing cache alone unless --rm-precached.
        if downloaded_this_run and not args.keep_weights:
            print("  rm weights (downloaded this run)", flush=True)
            purge_repo(repo_id)
        elif was_cached and args.rm_precached and not args.keep_weights:
            print("  rm weights (--rm-precached)", flush=True)
            purge_repo(repo_id)
        else:
            print("  keep weights (pre-existing cache; use --rm-precached to purge)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="ado-corpora model-lens pipeline")
    ap.add_argument("--only", help="process only this model id")
    ap.add_argument("--all", action="store_true", help="process every pending model")
    ap.add_argument("--force", action="store_true", help="re-process even if already lensed")
    ap.add_argument("--keep-weights", action="store_true",
                    help="never delete weights (overrides rm)")
    ap.add_argument("--rm-precached", action="store_true",
                    help="also purge models that were cached before this run")
    args = ap.parse_args()

    reg = load_models()
    models = reg["models"]

    def pending(e):
        if args.force:
            return True
        return e.get("status", "pending") not in ("lensed",)

    if args.only:
        targets = [e for e in models if e["id"] == args.only]
        if not targets:
            sys.exit(f"no model with id {args.only!r} in models.json")
    elif args.all:
        targets = [e for e in models if pending(e)]
    else:
        targets = [next((e for e in models if pending(e)), None)]
        targets = [t for t in targets if t]
        if not targets:
            print("nothing pending. use --force or --only <id>.")
            return

    done, failed = [], []
    for entry in targets:
        try:
            process_model(entry, args)
            done.append(entry["id"])
        except Exception as e:
            entry["status"] = "error"
            entry["error"] = str(e)
            failed.append((entry["id"], str(e)))
            print(f"  ERROR: {e}", flush=True)
        finally:
            save_models(reg)   # persist progress after every model

    print("\n---- summary ----")
    print("processed:", ", ".join(done) or "(none)")
    if failed:
        print("failed:", ", ".join(f"{i} ({m})" for i, m in failed))
    pend = [e["id"] for e in models if e.get("status", "pending") not in ("lensed",)]
    print("pending:", ", ".join(pend) or "(none)")


if __name__ == "__main__":
    main()
