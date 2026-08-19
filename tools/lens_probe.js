#!/usr/bin/env node
'use strict';
// lens_probe.js — feed one model byte-lens through the vendored ΑΔΩ field and emit a
// compact, deterministic fingerprint as JSON on stdout.
//
// This file does NOT edit the organism. It loads the vendored engine (tools/engine/omega.js,
// byte-identical to Sites/ado.earth/ai/benchmarks/engine/omega.js) and calls its public
// API only: new Organism(); ω.feed(corpus, lens). The lens is a Float32Array(256*DIM)
// exactly the shape ω.feed()'s second argument expects — the same slot bench.js fills
// with hashLens(). Here it is filled with a model's byte-embedding geometry instead.
//
// Usage:
//   node lens_probe.js --engine ./engine --lens /path/lens.bin --corpus ./probe_corpus.txt
//
// The lens file is raw little-endian float32, 256*DIM = 256*256 = 65536 values, row-major
// EN[b*DIM + j]. Author: Alpha Data Omega, LLC.

const fs = require('fs'), path = require('path'), crypto = require('crypto');

const argv = process.argv.slice(2);
const arg = (k, d) => { const i = argv.indexOf('--' + k); return i >= 0 ? argv[i + 1] : d; };

const engineDir = path.resolve(arg('engine', path.join(__dirname, 'engine')));
const lensPath  = path.resolve(arg('lens'));
const corpusPath = path.resolve(arg('corpus', path.join(__dirname, 'probe_corpus.txt')));

const M = require(path.join(engineDir, 'omega.js'));
const { Organism, DIM, FILL } = M;

// ---- load the lens: raw float32 EN[256*DIM] ----
const raw = fs.readFileSync(lensPath);
const nfloat = 256 * DIM;
if (raw.length !== nfloat * 4)
  throw new Error(`lens size ${raw.length} != expected ${nfloat * 4} (256*${DIM}*4)`);
const EN = new Float32Array(nfloat);
for (let i = 0; i < nfloat; i++) EN[i] = raw.readFloatLE(i * 4);

// ---- load the probe corpus as BYTES (latin1: one char, one byte) ----
const corpus = fs.readFileSync(corpusPath, 'latin1');
const probeSha = crypto.createHash('sha256').update(fs.readFileSync(corpusPath)).digest('hex');
const lensSha  = crypto.createHash('sha256').update(raw).digest('hex');

// ---- feed the corpus THROUGH the model lens ----
const ω = new Organism();
ω.feed(corpus, EN);

// hear()/poles are lazy; force them so the fingerprint captures the field's own poles.
ω.measurePoles();
ω.measureOrderPole();

// ---- byte-address signature -------------------------------------------------------
// For every byte the field kept alive, its three-face R4 address. Canonicalised and
// hashed: this is the model lens's stamp on the alphabet — two models that read bytes
// into the same relational geometry get the same addr_sha256, two that don't, don't.
const live = [];
for (let b = 0; b < 256; b++) if (ω.addr.has(b)) live.push(b);
live.sort((a, b) => a - b);

const addrLines = [];
const level0 = new Array(256).fill('.');   // human-readable per-byte level-0 first trit
for (const b of live) {
  const A = ω.addr.get(b);                 // [face0, face1, face2], each an int[] R4 path
  const f = A.map(x => (x && x.length ? x.join('') : '-'));
  addrLines.push(b + ':' + f.join(','));
  const t = (A && A[0] && A[0].length) ? A[0][0] : 0;
  level0[b] = String(t);
}
const addrSha = crypto.createHash('sha256').update(addrLines.join('\n')).digest('hex');

// ---- probe battery: fixed, deterministic slices read back through the field ----------
// Pure function of (corpus, lens): fixed lengths x fixed start fractions. No RNG here.
const B = Buffer.from(corpus, 'latin1');
const N = B.length;
const LENGTHS = [120, 200, 300, 450];
const FRACS = [0.08, 0.24, 0.40, 0.56, 0.72, 0.88];
const probes = [];
for (const L of LENGTHS) for (const fr of FRACS) {
  let s = Math.floor(fr * N); if (s + L > N) s = Math.max(0, N - L);
  const ctx = B.toString('latin1', s, s + L);
  const h = ω.hear(ctx);
  if (h.verdict === 'nowhere to land') { probes.push({ L, fr, land: false }); continue; }
  probes.push({ L, fr, land: true, speaks: !!h.speaks, inOrder: !!h.inOrder,
                leftover: h.leftover, novelty: h.novelty, verdict: h.verdict });
}

const landed = probes.filter(p => p.land);
const nums = arr => {
  const y = arr.filter(x => Number.isFinite(x)).sort((a, b) => a - b);
  if (!y.length) return null;
  const q = f => y[Math.min(y.length - 1, Math.floor(f * y.length))];
  const mean = y.reduce((a, b) => a + b, 0) / y.length;
  return { n: y.length, min: y[0], p25: q(0.25), median: q(0.5), p75: q(0.75),
           max: y[y.length - 1], mean };
};

const fingerprint = {
  schema: 'ado.model-lens.fingerprint/1',
  engine: {
    omega_sha256: crypto.createHash('sha256').update(fs.readFileSync(path.join(engineDir, 'omega.js'))).digest('hex'),
    DIM, FILL
  },
  probe_corpus: { path: path.basename(corpusPath), bytes: N, sha256: probeSha },
  lens: { path: path.basename(lensPath), floats: nfloat, sha256: lensSha },
  feed: {
    live_bytes: live.length,
    positions: ω.pos.length,
    trie_nodes: ω.trie.size,
    window: ω.window,
    target: ω.target,
    poles: ω.poles,               // { answered, stranger }  — recognises its own words
    orderPoles: ω.orderPoles      // { ordered, scrambled }  — recognises its own order
  },
  address: {
    // 256-char map, one char per byte value: level-0 first R4 trit (0..3), '.' = dead.
    level0_map: level0.join(''),
    addr_sha256: addrSha
  },
  probes: {
    total: probes.length,
    landed: landed.length,
    speak_rate: landed.length ? landed.filter(p => p.speaks).length / landed.length : 0,
    inorder_rate: landed.length ? landed.filter(p => p.inOrder).length / landed.length : 0,
    leftover: nums(landed.map(p => p.leftover)),
    novelty: nums(landed.map(p => p.novelty))
  }
};

// stable fingerprint hash over the canonical, model-distinguishing fields
const canon = JSON.stringify({
  omega: fingerprint.engine.omega_sha256,
  probe: probeSha, lens: lensSha,
  feed: fingerprint.feed, address: fingerprint.address, probes: fingerprint.probes
});
fingerprint.fingerprint_sha256 = crypto.createHash('sha256').update(canon).digest('hex');

process.stdout.write(JSON.stringify(fingerprint, null, 2) + '\n');
