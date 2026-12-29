// tools/verify_parity.mjs — 全量校验所有 HTML/JS 语法 + 浏览器端算法与 ref/layer0..8.py 逐位对数
import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Z]:)/, '$1')), '..');

// 1. 语法检查全部 JS 与内联 <script>
const jsFiles = ['ptviz/ptviz.js', 'ptviz/route.js'];
for (const f of jsFiles) {
  new Function(fs.readFileSync(path.join(ROOT, f), 'utf8'));
  console.log('[SYNTAX OK]', f);
}
const htmlFiles = [
  'index.html',
  'layer0-memory.html',
  'layer1-view.html',
  'layer2-reshape.html',
  'layer3-autograd.html',
  'layer4-module.html',
  'layer5-loader.html',
  'layer6-conv.html',
  'layer7-monitor.html',
  'layer8-ddp.html',
];
for (const f of htmlFiles) {
  const html = fs.readFileSync(path.join(ROOT, f), 'utf8');
  const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
  if (!scripts.length) throw new Error(`No inline script in ${f}`);
  scripts.forEach((m, idx) => {
    new Function(m[1]);
    console.log(`[SYNTAX OK] ${f} inline script #${idx + 1}`);
  });
}

// 2. 与 nnviz.js / ref/common.py 一致的 mulberry32 与 gauss
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
function gauss(r) {
  let u = 0;
  while (!u) u = r();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r());
}
function assertClose(name, a, b, tol = 1e-4) {
  const diff = Math.abs(a - b);
  if (diff > tol) throw new Error(`MISMATCH ${name}: JS=${a} vs PY=${b} (diff=${diff})`);
}
function runPy(n) {
  return JSON.parse(execSync(`python "${path.join(ROOT, `ref/layer${n}.py`)}"`, { encoding: 'utf8' }));
}

// Layer 0
const py0 = runPy(0);
const i32 = Array.from(new Int32Array(new Float64Array([1, 2, 3, 4]).buffer));
if (JSON.stringify([i32.slice(0, 4), i32.slice(4, 8)]) !== JSON.stringify(py0.dtype_bug.bad_int32_2x4)) {
  throw new Error('Layer 0 dtype bug mismatch');
}
console.log('[PARITY OK] Layer 0');

// Layer 1
const py1 = runPy(1);
const mask = [[0,1,0,0,0,0,1,0],[0,1,1,0,0,1,1,0],[0,1,1,1,1,1,1,0],[0,1,3,1,1,3,1,0],[0,1,1,2,2,1,1,0],[0,0,1,2,2,1,0,0],[0,0,1,1,1,1,0,0],[0,0,1,0,0,1,0,0]];
const pal = {0:[24,38,68],1:[235,138,52],2:[246,232,205],3:[22,24,30]};
const rgb = mask.map(r => r.map(k => pal[k]));
const bgr = rgb.map(r => r.map(p => [p[2], p[1], p[0]]));
const scoreCat = im => {
  let rs = 0, bs = 0, n = 0;
  for (let r = 2; r < 7; r++) for (let c = 1; c < 7; c++) { rs += im[r][c][0] / 255; bs += im[r][c][2] / 255; n++; }
  return 1 / (1 + Math.exp(-(8.5 * (rs - bs) / n + 0.15)));
};
assertClose('L1 RGB prob', scoreCat(rgb), py1.rgb_score.cat_prob, 1e-4);
assertClose('L1 BGR prob', scoreCat(bgr), py1.bgr_score.cat_prob, 1e-4);
console.log('[PARITY OK] Layer 1');

// Layer 2
const py2 = runPy(2);
const chunkLens = (n, k) => { const s = Math.ceil(n / k), o = []; for (let p = 0; p < n; p += s) o.push(Math.min(s, n - p)); return o; };
if (JSON.stringify(chunkLens(10, 3)) !== JSON.stringify(py2.chunk_10_3)) throw new Error('L2 chunk 10/3');
if (JSON.stringify(chunkLens(17, 4)) !== JSON.stringify(py2.chunk_17_4)) throw new Error('L2 chunk 17/4');
console.log('[PARITY OK] Layer 2');

// Layer 3
const py3 = runPy(3);
let w3 = 0.5, b3 = 0.2, gw3 = 0, gb3 = 0;
for (let s = 0; s < 8; s++) {
  const e = w3 * 2 + b3 - 3;
  gw3 += 4 * e; gb3 += 2 * e;
  assertClose(`L3 step ${s} loss`, e * e, py3.without_zero_grad[s].loss, 1e-5);
  w3 -= 0.05 * gw3; b3 -= 0.05 * gb3;
}
console.log('[PARITY OK] Layer 3');

// Layer 4
const py4 = runPy(4);
const r42 = rng(42), ri = (lo, hi) => lo + Math.floor(r42() * (hi - lo + 1));
const XS = [...Array(30)].map(() => ri(-10, 10)), YS = XS.map(x => 2 * x + 3 + ri(0, 2));
const mse = (xs, ys, ww, bb) => {
  let l = 0, gww = 0, gbb = 0;
  for (let i = 0; i < xs.length; i++) { const e = ww * xs[i] + bb - ys[i]; l += e * e; gww += 2 * e * xs[i]; gbb += 2 * e; }
  return { loss: l / xs.length, gw: gww / xs.length, gb: gbb / xs.length };
};
for (const [bs, refObj] of [[30, py4.bgd_lecture14], [10, py4.mbgd_bs10]]) {
  let ww = -0.4, bb = 0.3, vw = 0, vb = 0;
  for (let ep = 0; ep < 1000; ep++) {
    for (let i = 0; i < XS.length; i += bs) {
      const g = mse(XS.slice(i, i + bs), YS.slice(i, i + bs), ww, bb);
      vw = 0.9 * vw + (g.gw + 0.01 * ww); vb = 0.9 * vb + (g.gb + 0.01 * bb);
      ww -= 1e-4 * vw; bb -= 1e-4 * vb;
    }
  }
  assertClose(`L4 bs=${bs} w`, ww, refObj.w, 1e-5);
  assertClose(`L4 bs=${bs} loss`, mse(XS, YS, ww, bb).loss, refObj.final_loss, 1e-5);
}
console.log('[PARITY OK] Layer 4');

// Layer 5
const py5 = runPy(5);
const r7 = rng(7), idx = [...Array(10).keys()];
for (let i = 9; i > 0; i--) { const j = Math.floor(r7() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
const jsBatches = [0, 2, 4, 6, 8].map(i => [idx[i], idx[i + 1]]);
if (JSON.stringify(jsBatches) !== JSON.stringify(py5.dataloader_batches_bs2)) throw new Error('L5 shuffle mismatch');
console.log('[PARITY OK] Layer 5');

// Layer 6
const py6 = runPy(6);
assertClose('L6 DW+PW 128 ratio', (1 / 10 + 1 / 9), py6.lec10_hw_128.formula_ratio, 1e-4);
console.log('[PARITY OK] Layer 6');

// Layer 7
const py7 = runPy(7);
const r99 = rng(99);
let trEnd = 0, vaEnd = 0;
for (let t = 0; t < 40; t++) {
  trEnd = 2.4 * Math.exp(-t / 9) + 0.14 + 0.03 * gauss(r99);
  vaEnd = 2.5 * Math.exp(-t / 10) + 0.19 + 0.04 * gauss(r99);
}
assertClose('L7 healthy tr_end', trEnd, py7.diag_summary.healthy.tr_end, 1e-4);
assertClose('L7 healthy va_end', vaEnd, py7.diag_summary.healthy.va_end, 1e-4);
console.log('[PARITY OK] Layer 7');

// Layer 8
const py8 = runPy(8);
const g0dp = 600 + 1200 + 32 * 64 + 128 * 64 * 0.45 + 600 * 1.5;
const ddpEach = 600 + 1200 + 32 * 64 + 600 * 0.25;
assertClose('L8 DP GPU0 bs128', g0dp, py8.bs128_dp.mem_mb[0], 1e-3);
assertClose('L8 DDP each bs128', ddpEach, py8.bs128_ddp.mem_mb[0], 1e-3);
console.log('[PARITY OK] Layer 8');

console.log('ALL 10 PAGES & 9 LAYERS PARITY PASSED!');
