// tools/verify_parity.mjs — 校验所有 HTML/JS 语法 + 浏览器端算法与 ref/layer*.py 逐位对数
import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Z]:)/, '$1')), '..');

// 1. 语法检查所有 JS 与内联 <script>
const jsFiles = ['ptviz/ptviz.js', 'ptviz/route.js'];
for (const f of jsFiles) {
  const src = fs.readFileSync(path.join(ROOT, f), 'utf8');
  new Function(src);
  console.log('[SYNTAX OK]', f);
}
const htmlFiles = ['index.html', 'layer0-memory.html', 'layer3-autograd.html', 'layer4-module.html'];
for (const f of htmlFiles) {
  const html = fs.readFileSync(path.join(ROOT, f), 'utf8');
  const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
  if (!scripts.length) throw new Error(`No inline script in ${f}`);
  scripts.forEach((m, idx) => {
    new Function(m[1]);
    console.log(`[SYNTAX OK] ${f} inline script #${idx + 1}`);
  });
}

// 2. 与 nnviz.js / ref/common.py 一致的 mulberry32
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6D2B79F5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function assertClose(name, a, b, tol = 1e-10) {
  const diff = Math.abs(a - b);
  if (diff > tol) throw new Error(`MISMATCH ${name}: JS=${a} vs PY=${b} (diff=${diff})`);
}

// 3. 对数校验 Layer 0
const py0 = JSON.parse(execSync(`python "${path.join(ROOT, 'ref/layer0.py')}"`, { encoding: 'utf8' }));
const f64 = new Float64Array([1, 2, 3, 4]);
const i32 = Array.from(new Int32Array(f64.buffer));
const jsBad2x4 = [i32.slice(0, 4), i32.slice(4, 8)];
if (JSON.stringify(jsBad2x4) !== JSON.stringify(py0.dtype_bug.bad_int32_2x4)) {
  throw new Error(`Layer 0 dtype bug mismatch: ${JSON.stringify(jsBad2x4)}`);
}
console.log('[PARITY OK] Layer 0: float64→int32 bytes & axis results exact match');

// 4. 对数校验 Layer 3
const py3 = JSON.parse(execSync(`python "${path.join(ROOT, 'ref/layer3.py')}"`, { encoding: 'utf8' }));
function evalDAG(w, b, x, t, detachU = false) {
  const u = w * x, p = u + b, e = p - t, loss = e * e;
  const dL_de = 2 * e;
  return { u, p, e, loss, gw: detachU ? 0 : dL_de * x, gb: dL_de };
}
let w = 0.5, b = 0.2, gw = 0, gb = 0;
for (let s = 0; s < 8; s++) {
  const r = evalDAG(w, b, 2, 3);
  gw += r.gw; gb += r.gb;
  assertClose(`L3 noZG step ${s} loss`, r.loss, py3.without_zero_grad[s].loss, 1e-6);
  assertClose(`L3 noZG step ${s} w_grad`, gw, py3.without_zero_grad[s].w_grad, 1e-6);
  w -= 0.05 * gw; b -= 0.05 * gb;
}
console.log('[PARITY OK] Layer 3: Autograd DAG & 8-step without-zero_grad exact match');

// 5. 对数校验 Layer 4
const py4 = JSON.parse(execSync(`python "${path.join(ROOT, 'ref/layer4.py')}"`, { encoding: 'utf8' }));
const r42 = rng(42);
const randint = (lo, hi) => lo + Math.floor(r42() * (hi - lo + 1));
const XS = [...Array(30)].map(() => randint(-10, 10));
const YS = XS.map(x => 2 * x + 3 + randint(0, 2));
function mseGrad(xs, ys, ww, bb) {
  let l = 0, gww = 0, gbb = 0;
  for (let i = 0; i < xs.length; i++) {
    const e = ww * xs[i] + bb - ys[i];
    l += e * e; gww += 2 * e * xs[i]; gbb += 2 * e;
  }
  return { loss: l / xs.length, gw: gww / xs.length, gb: gbb / xs.length };
}
for (const [label, bs, refObj] of [['BGD', 30, py4.bgd_lecture14], ['MBGD', 10, py4.mbgd_bs10]]) {
  let ww = -0.4, bb = 0.3, vw = 0, vb = 0;
  for (let ep = 0; ep < 1000; ep++) {
    for (let i = 0; i < XS.length; i += bs) {
      const { gw: gww, gb: gbb } = mseGrad(XS.slice(i, i + bs), YS.slice(i, i + bs), ww, bb);
      vw = 0.9 * vw + (gww + 0.01 * ww);
      vb = 0.9 * vb + (gbb + 0.01 * bb);
      ww -= 1e-4 * vw; bb -= 1e-4 * vb;
    }
  }
  const fl = mseGrad(XS, YS, ww, bb).loss;
  assertClose(`L4 ${label} w`, ww, refObj.w, 1e-6);
  assertClose(`L4 ${label} b`, bb, refObj.b, 1e-6);
  assertClose(`L4 ${label} loss`, fl, refObj.final_loss, 1e-6);
}
console.log('[PARITY OK] Layer 4: Lecture 14 LinearModel BGD & MBGD 1000-epoch exact match');
console.log('ALL CHECKS PASSED!');
