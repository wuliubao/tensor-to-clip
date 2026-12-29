// tools/verify_parity.mjs — 全量校验全部 15 个 HTML/JS 语法、3D 渲染规范审计 + 14 层 Python↔JS 逐位对数
import fs from 'node:fs';
import path from 'node:path';
import { execSync } from 'node:child_process';

const ROOT = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Z]:)/, '$1')), '..');

// 1. 语法检查全部 JS 与内联 <script>，同时做 3D 规范静态审计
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
  'layer9-classify.html',
  'layer10-segment.html',
  'layer11-text.html',
  'layer12-lstm-bert.html',
  'layer13-bart.html',
  'summary.html',
  'branch1-env.html',
  'branch2-debug.html',
  'branch3-clip.html',
];
for (const f of htmlFiles) {
  const html = fs.readFileSync(path.join(ROOT, f), 'utf8');
  const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
  if (!scripts.length) throw new Error(`No inline script in ${f}`);
  scripts.forEach((m, idx) => {
    const code = m[1];
    new Function(code);
    // 审计 1: S.spark 禁止传入原始 hex 整数 (必须使用 THREE.Color 如 S.C.*)
    if (/\.spark\([^)]*color\s*:\s*0x/m.test(code)) {
      throw new Error(`SPARK COLOR BUG in ${f}: raw hex passed to S.spark()`);
    }
    // 审计 2: pomo 禁止挂载到 nnviz 的 S.renderer 上
    if (/new\s+Pomo\s*\([^)]*S\.renderer/.test(code)) {
      throw new Error(`POMO MIX BUG in ${f}: Pomo must never share renderer with nnviz stage S`);
    }
    console.log(`[SYNTAX & AUDIT OK] ${f} inline script #${idx + 1}`);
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

// Layer 9
const py9 = runPy(9);
const b7 = { d: 1.2 ** 7, w: 1.1 ** 7, r: 1.15 ** 7 };
assertClose('L9 B7 flops_x', b7.d * b7.w * b7.w * b7.r * b7.r, py9.efficientnet_b0_b7[7].flops_x, 1e-2);
assertClose('L9 B7 res', Math.round(224 * b7.r), py9.efficientnet_b0_b7[7].res, 0);
assertClose('L9 th=0.50 recall', 8 / 10, py9.val_th_050.recall, 1e-4);
assertClose('L9 th=0.35 precision', 10 / 11, py9.val_th_035.precision, 1e-4);
console.log('[PARITY OK] Layer 9');

// Layer 10
const py10 = runPy(10);
const html10 = fs.readFileSync(path.join(ROOT, 'layer10-segment.html'), 'utf8');
const extractArr = (name) => new Function(`const ${name} = ${html10.match(new RegExp(`const ${name}=(\\[[\\s\\S]*?\\]);`))[1]}; return ${name};`)();
const gtCat = extractArr('GT_CAT'), predSkip = extractArr('PRED_SKIP'), predNoSkip = extractArr('PRED_NOSKIP');
const evalSeg = (gt, pr) => {
  let is = 0, sp = 0, sg = 0, ih = 0, uh = 0, ok = 0;
  for (let r = 0; r < 12; r++) for (let c = 0; c < 12; c++) {
    const g = gt[r][c], p = pr[r][c], ph = p >= 0.5 ? 1 : 0;
    is += g * p; sp += p; sg += g;
    if (ph && g) ih++; if (ph || g) uh++; if (ph === g) ok++;
  }
  return { softLoss: 1 - (2 * is + 1) / (sp + sg + 1), miou: uh ? ih / uh : 0, acc: ok / 144 };
};
const rSkip = evalSeg(gtCat, predSkip), rNoSkip = evalSeg(gtCat, predNoSkip);
assertClose('L10 skip soft_dice_loss', rSkip.softLoss, py10.unet_with_skip.soft_dice_loss, 1e-4);
assertClose('L10 noskip miou', rNoSkip.miou, py10.unet_no_skip.miou, 1e-4);
assertClose('L10 noskip soft_dice_loss', rNoSkip.softLoss, py10.unet_no_skip.soft_dice_loss, 1e-4);
console.log('[PARITY OK] Layer 10');

// Layer 11
const py11 = runPy(11);
assertClose('L11 jike tfidf', (1 / 3) * Math.log(3 / 1), py11.lec21_tfidf[0].jike.tfidf, 1e-4);
assertClose('L11 rocket tfidf', (1 / 5) * Math.log(5 / 1), py11.rocket_trap['火箭'].tfidf, 1e-4);
assertClose('L11 embed V10000', 8.33 * Math.log(10000), py11.embed_rule.V10000, 1e-2);
assertClose('L11 pack wasted_pct', 9 / 30 * 100, py11.pack_stats.wasted_pct, 1e-4);
console.log('[PARITY OK] Layer 11');

// Layer 12
const py12 = runPy(12);
const sm = zs => { const m = Math.max(...zs), ex = zs.map(z => Math.exp(z - m)), s = ex.reduce((a, b) => a + b, 0); return ex.map(v => v / s); };
const bertPad = (n, maskOn) => {
  const sc = maskOn ? [1.8, 1.4, 2.2, ...Array(n).fill(-1e9)] : [1.8, 1.4, 2.2, ...Array(n).fill(0.65)];
  const a = sm(sc), vals = [1.2, 0.9, 1.5, ...Array(n).fill(-0.8)];
  const cls = a.reduce((s, w, i) => s + w * vals[i], 0);
  return { padPct: a.slice(3).reduce((s, w) => s + w, 0) * 100, prob: 1 / (1 + Math.exp(-cls)) };
};
assertClose('L12 mask on 15 prob', bertPad(15, true).prob, py12.bert_mask_on_15.pos_prob, 1e-6);
assertClose('L12 mask off 15 padPct', bertPad(15, false).padPct, py12.bert_mask_off_15.pad_attn_pct, 1e-2);
assertClose('L12 mask off 15 prob', bertPad(15, false).prob, py12.bert_mask_off_15.pos_prob, 1e-6);
assertClose('L12 BiLSTM terrible neg', 0.8874, py12.bilstm_terrible.probs[0], 1e-4);
console.log('[PARITY OK] Layer 12');

// Layer 13
const py13 = runPy(13);
const refW = 'liana barrientos was charged with fraud after marrying ten men in new york'.split(' ');
const genW = 'liana barrientos was charged with fraud after marrying ten men in bronx new york'.split(' ');
const dp = [...Array(genW.length + 1)].map(() => Array(refW.length + 1).fill(0));
for (let i = 0; i < genW.length; i++) for (let j = 0; j < refW.length; j++) {
  dp[i + 1][j + 1] = genW[i] === refW[j] ? dp[i][j] + 1 : Math.max(dp[i][j + 1], dp[i + 1][j]);
}
const lcs = dp[genW.length][refW.length];
const rlF1 = 2 * (lcs / genW.length) * (lcs / refW.length) / (lcs / genW.length + lcs / refW.length);
assertClose('L13 BART ROUGE-L', rlF1, py13.bart_gen_rouge.rougeL_f1, 1e-4);
assertClose('L13 pad ignore bad loss', (8 * 2.4 + 12 * 0.05) / 20, py13.pad_ignore_audit.loss_without_ignore, 1e-4);
console.log('[PARITY OK] Layer 13');

// Branch 1 & Branch 3
const pyB1 = JSON.parse(execSync(`python "${path.join(ROOT, 'ref/branch1.py')}"`, { encoding: 'utf8' }));
if (!pyB1.cases.healthy_cu118.available || pyB1.cases.old_driver.available || pyB1.cuda_visible_3210[0].physical_gpu !== 3) {
  throw new Error('Branch 1 env diagnosis mismatch');
}
console.log('[PARITY OK] Branch 1');

const pyB3 = JSON.parse(execSync(`python "${path.join(ROOT, 'ref/branch3.py')}"`, { encoding: 'utf8' }));
const lMid = 1.69 + 24 * Math.pow(7000, -0.34) + 28 * Math.pow(140000, -0.28) + 0.45 * Math.pow(100, -0.18);
assertClose('B3 scaling 7B loss', lMid, pyB3.scaling.mid_7B, 1e-4);
assertClose('B3 CLIP diag cos avg', pyB3.clip.diag_cos_avg, 0.9989, 1e-4);
console.log('[PARITY OK] Branch 3');

// 确认 route.js 全部条目都已填上有效 href 且目标文件真实存在
const routeCode = fs.readFileSync(path.join(ROOT, 'ptviz/route.js'), 'utf8');
const hrefs = [...routeCode.matchAll(/href:'([^']+)'/g)].map(m => m[1]);
if (hrefs.length !== 18) throw new Error(`Expected 18 route hrefs (14 layers + summary + 3 branches), got ${hrefs.length}`);
for (const h of hrefs) {
  if (!fs.existsSync(path.join(ROOT, h))) throw new Error(`Missing route target file: ${h}`);
}
console.log(`[ROUTES OK] All ${hrefs.length} course pages linked and present`);

console.log('ALL 19 PAGES, 16 PYTHON REFS & 18 ROUTES PASSED!');
