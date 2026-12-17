// Runs the page's own analysis code (pronunciation-map index.html) on a raw float32 file, the way the page's
// "Upload a recording" path does, and prints the per-frame results and the take as JSON.
// Usage: node lpc_reference.mjs <index.html> <samples.f32> <sampleRate>
import { readFileSync } from 'node:fs';

const [, , htmlPath, rawPath, srArg] = process.argv;
const html = readFileSync(htmlPath, 'utf8');
const start = html.indexOf('const NSR=11025');
const end = html.indexOf('const REFV=');
if (start < 0 || end < 0 || end < start) throw new Error('analysis code not found in ' + htmlPath);
const code = html.slice(start, end);
const api = new Function(code + '\nreturn {decim, anFrame, measureTake};')();

const buf = readFileSync(rawPath);
const x = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
const sr = Number(srArg);
const d = api.decim(sr);
const y = d.push(x);
const fs = d.fs, N = Math.round(0.03 * fs), H = Math.round(0.01 * fs);
const fr = [];
for (let p = 0; p + N <= y.length; p += H) fr.push(api.anFrame(y.subarray(p, p + N), fs));
let mx = 0;
for (const f of fr) if (f.rms > mx) mx = f.rms;
const thr = mx * 0.12;
for (const f of fr) f.v = !!(f.F && f.per > 0.45 && f.rms > thr);
const take = api.measureTake(fr);
const slim = fr.map(f => ({ rms: f.rms, per: f.per, F: f.F, c1: f.c1 || 0, lo: f.lo || 0, hi: f.hi || 0,
  lb1: f.lb1 || 0, lb2: f.lb2 || 0, v: f.v }));
process.stdout.write(JSON.stringify({ fs, frames: slim, take }));
