// Takes screenshots of a page in the real Chrome, using the graphics card, and prints frame rate and console errors.
//   node tools/shot.mjs <out-folder> "name|/lab.html?zone=sea&t=3" ["name2|/..."] [--size 1440x810] [--wait 20] [--rtx]
// It uses the built-in AMD graphics, so that training can have the RTX card. Add --rtx only to measure frame rate.
// Each card has its own lock, and only one copy runs on each at a time.
import { chromium } from 'playwright-core';
import { mkdirSync, rmdirSync, statSync, utimesSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';

const args = process.argv.slice(2), opt = (k, d) => { const i = args.indexOf(`--${k}`); return i < 0 ? d : args.splice(i, 2)[1]; };
const rtx = args.includes('--rtx') && args.splice(args.indexOf('--rtx'), 1).length > 0;
const [w, h] = opt('size', '1440x810').split('x').map(Number), wait = Number(opt('wait', '25')) * (rtx ? 1000 : 3000), base = opt('base', 'http://localhost:5173');
const out = args.shift(); mkdirSync(out, { recursive: true });
const lock = join(tmpdir(), rtx ? 'truegain-gpu.lock' : 'truegain-amd.lock'), sleep = (ms) => new Promise((r) => setTimeout(r, ms));
for (;;) { try { mkdirSync(lock); break; } catch { try { if (Date.now() - statSync(lock).mtimeMs > 180000) rmdirSync(lock); } catch {} await sleep(700); } }
const beat = setInterval(() => { try { utimesSync(lock, new Date(), new Date()); } catch {} }, 20000);
let browser, bad = 0;
try {
  browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist', '--enable-unsafe-swiftshader', rtx ? '--force_high_performance_gpu' : '--force_low_power_gpu', '--autoplay-policy=no-user-gesture-required'] });
  for (const item of args) {
    const cut = item.indexOf('|'), name = item.slice(0, cut), link = item.slice(cut + 1), url = rtx || /[?&]tier=/.test(link) ? link : `${link}&tier=2`, page = await browser.newPage({ viewport: { width: w, height: h } }), log = [];
    page.on('console', (m) => { if (m.type() === 'error' || /WebGL|THREE/.test(m.text())) log.push(m.text().slice(0, 1500)); }); page.on('pageerror', (e) => log.push(String(e).slice(0, 1500)));
    const t0 = Date.now(); await page.goto(base + url, { waitUntil: 'load' });
    const ok = await page.waitForFunction(() => window.__ready === true, null, { timeout: wait }).then(() => true, () => false);
    await page.screenshot({ path: join(out, `${name}.png`) });
    console.log(`${name}: ${ok ? 'ready' : 'NOT READY'} in ${((Date.now() - t0) / 1000).toFixed(1)}s ${JSON.stringify(await page.evaluate(() => window.__info ?? null))}`);
    if (log.length || !ok) { bad++; console.log([...new Set(log)].slice(0, 6).join('\n')); }
    await page.close();
  }
} finally { await browser?.close(); clearInterval(beat); try { rmdirSync(lock); } catch {} }
process.exit(bad ? 1 : 0);
