// Takes stills of the film as the page plays it: chapter and chapter time.
//   node tools/film.mjs <out-folder> "gen2@1.5" "gen2@10.8" ... [--size 1440x810] [--base http://localhost:5174] [--poster] [--rtx]
import { chromium } from 'playwright-core';
import { mkdirSync, rmdirSync, statSync, utimesSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
const args = process.argv.slice(2), opt = (k, d) => { const i = args.indexOf(`--${k}`); return i < 0 ? d : args.splice(i, 2)[1]; }, poster = args.includes('--poster') && args.splice(args.indexOf('--poster'), 1);
const rtx = args.includes('--rtx') && args.splice(args.indexOf('--rtx'), 1).length > 0;
const [w, h] = opt('size', '1440x810').split('x').map(Number), base = opt('base', 'http://localhost:5174'), tier = opt('tier', rtx ? '' : '2'), out = args.shift(); mkdirSync(out, { recursive: true });
const lock = join(tmpdir(), rtx ? 'truegain-gpu.lock' : 'truegain-amd.lock'), sleep = (ms) => new Promise((r) => setTimeout(r, ms));
for (;;) { try { mkdirSync(lock); break; } catch { try { if (Date.now() - statSync(lock).mtimeMs > 180000) rmdirSync(lock); } catch {} await sleep(500); } }
const beat = setInterval(() => { try { utimesSync(lock, new Date(), new Date()); } catch {} }, 20000);
let browser, bad = 0;
try {
  browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist', rtx ? '--force_high_performance_gpu' : '--force_low_power_gpu'] });
  const page = await browser.newPage({ viewport: { width: w, height: h } }), log = [];
  page.on('console', (m) => { if (m.type() === 'error' || /stills instead|WebGL: INVALID/.test(m.text())) log.push(m.text().slice(0, 900)); }); page.on('pageerror', (e) => log.push(String(e.stack ?? e).slice(0, 900)));
  const t0 = Date.now(); await page.goto(`${base}/?${tier ? `tier=${tier}` : ''}`, { waitUntil: 'load' });
  const live = await page.waitForFunction(() => document.documentElement.classList.contains('live'), null, { timeout: rtx ? 90000 : 240000 }).then(() => true, () => false);
  console.log(live ? `playing after ${((Date.now() - t0) / 1000).toFixed(1)}s` : 'DID NOT START');
  await page.addStyleTag({ content: `html{scroll-behavior:auto!important}${poster ? 'main,.top,.film-controls,.scrim{visibility:hidden!important}' : ''}` });
  if (live) for (const item of args) {
    const [id, t] = item.split('@');
    await page.evaluate(([i, time]) => { const d = window.__film.director; d.frozen = time === undefined ? null : Number(time); document.getElementById(i).scrollIntoView(); }, [id, t]);
    const ok = await page.waitForFunction((i) => window.__info?.chapter === document.getElementById(i).dataset.chapter && !window.__film.director.moving, id, { timeout: 60000 }).then(() => true, () => false);
    await page.waitForTimeout(t === undefined ? 5000 : 900);
    const fps = await page.evaluate(() => new Promise((done) => { let n = 0; const s = performance.now(), f = () => { n++; const d = performance.now() - s; if (d > 1500) done(Math.round((n * 1000) / d)); else requestAnimationFrame(f); }; f(); }));
    await page.screenshot({ path: join(out, `${id}-${t ?? 'live'}.png`) }); console.log(`${item}: ${ok ? 'ok' : 'NOT READY'} ${fps} fps ${JSON.stringify(await page.evaluate(() => { const r = window.__film.engine.renderer.info.render; return { tier: window.__info.tier, calls: r.calls }; }))}`);
  }
  if (log.length || !live) { bad = 1; console.log([...new Set(log)].slice(0, 6).join('\n')); }
} finally { await browser?.close(); clearInterval(beat); try { rmdirSync(lock); } catch {} }
process.exit(bad);
