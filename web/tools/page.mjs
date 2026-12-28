// Checks the page itself at several widths: screenshots, sideways overflow, console errors. Uses stills, so it needs no graphics card.
//   node tools/page.mjs <out-folder> [--sizes 1440x900,390x844] [--at cheat,recorder] [--query still] [--page log.html]
import { chromium } from 'playwright-core';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
const args = process.argv.slice(2), opt = (k, d) => { const i = args.indexOf(`--${k}`); return i < 0 ? d : args.splice(i, 2)[1]; };
const doc = opt('page', ''), sizes = opt('sizes', '1440x900,1024x768,768x1024,390x844').split(','), at = opt('at', doc ? 'cheat,recorder,results,climb,checks,real,arena,banks,failed,run' : 'open,gen2,gen6,scope,range,training,contest,debrief,take').split(','), query = opt('query', 'still'), base = opt('base', 'http://localhost:5173'), out = args[0]; mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ channel: 'chrome', headless: true }); let bad = 0;
await Promise.all(sizes.map(async (size) => {
  const [width, height] = size.split('x').map(Number), page = await browser.newPage({ viewport: { width, height } }), log = [];
  page.on('console', (m) => { if (m.type() === 'error') log.push(m.text()); }); page.on('pageerror', (e) => log.push(String(e)));
  await page.goto(`${base}/${doc}?${query}`, { waitUntil: 'load' }); await page.evaluate(() => document.fonts.ready);
  await page.addStyleTag({ content: 'html{scroll-behavior:auto!important}' });
  for (const id of at) {
    await page.evaluate((i) => { document.getElementById(i)?.scrollIntoView(); }, id); await page.waitForTimeout(id === 'recorder' ? 13500 : 900);
    await page.screenshot({ path: join(out, `${width}-${id}.png`) });
  }
  const wide = await page.evaluate(() => ({ page: document.documentElement.scrollWidth - innerWidth, who: [...document.querySelectorAll('main *')].filter((e) => e.getBoundingClientRect().right > innerWidth + 1 && !e.closest('.scroll, .chart-scroll, pre, svg')).slice(0, 5).map((e) => e.tagName + '.' + e.className) }));
  if (wide.page > 0 || log.length) bad++;
  console.log(`${size}: overflow ${wide.page}px ${wide.who.join(' ')} errors ${log.length}`, [...new Set(log)].slice(0, 4).join('\n')); await page.close();
}));
await browser.close(); process.exit(bad ? 1 : 0);
