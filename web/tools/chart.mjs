// Photographs two charts of the full log for the README: node tools/chart.mjs [--base http://localhost:5173]
import { chromium } from 'playwright-core';

const at = process.argv.indexOf('--base'), base = at > 0 ? process.argv[at + 1] : 'http://localhost:5173';
const browser = await chromium.launch({ channel: 'chrome' });
for (const [id, name] of [['results', 'every-run'], ['real', 'real-runs']]) {
  const page = await browser.newPage({ viewport: { width: 1200, height: 900 }, deviceScaleFactor: 1.6 });
  await page.goto(`${base}/log.html`);
  await page.evaluate(() => document.fonts.ready);
  await page.addStyleTag({ content: `
    .top, .report > section:not(#${id}), #${id} > *:not(figure:first-of-type), #${id} figure details { display: none !important; }
    #${id} { padding: 28px 32px !important; margin: 0 !important; }
    #${id} figure { margin: 0 !important; }` });
  await page.waitForTimeout(500);
  await page.locator(`#${id}`).screenshot({ path: `../results/${name}.png` });
  await page.close();
}
await browser.close();
