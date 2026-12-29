// Runs the page's log check and the Python one on the same logs, and ends with 1 on any difference.
//   node web/tools/audit-check.mjs [python]          from the top folder
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'vite';

const web = join(dirname(fileURLToPath(import.meta.url)), '..'), top = join(web, '..'), python = process.argv[2] ?? 'python', box = mkdtempSync(join(tmpdir(), 'truegain-audit-'));
const made = await build({ configFile: false, root: web, publicDir: false, logLevel: 'warn', build: { write: false, target: 'es2022', lib: { entry: 'src/page/audit.ts', formats: ['es'] } } });
const { check, decisions, guess, table } = await import(`data:text/javascript;base64,${Buffer.from(made[0].output[0].code).toString('base64')}`);

let seed = 7; const dice = () => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const pick = (xs) => xs[Math.floor(dice() * xs.length)], day = (n) => new Date(Date.UTC(2026, 0, 1 + n)).toISOString().slice(0, 10);
const made_up = (rows, kinds, truths, by, counted) => [['day', 'device', 'decision', 'truth', ...(counted ? ['count'] : [])], ...Array.from({ length: rows }, (_, i) => { const d = Math.floor(dice() * 300); return [day(d), pick([`"No. ${1 + Math.floor((dice() * kinds * (d + 40)) / 340)}${by} ""mini"""`, `é${Math.floor(dice() * 9)}`]), pick(['Declined', 'approved', 'approved', 'approved']), pick(truths), ...(counted ? [1 + Math.floor(dice() * 12)] : [])]; })].map((r) => r.join(by)).join(pick(['\n', '\r\n'])) + '\n';
const logs = [{ name: 'mail', text: readFileSync(join(web, 'public/logs/mail.csv'), 'utf8'), kind: 'sender', time: 'mail', since: '2381' }, { name: 'mail, no day', text: readFileSync(join(web, 'public/logs/mail.csv'), 'utf8'), kind: 'sender' }];
for (let i = 0; i < 24; i++) logs.push({ name: `made up ${i}`, text: made_up(pick([12, 200, 3000]), pick([3, 40, 400]), i % 3 ? ['legit', 'legit', 'fraud', ''] : ['good', 'bad'], pick([',', ';', '\t']), i % 2 === 0), kind: 'device', ...(i % 4 ? { time: 'day' } : {}), ...(i % 4 > 1 ? { since: day(90) } : {}), ...(i % 2 === 0 ? { count: 'count' } : {}) });

const near = (a, b) => (typeof a === 'number' && typeof b === 'number' ? Math.abs(a - b) < 1e-9 : a && b && typeof a === 'object' ? Object.keys(a).length === Object.keys(b).length && Object.keys(a).every((k) => near(a[k], b[k])) : a === b);
let bad = 0; const verdicts = {};
for (const { name, text, ...choice } of logs) {
  const file = join(box, 'log.csv'); writeFileSync(file, text); const args = ['-X', 'utf8', '-m', 'truegain.check', file, '--json', ...Object.entries(choice).flatMap(([k, v]) => [`--${k}`, v])];
  const theirs = JSON.parse(execFileSync(python, args, { cwd: top, encoding: 'utf8', maxBuffer: 1 << 26 })), t = table(text), { log, start } = decisions(t, { ...guess(t), time: undefined, count: undefined, ...choice }), ours = check(log, start);
  const off = Object.keys(theirs).filter((k) => !near(ours[k], theirs[k])); verdicts[ours.verdict] = (verdicts[ours.verdict] ?? 0) + 1;
  if (off.length || Object.keys(ours).length !== Object.keys(theirs).length) { bad++; console.log(`DIFFERENT: ${name}`, off.map((k) => `${k}: page ${JSON.stringify(ours[k])?.slice(0, 200)}, Python ${JSON.stringify(theirs[k])?.slice(0, 200)}`).join('\n   ')); }
}
rmSync(box, { recursive: true }); console.log(`${logs.length} logs, ${bad} different`, verdicts); process.exit(bad ? 1 : 0);
