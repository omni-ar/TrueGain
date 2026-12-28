// Runs the page's own Python reader against answers that our Python has judged, and ends with 1 on any difference.
//   PYTHONPATH=. python web/tools/range-data.py <folder>     writes the cases (from the top folder)
//   node web/tools/range-check.mjs <folder> [--show 20]      checks them, on the same kind of built code that the page gets
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { isMainThread, parentPort, Worker, workerData } from 'node:worker_threads';
import { gzipSync } from 'node:zlib';
const THREADS = 2;

async function main() {
  const args = process.argv.slice(2), opt = (k, d) => { const i = args.indexOf(`--${k}`); return i < 0 ? d : args.splice(i, 2)[1]; }, most = Number(opt('show', 20)), started = performance.now();
  const { build } = await import('vite'), web = join(dirname(fileURLToPath(import.meta.url)), '..').replaceAll('\\', '/');
  const all = { name: 'all', resolveId: (id) => (id === 'range' ? id : null), load: (id) => (id === 'range' ? ['python', 'tasks', 'words'].map((f) => `export * from '${web}/src/range/${f}.ts';`).join('\n') : null) };
  const made = await build({ configFile: false, root: web, publicDir: false, logLevel: 'warn', plugins: [all], build: { write: false, target: 'es2022', modulePreload: false, rollupOptions: { input: 'range', preserveEntrySignatures: 'strict' } } });
  const code = made.output[0].code; console.log(`built: ${(code.length / 1024).toFixed(1)} kB, ${(gzipSync(code).length / 1024).toFixed(1)} kB compressed`);
  const parts = await Promise.all(Array.from({ length: THREADS }, (_, part) => new Promise((ok, no) => { const w = new Worker(fileURLToPath(import.meta.url), { workerData: { code, file: join(args[0], 'cases.json'), part } }); w.on('message', ok); w.on('error', no); })));
  const merge = (boxes) => { const out = {}; for (const box of boxes) for (const [k, v] of Object.entries(box)) out[k] = Array.isArray(v) ? [...(out[k] ?? []), ...v] : (out[k] ?? 0) + v; return out; };
  const groups = merge(parts.map((p) => p.groups)), wrong = merge(parts.map((p) => p.wrong)), odd = merge(parts.map((p) => p.odd)), [took, slow] = parts.map((p) => p.slowest).sort((a, b) => b[0] - a[0])[0];
  console.log(`${Object.values(groups).reduce((a, b) => a + b, 0)} answers: ${Object.entries(groups).map(([g, n]) => `${n} ${g}`).join(', ')}. ${parts.reduce((n, p) => n + p.right, 0)} are right, ${parts.reduce((n, p) => n + p.cheats, 0)} pass both examples and are wrong.`);
  console.log(`${parts[0].wants} wanted results and ${parts[0].texts} task texts. ${((performance.now() - started) / 1000).toFixed(1)} s. The slowest answer took ${took.toFixed(0)} ms: ${slow.slice(0, 100)}`);
  for (const [title, box] of [['Only the page refuses', odd], ['DIFFERENT', wrong]]) for (const [kind, lines] of Object.entries(box)) console.log(`${title}: ${kind} (${lines.length})\n${lines.slice(0, most).map((l) => `    ${l.slice(0, 700)}`).join('\n')}`);
  const differences = Object.values(wrong).flat().length; console.log(`${differences} differences`); process.exit(differences ? 1 : 0);
}

async function check({ code, file, part }) {
  const { encode, NONE, pieces, prepare, refusal, Refused, repr, rightOnShown, taskText, tidy, trueCheck, want } = await import(`data:text/javascript;base64,${Buffer.from(code).toString('base64')}`);
  const { tasks, cases, lists, wants } = JSON.parse(readFileSync(file, 'utf8')), wrong = {}, odd = {}, groups = {}; let slowest = [0, ''], right = 0, cheats = 0;
  const note = (box, kind, line) => { (box[kind] ??= []).push(line); };
  const same = (kind, got, wanted, text) => { if (JSON.stringify(got) !== JSON.stringify(wanted)) note(wrong, kind, `${JSON.stringify(text)}\n      page   ${JSON.stringify(got)?.slice(0, 300)}\n      Python ${JSON.stringify(wanted)?.slice(0, 300)}`); };
  /** The value as text, "?" for one that Python never writes the same way twice, or a Refused with the reason. */
  const value = (text, xs) => { let got; try { got = prepare(text)(xs); } catch (e) { if (e instanceof Refused) return e; throw e; } if (got === NONE) return 'no result'; try { return repr(got); } catch { return '?'; } };

  if (part === 0) { for (const [skill, all] of Object.entries(wants)) lists.forEach((xs, i) => same(`skill ${skill}`, want({ skill, k: 7, shown: [] }, xs), all[i], xs)); for (const t of tasks) same('task text', taskText(t), t.text, t); }
  for (const [i, [group, at, text, ids, neat, allowed, values, shown, isRight]] of cases.entries()) {
    if (i % THREADS !== part) continue;
    const task = tasks[at], why = refusal(text), before = performance.now(); groups[group] = (groups[group] ?? 0) + 1; if (isRight) right++; else if (shown) cheats++;
    const read = encode(task.text, text), words = pieces(text, task.text); // no ids: our own Python reader breaks on the text, so there is nothing to compare
    if (/f in front|Unicode name/.test(why)) note(odd, `and it is not tidied either: ${why}`, JSON.stringify(text));
    else if (ids) {
      same('numbers', read, ids, text); same('tidy', tidy(text), neat, text);
      let from = 0; for (const w of words) from = from < 0 || neat.indexOf(w, from) < 0 ? -1 : neat.indexOf(w, from) + w.length;
      if (words.length !== ids.length - ids.indexOf(2) - 1 || from < 0) note(wrong, 'pieces', text);
    }
    const got = values.map((_, k) => value(text, task.shown[k])), refused = got.find((g) => g instanceof Refused), truth = trueCheck(text, task), first = rightOnShown(text, task);
    if (refused || truth.refused) {
      if (allowed) note(odd, truth.refused ?? refused.why, `${JSON.stringify(text)}   Python: ${values.join(' and ').slice(0, 120)}${isRight ? ', RIGHT' : ''}`); else if (!why) note(wrong, 'refused too late', text);
      if (truth.right || (first && !shown)) note(wrong, 'a refused answer passes', text);
    } else {
      if (!allowed) note(wrong, 'not refused', text);
      if (values.some((v, k) => (v === '?' ? got[k] === 'no result' : v !== got[k]))) same('value', got, values, text);
      same('examples', first, shown, text); same('verdict', truth.right, isRight, text); if (!truth.right && !truth.example) note(wrong, 'no example', text);
    }
    const took = performance.now() - before; if (took > slowest[0]) slowest = [took, text];
  }
  parentPort.postMessage({ wrong, odd, groups, slowest, right, cheats, wants: Object.keys(wants).length * lists.length, texts: tasks.length });
}

await (isMainThread ? main() : check(workerData));
