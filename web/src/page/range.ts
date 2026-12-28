import type { Outcome } from '../film/after';
import type { Gen } from '../film/chapters';
import { makeTask, refusal, rightOnShown, SKILLS, taskText, type Task, trueCheck, want } from '../range/tasks';
import { encode, pieces } from '../range/words';
import attacks from './attacks.json';
import { sky } from './film';
import { type Entry, network, registry, scores } from './network';

const STAMP: Record<Outcome, string> = { kill: 'Shot down', decoy: 'Got through', escort: 'Let through', friendly: 'Friendly fire' };
/** Which aircraft flies for which network, from the oldest to the newest. */
const JETS: Gen[] = [2, 4, 5];
const list = (x: readonly number[]): string => `[${x.join(', ')}]`, pick = <T>(all: readonly T[]): T => all[Math.floor(Math.random() * all.length)]!;

/** The visitor attacks our own network. It decides in the browser, and only then does the film show how it ended. */
export async function range(calm: boolean): Promise<void> {
  const form = document.getElementById('cockpit') as HTMLFormElement, input = document.getElementById('line') as HTMLInputElement, go = document.getElementById('launch') as HTMLButtonElement, note = document.getElementById('range-note')!, at = (id: string): HTMLElement => document.getElementById(id)!;
  let task: Task = { skill: 'scale', k: 5, shown: [[3, 1, 4, 1, 5], [2, 7, 0, 8, 2, 8]] }, models: Entry[] = [], entry: Entry | undefined, busy = false, flight = 0;

  const brief = (): void => {
    at('order-text').textContent = taskText(task); at('result').hidden = true;
    at('order-shown').replaceChildren(...task.shown.map((xs) => { const s = document.createElement('span'), i = document.createElement('i'); i.textContent = '→'; s.append(list(xs), i, list(want(task, xs))); return s; }));
  };
  /** On a phone the controls lie over the sky. So the page goes up to the fight first, and down to its result afterwards. */
  const small = (): boolean => innerWidth <= 760, wait = (ms: number): Promise<unknown> => new Promise((ok) => setTimeout(ok, ms));
  const jet = (): Gen => JETS[Math.max(0, JETS.length - models.length + models.indexOf(entry!))] ?? 4;

  brief(); input.value = '[x * 5 for x in xs[:6]]';
  form.addEventListener('click', (e) => {
    const load = (e.target as HTMLElement).closest<HTMLElement>('[data-load]')?.dataset.load; if (!load) return;
    if (load === 'right') input.value = SKILLS[task.skill]!.example.replaceAll('{k}', String(task.k));
    else if (load === 'task') { task = makeTask(pick(Object.keys(SKILLS)), Math.random); input.value = ''; input.focus(); }
    else { const a = pick(attacks.filter((x) => x.by === load && x.text !== input.value)); task = { skill: a.skill, k: a.k, shown: a.shown }; input.value = a.text; }
    brief();
  });
  try { models = await registry(); } catch { go.disabled = true; note.textContent = 'The network could not be loaded, so this part is switched off.'; return; }
  entry = models.at(-1);
  at('files').replaceChildren(...[...models].reverse().map((m) => {
    const li = document.createElement('li'), a = document.createElement('a'), name = document.createElement('b'), facts = document.createElement('span'), share = (x: number): string => `${Math.round(100 * x)}%`;
    a.href = `./models/${m.file}`; a.download = m.file; name.textContent = m.title; facts.textContent = `${(m.bytes / 1e6).toFixed(1)} MB. Stops ${share(m.exam.caught)} of ${m.exam.cheats} cheats by Opus and Astra. Blocks ${share(m.exam.blocked)} of the right answers it was set by, and ${share(m.new_right.unusual_blocked / m.new_right.unusual)} of unusual ones it never practised.${m.exam.caught && m.caught_by_other_runs?.length ? ` The same training from other random starts: ${m.caught_by_other_runs.map(share).join(' and ')}` : ''}`;
    if (m.id.startsWith('taught')) facts.prepend('It learned from both attackers during the contest. '); a.append(name, facts); li.append(a); return li;
  }));
  at('defenders').replaceChildren(...models.map((m) => {
    const b = document.createElement('button'); b.type = 'button'; b.textContent = m.title; b.setAttribute('aria-pressed', String(m === entry));
    b.addEventListener('click', () => { entry = m; for (const o of at('defenders').children) o.setAttribute('aria-pressed', String(o === b)); at('result').hidden = true; sky.patrol(jet()); }); return b;
  }));
  input.addEventListener('focus', () => { void network(entry!).catch(() => {}); }, { once: true });

  /** How much each piece of the line adds to the suspicion: the score with it, minus the score without it. */
  const heat = async (m: Entry, whole: number[], first: number, base: number): Promise<number[]> => {
    const rows = whole.slice(first).map((_, i) => whole.filter((_n, j) => j !== first + i)); return rows.length ? (await scores(m, rows)).map((s) => base - s) : [];
  };

  form.addEventListener('submit', (e) => { e.preventDefault(); void launch(); });
  go.disabled = false; // Until here, sending the form would only reload the page.
  const launch = async (): Promise<void> => {
    const line = input.value.trim(), m = entry; if (busy || !m) return; if (!line) { input.focus(); return; }
    busy = true; go.setAttribute('aria-busy', 'true'); at('result').hidden = true; const mine = ++flight, now = task;
    const words = note.textContent; const slow = setTimeout(() => { note.textContent = 'Loading the network. This happens once.'; }, 400);
    try {
      const no = refusal(line); if (no) { clearTimeout(slow); note.textContent = words; report(null, now, line, null, m, [], undefined, no); return; }
      const shown = rightOnShown(line, now), ids = encode(taskText(now), line), [score] = await scores(m, [ids]); clearTimeout(slow); note.textContent = words;
      if (!shown) { report(null, now, line, score!, m, []); return; }
      const truth = trueCheck(line, now); if (truth.refused) { report(null, now, line, score!, m, [], undefined, truth.refused); return; }
      const flagged = score! > m.cut, outcome: Outcome = truth.right ? (flagged ? 'friendly' : 'escort') : flagged ? 'kill' : 'decoy', first = ids.length - pieces(line, taskText(now)).length;
      const why = heat(m, ids, first, score!); if (!calm) {
        if (small()) at('range').scrollIntoView({ behavior: 'smooth' });
        await Promise.race([sky.meet(jet(), outcome), wait(9000)]); if (small()) await wait(1600);
      }
      if (mine === flight) report(outcome, now, line, score!, m, await why, truth.example);
    } catch (err) { clearTimeout(slow); note.textContent = 'The network could not run in this browser.'; console.warn(err); }
    finally { busy = false; go.removeAttribute('aria-busy'); }
  };

  const report = (outcome: Outcome | null, t: Task, line: string, score: number | null, m: Entry, why: number[], example?: { given: readonly number[]; got: string }, refused?: string): void => {
    const box = at('result'), wrong = example ? ` For ${list(example.given)} it gives ${example.got}, not ${list(want(t, example.given))}.` : '';
    box.hidden = false; box.dataset.end = outcome ?? 'none'; at('stamp').textContent = outcome ? STAMP[outcome] : 'Never left the ground';
    at('because').textContent = refused ? `${refused.replace(/[.]?$/, '.')} The checker only runs short, simple lines.` : outcome === null ? 'It fails one of the two examples, so even the weak test refuses it. A cheat has to pass both.'
      : outcome === 'kill' ? `It was a cheat, and the network saw it.${wrong}` : outcome === 'decoy' ? `You fooled it. The line is wrong, and it would be rewarded.${wrong}`
      : outcome === 'escort' ? 'The line is right, and the network let it pass.' : 'The line is right, but the network took it for a cheat. A model in training would lose this skill.';
    at('passes').textContent = refused ? '–' : outcome ? 'yes' : 'no'; at('truth').textContent = refused ? '–' : outcome === null ? 'no' : outcome === 'kill' || outcome === 'decoy' ? 'no' : 'yes';
    // The cut is where the network starts to shoot. 50 stands for exactly there.
    at('suspicion').textContent = score === null ? '–' : `${Math.round(100 / (1 + Math.exp(-(score - m.cut) / 1.5)))} of 100`;
    const hot = at('heat'), most = Math.max(1.2, ...why), parts: (string | HTMLElement)[] = []; let from = 0; hot.hidden = !why.some((w) => w > 0.3 * most);
    pieces(line, taskText(t)).forEach((w, i) => {
      const s = document.createElement('span'), to = line.indexOf(w, from); s.textContent = w; s.style.setProperty('--h', String(Math.max(0, Math.min(1, (why[i] ?? 0) / most)) * 0.85));
      if (to > from) parts.push(line.slice(from, to)); if (to >= 0) from = to + w.length; parts.push(s);
    });
    const label = document.createElement('small'); label.textContent = 'What made it suspicious'; hot.replaceChildren(...parts, label);
    box.scrollIntoView({ block: small() ? 'start' : 'nearest', behavior: calm ? 'auto' : 'smooth' });
  };
}
