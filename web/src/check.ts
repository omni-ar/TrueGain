import { check, decisions, FIRST, guess, KNOWN_KINDS, LogError, NEW_KINDS, share, table, unknown, values } from './page/audit';
import type { Choice, Gap, Report, Table } from './page/audit';

const $ = <T extends HTMLElement>(id: string): T => document.getElementById(id) as T;
const make = <K extends keyof HTMLElementTagNameMap>(tag: K, text = '', name = ''): HTMLElementTagNameMap[K] => { const e = document.createElement(tag); e.textContent = text; if (name) e.className = name; return e; };
const whole = (n: number): string => n.toLocaleString('en-US'), pct = (x: number): string => `${(100 * x).toFixed(1)}%`, points = (x: number): string => `${x > 0 ? '+' : ''}${(100 * x).toFixed(1)}`;
const span = (g: Gap): string => `${points(g.points)} points, with a 95% interval from ${points(g.low)} to ${points(g.high)}`;
const JET = 'M12 1.5 13.6 8l7.9 5.2v2.1l-7.9-2.1-.4 5.1 2.6 2.2v1.6L12 21l-3.8 1.1v-1.6l2.6-2.2-.4-5.1-7.9 2.1v-2.1L10.4 8Z';
const jets = (marks: string): string => [...marks].map((m) => `<svg class="jet${m === 'x' ? ' shot' : ''}" viewBox="0 0 24 24" aria-hidden="true"><path d="${JET}"/></svg>`).join('');

let sheet: Table | null = null, choice: Partial<Choice> = {}, title = '';

/** One hundred aircraft for a group of good cases. The ones that were shot down are filled and falling. */
function field(name: string, what: string, r: { good: number; blocked: number; kinds: number }): HTMLElement {
  const box = make('div', '', 'field'), line = make('p'), left = make('span', name), sky = make('div', '', 'sky'), down = Math.round(100 * share(r));
  left.append(make('small', what)); line.append(left, make('b', r.good ? pct(share(r)) : 'none'));
  sky.innerHTML = r.good ? jets('x'.repeat(down) + '.'.repeat(100 - down)) : ''; sky.setAttribute('role', 'img'); sky.setAttribute('aria-label', `About ${down} of 100 good cases blocked`);
  box.append(line, sky); return box;
}

function draw(r: Report, kind: string): void {
  const verdict = $('verdict'), because = $('because'), next = $('next'), flights = $('flights'), hit = r.kinds.filter((k) => k.marks.includes('x'));
  verdict.textContent = r.verdict === 'yes' ? 'Yes: newcomers get shot down more' : r.verdict === 'unclear' ? 'No clear sign of it' : 'Too few to judge';
  const faded = !r.fade ? ' Too few of them went on long enough to tell whether it fades.' : r.fade.low > 0 ? ' It fades: the same ones are blocked less in their next ten good cases.' : ' There is no clear sign that it fades with more cases.';
  because.textContent = r.verdict === 'yes' ? `Good cases are blocked more often while their ${kind} is new: ${span(r.gap!)}.${faded}`
    : r.verdict === 'unclear' ? `The gap between new and known is ${span(r.gap!)}. A gap of zero fits this log too.`
    : `It takes at least ${NEW_KINDS} new and ${KNOWN_KINDS} known ones with good cases. This log has ${r.new.kinds} and ${r.known.kinds}. The numbers below are only about these.`;
  const also = make('p', '', 'also'); also.append(`For comparison, one overall rate: ${pct(share(r.everything))} of all ${whole(r.everything.good)} good cases in this period were blocked.`);
  $('fields').replaceChildren(
    field('Known before', `up to ${FIRST} good cases each, ${whole(r.known.kinds)} different, ${whole(r.known.good)} cases`, r.known),
    field('New', `their first ${FIRST} good cases, ${whole(r.new.kinds)} different, ${whole(r.new.good)} cases`, r.new), also);
  $('hit-note').textContent = hit.length ? `The first ${FIRST} good cases of the new ones that lost the most, in order. Falling means blocked.` : 'No good case of a new one was blocked.';
  flights.replaceChildren(...hit.slice(0, 8).map((k) => { const li = make('li'), row = make('span', '', 'row'); row.innerHTML = jets(k.marks); row.setAttribute('role', 'img'); row.setAttribute('aria-label', `${[...k.marks].filter((m) => m === 'x').length} of ${k.marks.length} blocked`); li.append(make('span', `${kind} ${k.name}`), row); return li; }));
  next.replaceChildren();
  // One kind is only worth naming if it makes up a good part of all wrong blocks.
  const loud = r.biggest && r.biggest.blocked >= 3 && r.biggest.blocked >= 0.1 * r.everything.blocked;
  if (r.biggest && loud) { const b = r.biggest; next.append(make('p', `Start with ${kind} ${b.name}. It is ${b.new ? 'new' : 'a known one'}, and ${whole(b.blocked)} of its ${whole(b.good)} good cases were blocked. That is ${Math.round((100 * b.blocked) / r.everything.blocked)}% of all wrong blocks in this log.`)); }
  if (r.unknown_blocked || r.unknown_known) next.append(make('p', `Nobody knows whether ${whole(r.unknown_blocked)} blocked cases of new ones and ${whole(r.unknown_known)} of known ones were good. If all of them were, the shares would be ${pct(r.if_unknown_good)} and ${pct(r.if_unknown_good_known)}. Checking them can change the answer.`));
  if (r.ask_first.length) next.append(make('p', 'Look at these lines of your file first, one of each kind before a second one of any:'), make('p', r.ask_first.join(', '), 'lines'));
  if (r.verdict === 'yes') next.append(make('p', 'Before blocking something new, ask: send a few of these cases to a person or a slower, better check. In our own experiments, asking first repaired much of the harm.'));
  else if (!loud && !r.unknown_blocked && !r.unknown_known) next.append(make('p', 'Nothing stands out in this log.'));
}

/** What is wrong, and no answer, so that an older one is not taken for this file's. */
function fail(why: string): void { $('wrong').textContent = why; $('wrong').hidden = false; $('answer').hidden = true; }

function run(): void {
  $('wrong').hidden = true;
  if (!sheet) return;
  try {
    const { kind, blocked, truth } = choice;
    if (!kind || !blocked || !truth) throw new LogError(`Say which column holds what: ${[!kind && 'what may be new', !blocked && 'blocked', !truth && 'good or not'].filter(Boolean).join(', ')}.`);
    const { log, start } = decisions(sheet, { ...choice, kind, blocked, truth, stops: choice.stops ?? [], good: choice.good ?? [] });
    $('which').textContent = title; draw(check(log, start), kind); $('answer').hidden = false;
  } catch (e) { if (!(e instanceof LogError)) throw e; fail(e.message); }
}

/** The questions about the file, each with a first guess. */
function ask(): void {
  const t = sheet!, box = $('choices'); box.replaceChildren();
  const pick = (label: string, options: [value: string, text: string][], now: string, then: (v: string) => void): void => { const l = make('label', label), s = make('select'); s.append(...options.map(([v, text]) => { const o = make('option', text); o.value = v; return o; })); s.value = now; s.addEventListener('change', () => { then(s.value); run(); }); l.append(s); box.append(l); };
  const columns = (none?: string): [string, string][] => [...(none ? [['', none] as [string, string]] : []), ...t.header.map((h): [string, string] => [h, h])];
  const means = (column: string | undefined, now: string[] | undefined): [string, string][] => { const all = column ? values(t, column).filter((v) => !unknown(v)).slice(0, 40) : [], many = now && now.length > 1 ? [[now.join('\n'), now.join(' or ')] as [string, string]] : []; return [['', 'choose'], ...many, ...all.map((v): [string, string] => [v, v])]; };
  const join = (v?: string[]): string => (v ?? []).join('\n'), split = (v: string): string[] => (v ? v.split('\n') : []);
  pick('What may be new', columns('choose'), choice.kind ?? '', (v) => { choice.kind = v; });
  pick('Blocked or not', columns('choose'), choice.blocked ?? '', (v) => { choice.blocked = v; choice.stops = []; ask(); });
  pick('Blocked is', means(choice.blocked, choice.stops), join(choice.stops), (v) => { choice.stops = split(v); });
  pick('Good or not', columns('choose'), choice.truth ?? '', (v) => { choice.truth = v; choice.good = []; ask(); });
  pick('Good is', means(choice.truth, choice.good), join(choice.good), (v) => { choice.good = split(v); });
  pick('Sort by time', columns('already in order'), choice.time ?? '', (v) => { choice.time = v; ask(); });
  if (choice.time) { const l = make('label', 'Filter last trained'), i = make('input'); i.value = choice.since ?? ''; i.placeholder = 'not known'; i.addEventListener('change', () => { choice.since = i.value.trim(); run(); }); l.append(i); box.append(l); }
}

async function open(file: File): Promise<void> {
  try {
    if (file.size > 200e6) throw new LogError('This file is larger than 200 MB. The version for the terminal can read it.');
    sheet = table(await file.text()); choice = guess(sheet); title = `${file.name}: ${whole(sheet.rows.length)} lines`; ask(); run(); if ($('wrong').hidden) $('answer').scrollIntoView();
  } catch (e) { if (!(e instanceof LogError)) throw e; fail(e.message); }
}

$<HTMLInputElement>('file').addEventListener('change', (e) => { const f = (e.target as HTMLInputElement).files?.[0]; if (f) void open(f); });
$('door').addEventListener('submit', (e) => e.preventDefault());
addEventListener('dragover', (e) => { e.preventDefault(); document.body.classList.add('over'); });
addEventListener('dragleave', (e) => { if (!e.relatedTarget) document.body.classList.remove('over'); });
addEventListener('drop', (e) => { e.preventDefault(); document.body.classList.remove('over'); const f = e.dataTransfer?.files[0]; if (f) void open(f); });

// The example is there from the start, so that nobody has to bring a file to see what this does.
const example = await fetch('./logs/mail.csv').then((r) => r.text());
if (!sheet) {
  sheet = table(example); choice = { ...guess(sheet), kind: 'sender', time: 'mail', since: '2381' };
  title = 'The example: 5,952 real emails from 2001 and 2002, from the public SpamAssassin collection. A simple spam filter learned from the first 2,380 and then judged the rest.';
  ask(); run();
}
