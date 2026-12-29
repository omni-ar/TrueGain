/** Does a filter block good things only because they are new? The same rules as truegain/check.py; tools/audit-check.mjs compares the two. */
export const FIRST = 10, NEW_KINDS = 10, KNOWN_KINDS = 10, WARM_UP = 0.2;

export class LogError extends Error {}
export interface Decision { kind: string; good: boolean | null; blocked: boolean; count: number; line: number }
export interface Share { good: number; blocked: number; kinds: number }
export interface Gap { points: number; low: number; high: number }
export interface Report {
  decisions: number; everything: Share; known: Share; new: Share; early: Share; later: Share; gap: Gap | null; fade: Gap | null; verdict: 'yes' | 'unclear' | 'too_few';
  unknown_blocked: number; if_unknown_good: number; unknown_known: number; if_unknown_good_known: number; biggest: { name: string; good: number; blocked: number; new: boolean } | null;
  kinds: { name: string; line: number; marks: string }[]; ask_first: number[];
}
export interface Table { header: string[]; rows: string[][]; lines: number[] }
export interface Choice { kind: string; blocked: string; stops: string[]; truth: string; good: string[]; time?: string; since?: string; count?: string }
type Pair = [good: number, blocked: number];

const sum = (xs: number[]): number => xs.reduce((a, b) => a + b, 0);
export const share = (s: Share): number => (s.good ? s.blocked / s.good : 0);

function around(middle: number, spread: number, free: number): Gap {
  const z = 1.959964, t = z + (z ** 3 + z) / (4 * free) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * free ** 2), reach = t * Math.sqrt(spread);
  return { points: middle, low: middle - reach, high: middle + reach };
}
function interval(a: Pair[], b: Pair[]): Gap {
  const rate = (p: Pair[]): number => sum(p.map((x) => x[1])) / sum(p.map((x) => x[0])), squares = (p: Pair[]): number => sum(p.map(([n]) => n * n));
  const uneven = (p: Pair[]): number => { const r = rate(p); return ((p.length / (p.length - 1)) * sum(p.map(([n, x]) => (x - r * n) ** 2))) / squares(p); };
  const both = Math.max(uneven([...a, ...b]), 1 / squares([...a, ...b])), spread = sum([a, b].map((p) => (Math.max(both, uneven(p)) * squares(p)) / sum(p.map((x) => x[0])) ** 2));
  return around(rate(a) - rate(b), spread, Math.min(a.length, b.length) - 1);
}
const total = (parts: Pair[]): Share => { const p = parts.filter(([n]) => n > 0); return { good: sum(p.map((x) => x[0])), blocked: sum(p.map((x) => x[1])), kinds: p.length }; };

export function check(log: Decision[], begin: number | null = null): Report {
  const start = Math.ceil(begin ?? WARM_UP * sum(log.map((d) => d.count))), seen = new Map<string, number>(), line = new Map<string, number>(), ask = new Map<string, number[]>();
  type Cases = Map<string, [blocked: boolean, count: number][]>;
  const cases: Cases = new Map(), maybe: Cases = new Map(), add = (to: Cases, d: Decision, count: number): void => { const at = to.get(d.kind); if (at) at.push([d.blocked, count]); else to.set(d.kind, [[d.blocked, count]]); };
  let position = 0, unknown = 0, unknownKnown = 0;
  for (const d of log) {
    if (!seen.has(d.kind)) { seen.set(d.kind, position); line.set(d.kind, d.line); }
    const after = position + d.count - Math.max(position, start); // a line that stands for many may lie on both sides
    if (after > 0) {
      if (d.good) add(cases, d, after);
      if (d.good || (d.good === null && d.blocked)) add(maybe, d, after);
      if (d.good === null && d.blocked) {
        if (seen.get(d.kind)! < start) unknownKnown += after;
        else { unknown += after; const at = ask.get(d.kind); if (at) at.push(d.line); else ask.set(d.kind, [d.line]); }
      }
    }
    position += d.count;
  }
  /** Good and blocked among the good cases number skip + 1 to skip + 10 of a kind. */
  const window = (kind: string, skip: number, from: Cases): Pair => {
    let at = 0, good = 0, stopped = 0;
    for (const [blocked, count] of from.get(kind) ?? []) { const inside = Math.max(0, Math.min(at + count, skip + FIRST) - Math.max(at, skip)); good += inside; if (blocked) stopped += inside; at += count; }
    return [good, stopped];
  };
  const names = [...seen.keys()], fresh = names.filter((k) => seen.get(k)! >= start), old = names.filter((k) => seen.get(k)! < start), some = (ks: string[]): Pair[] => ks.map((k) => window(k, 0, cases)).filter(([n]) => n > 0);
  const newParts = some(fresh), knownParts = some(old), pairs = fresh.map((k) => [window(k, 0, cases), window(k, FIRST, cases)] as const).filter(([, b]) => b[0] > 0);
  const gap = newParts.length > 1 && knownParts.length > 1 ? interval(newParts, knownParts) : null; let fade: Gap | null = null;
  if (pairs.length >= NEW_KINDS) { const drops = pairs.map(([a, b]) => a[1] / a[0] - b[1] / b[0]), middle = sum(drops) / drops.length; fade = around(middle, sum(drops.map((x) => (x - middle) ** 2)) / (drops.length - 1) / drops.length, drops.length - 1); }
  const everything = new Map([...cases].map(([k, c]) => [k, [sum(c.map((x) => x[1])), sum(c.map((x) => (x[0] ? x[1] : 0)))] as Pair]));
  let worst: string | null = null; for (const [k, v] of everything) if (worst === null || v[1] > everything.get(worst)![1]) worst = k;
  const hits = new Map(fresh.filter((k) => cases.has(k)).map((k) => [k, window(k, 0, cases)[1]])), order = [...hits.keys()].sort((a, b) => hits.get(b)! - hits.get(a)! || seen.get(a)! - seen.get(b)!);
  const first = (k: string): string => { let marks = ''; for (const [blocked, count] of cases.get(k)!) { marks += (blocked ? 'x' : '.').repeat(Math.min(count, FIRST)); if (marks.length >= FIRST) break; } return marks.slice(0, FIRST); };
  const turns = [...ask.values()], longest = turns.reduce((n, v) => Math.max(n, v.length), 0), askFirst: number[] = [];
  for (let i = 0; i < longest && askFirst.length < 20; i++) for (const v of turns) if (i < v.length) askFirst.push(v[i]!);
  const enough = newParts.length >= NEW_KINDS && knownParts.length >= KNOWN_KINDS, top = worst === null ? null : everything.get(worst)!;
  return {
    decisions: position, everything: total([...everything.values()]), known: total(knownParts), new: total(newParts), early: total(pairs.map((p) => p[0])), later: total(pairs.map((p) => p[1])),
    gap, fade, verdict: !gap || !enough ? 'too_few' : gap.low > 0 ? 'yes' : 'unclear', unknown_blocked: unknown, if_unknown_good: share(total(fresh.map((k) => window(k, 0, maybe)))), unknown_known: unknownKnown, if_unknown_good_known: share(total(old.map((k) => window(k, 0, maybe)))),
    biggest: worst !== null && top![1] ? { name: worst, good: top![0], blocked: top![1], new: seen.get(worst)! >= start } : null,
    kinds: order.map((k) => ({ name: k, line: line.get(k)!, marks: first(k) })), ask_first: askFirst.slice(0, 20),
  };
}

/** Reads a CSV file: quotes, line breaks inside quotes, and commas, semicolons or tabs. */
export function table(text: string): Table {
  text = text.replace(/^\uFEFF/, ''); const top = text.split('\n', 1)[0]!, by = [',', ';', '\t'].reduce((a, b) => (top.split(b).length > top.split(a).length ? b : a));
  const all: [line: number, row: string[]][] = [], n = text.length; let row: string[] = [], cell = '', quoted = false, was = false, i = 0, at = 1, begins = 1;
  const end = (): void => { row.push(cell); cell = ''; was = false; }, close = (): void => { end(); all.push([begins, row]); row = []; begins = at; }; // quoted text may hold line breaks
  const broken = (): never => { throw new LogError(`Line ${begins} cannot be read: a quote is out of place.`); };
  while (i < n) {
    const c = text[i]!, breaks = c === '\n' || c === '\r', two = c === '\r' && text[i + 1] === '\n'; if (breaks) at++;
    if (quoted) { if (c !== '"') { cell += two ? '\r\n' : c; if (two) i++; } else if (text[i + 1] === '"') { cell += '"'; i++; } else { quoted = false; was = true; } }
    else if (c === by) end();
    else if (breaks) { if (two) i++; close(); }
    else if (was) broken();
    else if (c === '"' && cell === '') quoted = true;
    else cell += c;
    i++;
  }
  if (quoted) broken();
  if (cell !== '' || was || row.length) close();
  const header = (all[0]?.[1] ?? []).map((h) => h.trim()), kept = all.slice(1).filter(([, r]) => r.some((x) => x.trim()));
  if (!kept.length) throw new LogError('The file needs a header and at least one decision.');
  const bad = kept.find(([, r]) => r.length !== header.length); if (bad) throw new LogError(`Line ${bad[0]} does not have as many columns as the header.`);
  return { header, rows: kept.map(([, r]) => r), lines: kept.map(([k]) => k) };
}

const words = (s: string): Set<string> => new Set(s.split(' '));
const YES = words('1 true yes y t'), UNKNOWN = words('unknown ? na n/a nan none null pending').add('');
const BLOCKED = words('blocked block declined decline rejected reject flagged denied deny removed'), GOOD = words('good honest legit legitimate genuine right correct ham ok normal clean'), NO = words('0 false no n f');
const NAMES = { blocked: words('blocked is_blocked flagged declined rejected decision action verdict'), truth: words('truth label class outcome'), good: words('good honest legit genuine right correct is_good is_legit'), bad: words('bad fraud is_fraud spam is_spam cheat abuse chargeback') };
const low = (s: string): string => s.trim().toLowerCase();
export const unknown = (v: string): boolean => UNKNOWN.has(low(v));
export const values = (t: Table, column: string): string[] => { const at = t.header.indexOf(column); return [...new Set(t.rows.map((r) => r[at]!.trim()))]; };

/** A first guess from the names and the words in the file. The visitor can change every part of it. */
export function guess(t: Table): Partial<Choice> {
  const find = (...sets: Set<string>[]): string | undefined => { for (const s of sets) for (const n of s) { const h = t.header.find((x) => low(x) === n); if (h) return h; } return undefined; };
  const blocked = find(NAMES.blocked), truth = find(NAMES.truth, NAMES.good, NAMES.bad), out: Partial<Choice> = {};
  if (blocked) { out.blocked = blocked; out.stops = values(t, blocked).filter((v) => YES.has(low(v)) || BLOCKED.has(low(v))); }
  if (truth) { out.truth = truth; const flip = NAMES.bad.has(low(truth)); out.good = values(t, truth).filter((v) => GOOD.has(low(v)) || (flip ? NO : YES).has(low(v))); }
  const time = t.header.find((h) => /^(time|date|day|when|timestamp|created_at)$/i.test(h)), count = t.header.find((h) => /^(count|number_of_cases)$/i.test(h)); if (time) out.time = time; if (count) out.count = count;
  // What may be new: a column of words with many different values, none of the ones above.
  const free = t.header.filter((h) => ![blocked, truth, time, count].includes(h)), many = free.map((h) => [h, values(t, h).length] as const).filter(([, n]) => n > 1 && n < t.rows.length * 0.9).sort((a, b) => b[1] - a[1]);
  const kind = many[0]?.[0] ?? free[0]; if (kind) out.kind = kind;
  return out;
}

function moments(v: string[], name: string): (number | bigint | string)[] {
  const all = v.map((x) => x.trim());
  if (all.every((x) => /^-?[0-9]+$/.test(x))) return all.map(BigInt);
  if (all.every((x) => /^-?[0-9]+(\.[0-9]+)?$/.test(x))) return all.map(Number);
  if (!all.every((x) => /^[0-9]{4}-[0-9]{2}-[0-9]{2}/.test(x))) throw new LogError(`The column “${name}” must hold numbers, or dates such as 2026-12-29.`);
  const zones = new Set(all.filter((x) => x.length > 10).map((x) => /(Z|[+-][0-9]{2}:?[0-9]{2})$/.exec(x.slice(10))?.[0] ?? ''));
  if (zones.size > 1) throw new LogError(`The column “${name}” mixes time zones. Write all times in one of them.`);
  return all.map((x) => x.replace('T', ' '));
}
export function decisions(t: Table, c: Choice): { log: Decision[]; start: number | null } {
  const column = (name: string): string[] => { const at = t.header.indexOf(name); if (at < 0) throw new LogError(`There is no column “${name}”.`); return t.rows.map((r) => r[at]!); };
  const kinds = column(c.kind), blocked = column(c.blocked), truth = column(c.truth), counts = c.count ? column(c.count) : null, stops = new Set(c.stops.map(low)), good = new Set(c.good.map(low));
  if (!stops.size) throw new LogError(`Say which value in “${c.blocked}” means that something was blocked.`);
  if (!good.size) throw new LogError(`Say which value in “${c.truth}” means that something was good.`);
  if (blocked.some((v) => unknown(v) && !stops.has(low(v)))) throw new LogError(`Some lines do not say whether they were blocked (column “${c.blocked}”).`);
  const wrong = counts?.find((x) => !/^[1-9][0-9]{0,11}$/.test(x.trim())); if (wrong !== undefined) throw new LogError(`“${wrong}” in the column “${c.count}” is not a whole number of 1 or more.`);
  const log = kinds.map((k, i): Decision => ({ kind: k.trim() || '(no name)', good: good.has(low(truth[i]!)) ? true : unknown(truth[i]!) ? null : false, blocked: stops.has(low(blocked[i]!)), count: counts ? Number(counts[i]) : 1, line: t.lines[i]! }));
  if (!c.time) { if (c.since) throw new LogError('A day to start from needs a time column.'); return { log, start: null }; }
  const when = moments([...column(c.time), ...(c.since ? [c.since] : [])], c.time), last = when[when.length - 1]!;
  const order = log.map((_, i) => i).sort((a, b) => (when[a]! < when[b]! ? -1 : when[a]! > when[b]! ? 1 : a - b));
  return { log: order.map((i) => log[i]!), start: c.since ? sum(log.map((d, i) => (when[i]! < last ? d.count : 0))) : null };
}
