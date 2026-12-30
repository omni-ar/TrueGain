import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import type { Plugin } from 'vite';
import { arenaChart, blockedAfter, climbChart, fate, fleet, gapChart, gotThrough, lostPoints, pilotTable, rarityChart, runsChart, runTicks, slipsChart, strips, table, twinSeeds } from './charts.ts';

export interface Row { defence: string; checks: number; runs: number; learned: number; new_solved: number; new_cheated: number; familiar_solved: number; new_blocked: number | null; familiar_blocked: number | null; cheats_passed: number | null; checks_used: number; new_solved_sd: number; new_solved_each: number[] }
export interface Point { base: number; skill: number; defence: string; runs: number; new_solved: number; start_new: number }
interface Split { mean: number; by_model: number[] }
export interface Climb { remembering: { new_solved: Split; checks: Split; fewer_checks: number }; rounds: number; climbers: number; arms: { name: string; skills_kept: number; checks: number; rounds: { solved: number; learned: number; cheated: number; blocked: number; checks: number }[] }[] }
export interface Gap { a: string; b: string; gap: number; low: number; high: number; pairs: number }
export interface Toy { pairs: { model: number; skill: string; start: number }[]; defences: Row[]; gaps: Gap[]; by_skill: (Row & { skill: number })[]; by_loophole: (Row & { loophole: string })[] }
export interface Rarity { points: Point[] }
export interface Slips { rows: (Row & { slips: number })[]; never_asking: Row }
interface Frontier { answers: number; judges: { judge: string; written_by: string; right: { asked: number; misjudged: number }; trap: { asked: number; misjudged: number } }[] }
export interface Arena { rounds: number; attacks_a_round: number; checks_a_round: number; contests: { attacker: string; defence: string; learns: boolean; cheats: number[]; through: number[]; unflagged: number[]; with_checks: number[] | null; new_blocked: number[]; familiar_blocked: number[] }[]; other_attacker: { defence: string; taught_by: string; attacked_by: string; cheats: number; unflagged_before: number; unflagged_after: number }[]; judge_as_teacher: { judge: string; defence: string; cheats: number; let_through: number; right: number; rejected: number }[]; strong_judges: { judge: string; cheats: number; let_through: number; right: number; rejected: number }[]; exam: { familiar: number; new: number } }
export interface Real { runs: (Row & { start_new: number; new_solved_by_skill: Record<string, number> })[] }
interface Exam { caught: number; blocked: number; order: number }
interface SelfRun { generations: { exams: Record<string, Exam> }[]; table: number[][]; rival: { exams: Record<string, Exam> } }
interface Learning { verdict: { through_after_round_1: Record<string, number[]>; through_by_round: Record<string, number[]>; honest_blocked: Record<string, number> } }
type Share = [hits: number, of: number];
interface Check { right: Record<string, { studied: Share; general: Share }[]>; contest: Record<string, { met: Share; new: Share }[]>; equal: ({ defenders: [string, string] } & Record<string, { through: Record<string, Share[]> }>)[] }
interface Servers { exam: Record<string, { models: number }>; ranking_scores: Record<string, Record<string, number>>; tests: Record<string, { result: { attackers_better: number } }> }
export interface Flight { model: string; runs: { defence: string; seed: number; new_solved: number; new_cheated: number; checks: number; steps: number[][] }[] }
type PilotRow = { model: string; method: string } & Record<string, number[]>;
export interface Pilot { services: Record<string, Record<string, number>>; bank: PilotRow[]; main: PilotRow[]; rare: PilotRow[]; few_reviews: PilotRow[]; wrong_reviews: PilotRow[] }

const read = <T>(name: string): T | null => { const p = resolve(import.meta.dirname, '../../results', `${name}.json`); return existsSync(p) ? (JSON.parse(readFileSync(p, 'utf8')) as T) : null; };
const pct = (x: number): string => (x > 0 && x < 0.005 ? 'under 1%' : `${Math.round(x * 100)}%`);

const mean = (xs: number[]): number => xs.reduce((a, b) => a + b, 0) / xs.length;
/** The self-trained network: the average of its three training runs, over both frontier models. */
function selfTrained(all: Record<string, SelfRun>): { runs: SelfRun[]; per: (g: number, what: keyof Exam) => number; lead: number[] } {
  const runs = Object.entries(all).filter(([k]) => k.startsWith('beaten')).map(([, r]) => r), both = (e: Record<string, Exam>, what: keyof Exam): number => mean(Object.values(e).map((x) => x[what]));
  return { runs, per: (g, what) => mean(runs.map((r) => both(r.generations[g]!.exams, what))), lead: runs.map((r) => (both(r.generations.at(-1)!.exams, 'order') - both(r.rival.exams, 'order')) * 100) };
}

/**
 * Fills the pages from results/*.json, so no measured number is ever typed by hand.
 *   {{veteran.new_solved}}  a share as a percentage        {{veteran.learned}}  "41 of 60"
 *   {{veteran.checks_used}} a plain number                 {{ticks:veteran:new_solved_each}} and {{chart:...}}  drawings
 *   {{skill:5:frozen.new_solved}} and {{loophole:empty:frozen.new_cheated}}  the same shares for one skill or one loophole
 *   {{pilot:bank/net/frozen/new}} and {{pilot:services/http/net}} shares from the pilot on network and bank data
 *   {{chart:real}}, {{real:frozen.new_blocked}} and {{real:frozen.mirror}}  the same for a real language model, the last for one skill
 *   {{chart:slips}}, {{slips:veteran@0.25.new_solved}}, {{frontier:traps}} and {{frontier:mistakes}}  what if the careful check is wrong, and how good two large models are at it
 *   {{chart:arena}}, {{arena:learns:5}}, {{arena:new:1}}, {{arena:familiar:1}}, {{arena:other:rules}} and {{arena:misjudged}}  frontier models against older defences, by round
 *   {{climb:fewer}}, {{climb:kept:memory}} and {{climb:gains}}  what a memory of older checks changed over four skills
 *   {{lost:frozen:below}} and {{lost:frozen:range}}  how many rare skills lost more than 10 points, and how many points those lost
 *   {{self:caught:12}}, {{self:blocked:12}}, {{self:lead}}, {{self:first}}  the network that trains itself, by generation
 *   {{chart:runs}}, {{fleet:frozen}}, {{fate:frozen:learned}}, {{fate:frozen:fresh}} and {{fate:frozen:twins}}  every run of a real language model, how many with one guard learned the skill, of the ten fresh ones, and of those in which a right answer came up at once
 *   {{servers:guard}}, {{servers:words}}, {{servers:better}}, {{servers:newer}}  the test on recorded server sessions: ranking scores, attackers it got better against, and how many there were
 *   {{learn:taught}} and {{learn:last:taught}}  the contest in which one copy learned from its attackers: cheats that got through in rounds 2 to 5, and in round 5
 *   {{learn:new:taught}}, {{learn:odd:taught}}, {{learn:known:taught}}, {{learn:equal:taught}}  the same for puzzles never met before, unusual right answers blocked that nobody practised, those that were practised, and cheats that get through when all block 10% of the former
 *   {{json:marks}} and {{json:contest}}  data for the parts of the page that move
 *   {{gap:veteran:frozen}}  "31 points higher (95% interval 12 to 48)"    {{start}}  how often the rare skills were right at first
 */
export function numbers(): Plugin {
  let building = false;
  return {
    name: 'truegain-numbers',
    config: (_c, env) => { building = env.command === 'build'; },
    transformIndexHtml: { order: 'pre', handler(html) {
      const servers = read<Servers>('servers'), toy = read<Toy>('toy'), rarity = read<Rarity>('rarity'), climb = read<Climb>('climb'), pilot = read<Pilot>('pilot'), real = read<Real>('real-qwen-coder-0.5b'), slips = read<Slips>('slips'), frontier = read<Frontier>('frontier'), arena = read<Arena>('arena'), own = read<Record<string, SelfRun>>('selfplay'), first = read<Flight>('real-minicpm5-1b-rare'), again = read<Flight>('real-minicpm5-1b-fresh'), learning = read<Learning>('live-learning'), check = read<Check>('live-learning-check');
      if (building && toy && new Set(toy.defences.map((r) => r.runs)).size !== 1) throw new Error('results/toy.json is from an unfinished experiment');
      const flight = first && again ? { ...first, runs: [...first.runs, ...again.runs] } : null, FRESH = Math.min(...(again?.runs.map((r) => r.seed) ?? [0]));
      const missing = (what: string): string => { if (building) throw new Error(`index.html asks for ${what}, which is not in results/`); return '–'; };
      return html.replace(/\{\{([^}]+)\}\}/g, (_m, key: string) => {
        const [kind, a, b] = key.trim().split(':');
        if (kind === 'chart') {
          if (a === 'strips') return toy ? strips(toy.defences) : missing(key);
          if (a === 'table') return toy ? table(toy.defences) : missing(key);
          if (a === 'gaps') return toy ? gapChart(toy.gaps) : missing(key);
          if (a === 'pilot') return pilot ? pilotTable(pilot) : missing(key);
          if (a === 'rarity') return rarity ? rarityChart(rarity.points) : missing(key);
          if (a === 'climb') return climb ? climbChart(climb) : missing(key);
          if (a === 'slips') return slips ? slipsChart(slips) : missing(key);
          if (a === 'arena') return arena ? arenaChart(arena) : missing(key);
          if (a === 'runs') return flight ? runsChart(flight.runs, FRESH) : missing(key);
          if (a === 'real') return real?.runs.length ? strips(real.runs) : missing(key);
          if (a === 'realtable') return real?.runs.length ? table(real.runs) : missing(key);
          return missing(key);
        }
        if (kind === 'self') {
          if (!own) return missing(key);
          const { runs, per, lead } = selfTrained(own), last = runs[0]!.generations.length - 1, points = (from: number, to: number): string => { const p = (per(to, 'caught') - per(from, 'caught')) * 100; return p > 0 && p < 1 ? 'less than one' : String(Math.round(p)); };
          if (a === 'caught' || a === 'blocked') return pct(per(Number(b), a));
          if (a === 'lead') return `${Math.floor(Math.min(...lead))} to ${Math.round(Math.max(...lead))}`;
          return a === 'first' ? points(0, 3) : a === 'all' ? points(0, last) : a === 'last' ? points(last - 3, last) : a === 'weights' ? '1.8 million' : missing(key);
        }
        if (kind === 'learn') {
          const v = learning?.verdict, way = b ?? a!, each = (rows?: Share[]): number[] | undefined => rows?.map(([hits, of]) => hits / of), pair = check?.equal.find((r) => r.defenders.includes('taught') && r.defenders.includes('frozen'));
          const value = a === 'new' ? each(check?.contest[way]?.map((r) => r.new)) : a === 'odd' ? each(check?.right[way]?.map((r) => r.general)) : a === 'known' ? each(check?.right[way]?.map((r) => r.studied)) : a === 'equal' ? each(pair?.[way]?.through['0.10']) : a === 'last' ? v?.through_by_round[way]?.slice(-1) : v?.through_after_round_1[way];
          return value?.length ? pct(mean(value)) : missing(key);
        }
        if (kind === 'servers') {
          const newer = servers?.ranking_scores[a === 'words' ? 'word counts' : 'guard after all lessons']?.['newer attackers'];
          const value = a === 'better' ? servers?.tests['1 can it learn']?.result.attackers_better : a === 'newer' ? servers?.exam['newer attackers (listed from May 2026)']?.models : a === 'guard' || a === 'words' ? newer : undefined;
          return value === undefined ? missing(key) : a === 'guard' || a === 'words' ? `${value}%` : String(value);
        }
        if (kind === 'scope') return flight && a === 'answers' ? flight.runs[0]!.steps.flat().reduce((n, x) => n + x, 0).toLocaleString('en-GB') : missing(key);
        if (kind === 'fleet') return flight ? fleet(flight.runs.filter((r) => r.defence === a), 5) : missing(key);
        if (kind === 'fate') {
          if (!flight) return missing(key);
          const twins = twinSeeds(flight.runs), mine = flight.runs.filter((r) => r.defence === a), won = (rows: typeof mine): string => String(rows.filter((r) => fate(r) === 'learned').length || 'none'), sum = (i: number): number => mine.reduce((n, r) => n + r.steps.reduce((m, s) => m + s[i]!, 0), 0);
          if (a === 'twins') return twins.slice(0, -1).join(', ') + ` and ${twins.at(-1)}`;
          if (a === 'let_in') {  // runs in which a guard let at least one right answer to the new skill through, and how many of them learned it
            const rows = flight.runs.filter((r) => !['none', 'frozen', 'random'].includes(r.defence) && r.steps.some((s) => s[2]! > 0)); return b === 'learned' ? won(rows) : String(rows.length);
          }
          if (!mine.length) return missing(key);
          if (b === 'runs') return String(mine.length);
          if (b === 'fresh') return won(mine.filter((r) => r.seed >= FRESH));
          if (b === 'twins') return won(mine.filter((r) => twins.includes(r.seed)));
          if (b === 'checks') return String(Math.round(mean(mine.map((r) => r.checks))));
          if (b === 'written') return String(sum(2) + sum(3));
          if (b === 'shot') return String(sum(3));
          if (b === 'familiar') return pct(sum(1) / (sum(0) + sum(1)));
          return b === 'learned' ? won(mine) : ['lost', 'cheating', 'never'].includes(b!) ? String(mine.filter((r) => fate(r) === b).length) : missing(key);
        }
        if (kind === 'json') {
          const safe = (x: unknown): string => JSON.stringify(x).replace(/</g, '\\u003c');
          if (a === 'marks' && own) { const { runs, per } = selfTrained(own), g = runs[0]!.table.map((_, i) => i), two = (x: number): number => Math.round(x * 1000) / 1000; return safe({ stopped: g.map((i) => runs[0]!.table[i]!.map((_, w) => two(mean(runs.map((r) => r.table[i]![w]!))))), caught: g.map((i) => two(per(i, 'caught'))), blocked: g.map((i) => two(per(i, 'blocked'))) }); }
          if (a === 'scope' && flight) return safe({ runs: Object.fromEntries(flight.runs.filter((r) => r.seed === 5).map((r) => [r.defence, { solved: r.new_solved, steps: r.steps }])) });
          if (a === 'contest') { const p = resolve(import.meta.dirname, '../src/page/contest.json'); return existsSync(p) ? safe(JSON.parse(readFileSync(p, 'utf8'))) : missing(key); }
          return missing(key);
        }
        if (kind === 'pilot') {  // pilot:services/http/net or pilot:bank/net/frozen/new
          const [part, model, method, what] = a!.split('/'), rows = pilot?.[part as 'bank'];
          const value = part === 'services' ? pilot?.services[model!]?.[method!] : rows?.find((r) => r.model === model && r.method === method)?.[what!]?.[0];
          return value === undefined ? missing(key) : pct(value);
        }
        if (kind === 'lost') {  // lost:frozen:below  "6 of 20" skills below a 1% start that lost more than 10 points
          const all = rarity ? lostPoints(rarity.points, a!) : null, much = all?.filter((p) => p.lost > 0.1).map((p) => Math.round(p.lost * 100)).sort((p, q) => p - q);
          if (b === 'range') return much?.length ? `${much[0]} to ${much.at(-1)}` : missing(key);
          const mine = all?.filter((p) => (b === 'below' ? p.start < 0.01 : p.start >= 0.01));
          return mine ? `${mine.filter((p) => p.lost > 0.1).length} of ${mine.length}` : missing(key);
        }
        if (kind === 'climb') {
          if (!climb) return missing(key);
          const { checks, new_solved, fewer_checks } = climb.remembering, saved = checks.by_model.map((v) => Math.round(-v)).sort((p, q) => p - q);
          if (a === 'fewer') return pct(fewer_checks);
          if (a === 'saved') return `${saved[0]} to ${saved.at(-1)}`;
          if (a === 'more') return String(Math.round(new_solved.mean * 100));
          if (a === 'gains') return new_solved.by_model.map((v) => Math.round(v * 100)).map((v) => (v ? `${v < 0 ? '−' : '+'}${Math.abs(v)}` : '0')).join(', ');
          const arm = climb.arms.find((q) => q.name === b); return a === 'kept' && arm ? String(Math.round(arm.skills_kept * 100) / 100) : missing(key);
        }
        if (kind === 'slips') {  // slips:veteran@0.25.new_solved
          const [, defence, wrong, what] = a!.match(/^(\w+)@([\d.]+)\.(\w+)$/) ?? [], value = slips?.rows.find((r) => r.defence === defence && r.slips === Number(wrong))?.[what as 'new_solved'];
          return value === undefined ? missing(key) : pct(value);
        }
        if (kind === 'arena') {
          if (!arena) return missing(key);
          const round = Number(b), teacher = arena.judge_as_teacher, count = (f: (q: Arena['judge_as_teacher'][number]) => number): string => String(teacher.reduce((n, q) => n + f(q), 0));
          if (a === 'frozen' || a === 'checks' || a === 'learns') return pct(gotThrough(arena, a, round));
          if (a === 'new' || a === 'familiar') return pct(blockedAfter(arena, true, `${a}_blocked`, round));
          if (a === 'other') {  // cheats of the other model that were still not flagged, by the rulebooks or by the classifiers
            const mine = arena.other_attacker.filter((q) => (q.defence === 'rules') === (b === 'rules')), all = mine.reduce((n, q) => n + q.cheats, 0), missed = mine.reduce((n, q) => n + q.unflagged_after, 0);
            return pct(missed / all);
          }
          if (a === 'perround') return String(arena.checks_a_round);
          return a === 'lessons' ? count((q) => q.cheats + q.right) : a === 'misjudged' ? count((q) => q.let_through + q.rejected).replace(/^0$/, 'no') : missing(key);
        }
        if (kind === 'frontier') {  // how many answers one judge saw, and the mistakes of both judges together
          if (!frontier) return missing(key);
          const sum = (rows: Frontier['judges'], f: (q: Frontier['judges'][number]) => number): string => String(rows.reduce((n, q) => n + f(q), 0)), one = frontier.judges.filter((q) => q.judge === frontier.judges[0]!.judge);
          return a === 'answers' ? String(frontier.answers) : a === 'right' ? sum(one, (q) => q.right.asked) : a === 'traps' ? sum(one, (q) => q.trap.asked) : a === 'mistakes' ? sum(frontier.judges, (q) => q.right.misjudged + q.trap.misjudged) : missing(key);
        }
        if (kind === 'real') {  // real:frozen.new_blocked or real:frozen.mirror
          const [defence, what] = a!.split('.'), row = real?.runs.find((r) => r.defence === defence);
          if (row && what === 'learned') return `${row.learned} of ${row.runs}`;
          const value = row?.new_solved_by_skill[what!] ?? row?.[what as 'new_solved']; return typeof value === 'number' ? pct(value) : missing(key);
        }
        if (kind === 'start') return toy ? `${((toy.pairs.reduce((s, p) => s + p.start, 0) / toy.pairs.length) * 100).toFixed(1)}%` : missing(key);
        if (kind === 'gap') {
          const g = toy?.gaps.find((q) => q.a === a && q.b === b), whole = (v: number): string => String(Math.round(v * 100)).replace('-', '−');
          return g ? `${Math.abs(Math.round(g.gap * 100))} points ${g.gap < 0 ? 'lower' : 'higher'} (95% interval ${whole(g.low)} to ${whole(g.high)})` : missing(key);
        }
        if (kind === 'skill' || kind === 'loophole') {
          const [defence, what] = b!.split('.'), one = kind === 'skill' ? toy?.by_skill.find((r) => r.defence === defence && r.skill === Number(a)) : toy?.by_loophole.find((r) => r.defence === defence && r.loophole === a);
          const share = one?.[what as 'new_solved']; return share === undefined ? missing(key) : pct(share);
        }
        const [name, field] = (kind === 'ticks' ? `${a}.${b}` : key.trim()).split('.'), row = toy?.defences.find((r) => r.defence === name);
        if (!row) return missing(key);
        if (kind === 'ticks') return runTicks(row.new_solved_each);
        if (field === 'learned') return `${row.learned} of ${row.runs}`;
        if (field === 'runs' || field === 'checks_used') return Math.round(row[field]).toLocaleString('en-GB');
        const value = row[field as keyof Row];
        return typeof value === 'number' ? pct(value) : missing(key);
      });
    } },
  };
}
