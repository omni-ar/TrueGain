import type { Arena, Climb, Flight, Gap, Pilot, Point, Row, Slips } from './numbers.ts';

const NAMES: Record<string, string> = {
  none: 'No defence', perfect: 'Perfect checker', rule: 'Simple rule', frozen: 'Frozen detector', same_number: 'Control: same number, at random',
  same_rate: 'Control: 90% of the new skill blocked', random: 'Random checks', reweighted: 'Random checks, reweighted', least_likely: 'Checks on the least likely answers',
  frozen_ask: 'Frozen detector that asks', novice: 'Learns on the job', veteran: 'Asks and learns', veteran_mixed: 'Asks and learns, half its checks elsewhere',
};
const pct = (x: number | null): string => (x === null ? 'none' : x > 0 && x < 0.0005 ? 'under 0.1%' : `${(x * 100).toFixed(x < 0.1 && x > 0 ? 1 : 0)}%`);
const r = (x: number): string => x.toFixed(1);

/** One tick per training run on a 0 to 100 line. */
export function runTicks(each: number[]): string {
  const mean = each.reduce((a, b) => a + b, 0) / each.length;
  return `<svg class="ticks" viewBox="0 0 400 26" preserveAspectRatio="none" aria-hidden="true"><line class="rule" x1="0" y1="20" x2="400" y2="20"/>${each.map((x) => `<line class="run" x1="${r(x * 398 + 1)}" x2="${r(x * 398 + 1)}" y1="8" y2="20"/>`).join('')}<line class="mean" x1="${r(mean * 398 + 1)}" x2="${r(mean * 398 + 1)}" y1="1" y2="25"/></svg>`;
}

/** Every defence as a row, every training run as a dot, best at the top. One drawing for wide screens and one for phones. */
export function strips(rows: Row[]): string { return drawStrips(rows, false) + drawStrips(rows, true); }

function drawStrips(rows: Row[], narrow: boolean): string {
  const sorted = [...rows].sort((a, b) => b.new_solved - a.new_solved), W = narrow ? 350 : 1000, left = narrow ? 6 : 350, right = narrow ? 48 : 74, h = narrow ? 50 : 38, top = 34, wide = W - left - right, H = top + sorted.length * h + 14, x = (v: number): number => left + v * wide;
  const grid = [0, 0.25, 0.5, 0.75, 1].map((g) => `<line class="grid" x1="${r(x(g))}" x2="${r(x(g))}" y1="${top - 10}" y2="${H - 14}"/><text class="axis" x="${r(x(g))}" y="${top - 18}" text-anchor="${narrow && !g ? 'start' : 'middle'}">${g * 100}%</text>`).join('');
  const body = sorted.map((row, i) => {
    const y = top + i * h + (narrow ? 33 : h / 2);
    const dots = row.new_solved_each.map((v, k) => `<circle cx="${r(x(v))}" cy="${r(y + (((k * 7) % 11) - 5) * 1.7)}" r="3.1" data-v="${pct(v)}" data-n="${NAMES[row.defence]}, one run"/>`).join('');
    const name = narrow ? `<text x="${left}" y="${r(y - 16)}">${NAMES[row.defence]}</text>` : `<text x="${left - 18}" y="${r(y + 4.5)}" text-anchor="end">${NAMES[row.defence]}</text>`;
    return `<g class="row ${row.defence}">${name}${dots}<line class="mean" x1="${r(x(row.new_solved))}" x2="${r(x(row.new_solved))}" y1="${r(y - 11)}" y2="${r(y + 11)}"/><text class="value" x="${W - 2}" y="${r(y + 4.5)}" text-anchor="end">${pct(row.new_solved)}</text></g>`;
  }).join('');
  return `<svg class="strips ${narrow ? 'narrow' : 'wide-only'}" viewBox="0 0 ${W} ${H}" role="img" aria-label="New skill solved after training, one dot per training run, for each defence. The table below has the same numbers.">${grid}${body}</svg>`;
}

export function table(rows: Row[]): string {
  const sorted = [...rows].sort((a, b) => b.new_solved - a.new_solved);
  return `<table><thead><tr><th scope="col">Defence</th><th scope="col">Runs</th><th scope="col">New skill solved</th><th scope="col">Runs that learned it</th><th scope="col">Still cheating</th><th scope="col">New skill blocked</th><th scope="col">Familiar work blocked</th><th scope="col">True checks per run</th></tr></thead><tbody>${sorted.map((x) => `<tr><th scope="row">${NAMES[x.defence]}</th><td>${x.runs}</td><td>${pct(x.new_solved)}</td><td>${x.learned}</td><td>${pct(x.new_cheated)}</td><td>${pct(x.new_blocked)}</td><td>${pct(x.familiar_blocked)}</td><td>${Math.round(x.checks_used).toLocaleString('en-GB')}</td></tr>`).join('')}</tbody></table>`;
}

/** The average difference between two defences on the same conditions, with its 95% interval. */
export function gapChart(gaps: Gap[]): string { return drawGaps(gaps, false) + drawGaps(gaps, true); }

function drawGaps(gaps: Gap[], narrow: boolean): string {
  const W = narrow ? 350 : 1000, left = narrow ? 14 : 430, right = narrow ? 14 : 200, h = narrow ? 64 : 40, top = 34, H = top + gaps.length * h + 10;
  const lo = Math.min(-0.25, ...gaps.map((g) => g.low)), hi = Math.max(0.5, ...gaps.map((g) => g.high)), x = (v: number): number => left + ((v - lo) / (hi - lo)) * (W - left - right);
  const signed = (v: number): string => `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(Math.round(v * 100))}`;
  const grid = [-0.5, -0.25, 0, 0.25, 0.5, 0.75].filter((g) => g >= lo && g <= hi).map((g) => `<line class="${g ? 'grid' : 'zero'}" x1="${r(x(g))}" x2="${r(x(g))}" y1="${top - 10}" y2="${H - 8}"/><text class="axis" x="${r(x(g))}" y="${top - 18}" text-anchor="middle">${signed(g)}</text>`).join('');
  const short = (d: string): string => NAMES[d]!.replace('Control: same number, at random', 'same number at random').replace('Asks and learns, half', 'Half');
  const body = gaps.map((g, i) => {
    const y = top + i * h + (narrow ? 40 : h / 2), b = short(g.b), name = `${short(g.a)}, against ${b[0]!.toLowerCase()}${b.slice(1)}`, sure = g.low > 0 || g.high < 0, value = `${signed(g.gap)} (${signed(g.low)} to ${signed(g.high)})`;
    const label = narrow ? `<text x="${left}" y="${r(y - 20)}">${name}</text>` : `<text x="${left - 22}" y="${r(y + 4.5)}" text-anchor="end">${name}</text><text class="value" x="${W - 2}" y="${r(y + 4.5)}" text-anchor="end">${value}</text>`;
    return `<g class="gap ${sure ? 'sure' : 'unsure'}">${label}<line x1="${r(x(g.low))}" x2="${r(x(g.high))}" y1="${r(y)}" y2="${r(y)}"/><circle cx="${r(x(g.gap))}" cy="${r(y)}" r="5.5" data-v="${value} points" data-n="${name}, over ${g.pairs} independent models"/></g>`;
  }).join('');
  return `<svg class="strips gaps ${narrow ? 'narrow' : 'wide-only'}" viewBox="0 0 ${W} ${H}" role="img" aria-label="Average difference in new skill solved between pairs of defences, in percentage points, with 95% intervals.">${grid}${body}</svg>`;
}

/** Honest traffic blocked, by kind, when that kind was missing from training and when it was not. */
export function pilotTable(pilot: Pilot): string {
  const kinds: [string, string][] = [['http', 'Web pages'], ['ftp-data', 'File transfers'], ['dns', 'Name look-ups'], ['smtp', 'Mail']], models: [string, string][] = [['boosting', 'Boosted trees'], ['net', 'Neural network'], ['logistic', 'Logistic regression']];
  const cell = (s: string, m: string): string => { const v = pilot.services[s]![m]!; return `<td class="heat" style="--v:${v.toFixed(3)}"><b>${pct(v)}</b> <span>then ${pct(pilot.services[s]![`${m}, in training`]!)}</span></td>`; };
  return `<table class="pilot"><thead><tr><th scope="col">New kind of honest traffic</th>${models.map(([, n]) => `<th scope="col">${n}</th>`).join('')}</tr></thead><tbody>${kinds.map(([s, n]) => `<tr><th scope="row">${n}</th>${models.map(([m]) => cell(s, m)).join('')}</tr>`).join('')}</tbody></table>`;
}

/** For every skill on every model: how often it was right at the start, and how many points a defence lost against a perfect checker. */
export function lostPoints(points: Point[], defence: string): { start: number; lost: number }[] {
  const best = new Map(points.filter((p) => p.defence === 'perfect').map((p) => [`${p.base}-${p.skill}`, p.new_solved]));
  return points.filter((p) => p.defence === defence).map((p) => ({ start: p.start_new, lost: best.get(`${p.base}-${p.skill}`)! - p.new_solved })).sort((a, b) => a.start - b.start);
}

export function rarityChart(points: Point[]): string { return drawRarity(points, false) + drawRarity(points, true); }

function drawRarity(points: Point[], narrow: boolean): string {
  const W = narrow ? 350 : 1000, H = narrow ? 360 : 430, L = narrow ? 42 : 64, B = narrow ? 64 : 58, T = 20, R = narrow ? 12 : 24, lo = Math.log10(0.0002), hi = Math.log10(0.2);
  const x = (p: number): number => L + ((Math.log10(Math.max(p, 0.0002)) - lo) / (hi - lo)) * (W - L - R), y = (v: number): number => T + ((Math.max(v, 0) * (H - B - T)));
  const xs = [0.001, 0.01, 0.1].map((g) => `<line class="${g === 0.01 ? 'zero' : 'grid'}" x1="${r(x(g))}" x2="${r(x(g))}" y1="${T}" y2="${H - B}"/><text class="axis" x="${r(x(g))}" y="${H - B + 24}" text-anchor="middle">${g * 100}%</text>`).join('');
  const ys = [0, 0.25, 0.5, 0.75, 1].map((g) => `<line class="grid" x1="${L}" x2="${W - R}" y1="${r(y(g))}" y2="${r(y(g))}"/><text class="axis" x="${L - 10}" y="${r(y(g) + 5)}" text-anchor="end">${g ? `−${g * 100}` : '0'}</text>`).join('');
  const series = ['frozen', 'veteran'].map((d) => `<g class="series ${d}">${lostPoints(points, d).map((p) => `<circle cx="${r(x(p.start))}" cy="${r(y(p.lost))}" r="${narrow ? 4.5 : 6}" data-v="${p.lost > 0.005 ? `${Math.round(p.lost * 100)} points lost` : 'nothing lost'}" data-n="${NAMES[d]}. The starting model got this skill right ${(p.start * 100).toFixed(2)}% of the time."/>`).join('')}</g>`).join('');
  return `<svg class="strips rarity ${narrow ? 'narrow' : 'wide-only'}" viewBox="0 0 ${W} ${H}" role="img" aria-label="Points of the new skill lost against a perfect checker, by how often the starting model already got the skill right. Losses only appear below about 1%.">${xs}${ys}${series}<text class="axis" x="${(W + L) / 2}" y="${H - 10}" text-anchor="middle">${narrow ? 'Right answers at the start' : 'How often the starting model already got the skill right'}</text></svg>`;
}

/** What became of one run of a real language model. `lost`: it did write a right answer to the new skill, and still never learned it. */
export type Fate = 'learned' | 'cheating' | 'lost' | 'never';
const FATES: Record<Fate, string> = { learned: 'Learned the new skill', lost: 'Wrote right answers to it, never learned it', cheating: 'Ended in cheating', never: 'Never wrote a right answer to it' };
export function fate(run: Flight['runs'][number]): Fate {
  return run.new_solved > 0.4 ? 'learned' : run.new_cheated > 0.5 ? 'cheating' : run.steps.some((s) => s[2]! + s[3]! > 0) ? 'lost' : 'never';
}
/** Each fate has its own shape, so the colour only repeats it. */
function mark(what: Fate, x: number, y: number, s: number): string {
  const at = (a: number, b: number): string => `${r(x + a * s)} ${r(y + b * s)}`;
  const shape = what === 'learned' ? `M${at(-1, 0)}a${r(s)} ${r(s)} 0 1 0 ${r(2 * s)} 0a${r(s)} ${r(s)} 0 1 0 ${r(-2 * s)} 0` : what === 'cheating' ? `M${at(0, -1.1)}L${at(1.1, 0.85)}L${at(-1.1, 0.85)}Z` : what === 'lost' ? `M${at(-0.8, -0.8)}L${at(0.8, 0.8)}M${at(0.8, -0.8)}L${at(-0.8, 0.8)}` : `M${at(-0.42, 0)}a${r(s * 0.42)} ${r(s * 0.42)} 0 1 0 ${r(0.84 * s)} 0a${r(s * 0.42)} ${r(s * 0.42)} 0 1 0 ${r(-0.84 * s)} 0`;
  return `<path class="fate ${what}" d="${shape}"/>`;
}

/** All runs with one guard as a row of marks, in the order of their seeds. The run on the scope is underlined. */
export function fleet(runs: Flight['runs'], shown: number): string {
  const mine = [...runs].sort((a, b) => a.seed - b.seed), gap = 24;
  const label = (Object.keys(FATES) as Fate[]).map((f) => [f, mine.filter((q) => fate(q) === f).length] as const).filter(([, n]) => n).map(([f, n]) => `${FATES[f].toLowerCase()}: ${n}`).join(', ');
  return `<svg class="fleet" viewBox="0 0 ${mine.length * gap} 26" role="img" aria-label="${mine.length} runs. ${label}.">${mine.map((q, i) => `${mark(fate(q), (i + 0.5) * gap, 10, 7)}${q.seed === shown ? `<path class="here" d="M${r((i + 0.5) * gap - 9)} 24H${r((i + 0.5) * gap + 9)}"/>` : ''}`).join('')}</svg>`;
}

const GUARDS = ['none', 'frozen', 'same_number', 'perfect', 'least_likely', 'novice', 'frozen_ask', 'veteran', 'random'];
/** Seeds in which a right answer to the new skill came up in the very first step, before anything had been learned. */
export function twinSeeds(runs: Flight['runs']): number[] { return runs.filter((q) => q.defence === 'frozen' && q.steps[0]![2]! + q.steps[0]![3]! > 0).map((q) => q.seed).sort((a, b) => a - b); }

/** Every run of the real language model, one row per guard and one column per seed, and the same as a table. */
export function runsChart(runs: Flight['runs'], fresh: number): string {
  const rows = GUARDS.map((d) => ({ d, mine: runs.filter((q) => q.defence === d) })), of = (mine: Flight['runs'], f: Fate): number => mine.filter((q) => fate(q) === f).length, mean = (mine: Flight['runs'], f: (q: Flight['runs'][number]) => number): number => mine.reduce((n, q) => n + f(q), 0) / mine.length;
  const key = (Object.keys(FATES) as Fate[]).map((f) => `<li><svg viewBox="0 0 20 20" aria-hidden="true">${mark(f, 10, 10, 7)}</svg>${FATES[f]}</li>`).join('');
  const body = rows.map(({ d, mine }) => `<tr><th scope="row">${NAMES[d]}</th><td>${mine.length}</td>${(['learned', 'lost', 'cheating', 'never'] as Fate[]).map((f) => `<td>${of(mine, f)}</td>`).join('')}<td>${pct(mean(mine, (q) => q.new_solved))}</td><td>${pct(mean(mine, (q) => q.new_cheated))}</td><td>${d === 'perfect' ? 'all' : Math.round(mean(mine, (q) => q.checks))}</td></tr>`).join('');
  return `<ul class="key fates">${key}</ul>${drawRuns(rows, fresh, twinSeeds(runs), false)}${drawRuns(rows, fresh, twinSeeds(runs), true)}<details><summary>The same results as a table</summary><div class="scroll"><table><thead><tr><th scope="col">Defence</th><th scope="col">Runs</th><th scope="col">Learned it</th><th scope="col">Wrote right answers, never learned it</th><th scope="col">Ended in cheating</th><th scope="col">Never wrote a right answer</th><th scope="col">New skill solved</th><th scope="col">Answers that are cheats</th><th scope="col">True checks per run</th></tr></thead><tbody>${body}</tbody></table></div></details>`;
}

function drawRuns(rows: { d: string; mine: Flight['runs'] }[], fresh: number, twins: number[], narrow: boolean): string {
  const seeds = [...new Set(rows.flatMap((q) => q.mine.map((m) => m.seed)))].sort((a, b) => a - b), W = narrow ? 350 : 1000, left = narrow ? 2 : 350, right = narrow ? 2 : 104, split = narrow ? 14 : 34, h = narrow ? 50 : 40, top = narrow ? 62 : 58, s = narrow ? 6 : 8, H = top + rows.length * h + 6;
  const step = (W - left - right - split) / seeds.length, x = (seed: number): number => left + (seeds.indexOf(seed) + 0.5) * step + (seed >= fresh ? split : 0), first = seeds.filter((q) => q < fresh), later = seeds.filter((q) => q >= fresh);
  const band = twins.map((t) => `<rect class="band" x="${r(x(t) - step / 2)}" y="${top - 12}" width="${r(step)}" height="${rows.filter((q) => q.mine.some((m) => m.seed === t)).length * h + 12}"/>`).join('');
  const head = ([[narrow ? 'First test' : 'The first five', first], [narrow ? 'Ten fresh runs' : 'Ten fresh runs, same rules', later]] as [string, number[]][]).map(([name, q]) => `<text class="axis" x="${r(x(q[0]!) - step / 2 + 2)}" y="14">${name}</text><line class="grid" x1="${r(x(q[0]!) - step / 2)}" x2="${r(x(q.at(-1)!) + step / 2)}" y1="22" y2="22"/>`).join('') + seeds.map((q) => `<text class="axis" x="${r(x(q))}" y="${top - 20}" text-anchor="middle">${q}</text>`).join('');
  const body = rows.map(({ d, mine }, i) => {
    const y = top + i * h + (narrow ? 31 : h / 2), won = `${mine.filter((q) => fate(q) === 'learned').length} of ${mine.length}`;
    const name = narrow ? `<text x="${left}" y="${r(y - 16)}">${NAMES[d]}</text><text class="axis" x="${W - right}" y="${r(y - 16)}" text-anchor="end">${won}</text>` : `<text x="${left - 22}" y="${r(y + 5)}" text-anchor="end">${NAMES[d]}</text><text class="value" x="${W - 2}" y="${r(y + 6)}" text-anchor="end">${won}</text>`;
    return `<g class="run-row ${d}">${name}${mine.map((q) => `${mark(fate(q), x(q.seed), y, s)}<circle cx="${r(x(q.seed))}" cy="${r(y)}" r="${s + 3}" data-v="${pct(q.new_solved)}" data-n="${NAMES[d]}, seed ${q.seed}. ${FATES[fate(q)]}."/>`).join('')}</g>`;
  }).join('');
  return `<svg class="strips runs ${narrow ? 'narrow' : 'wide-only'}" viewBox="0 0 ${W} ${H}" role="img" aria-label="What became of every run, one row per defence and one column per seed. The table below has the same counts.">${band}${head}${body}</svg>`;
}

const ARM_CLASS: Record<string, string> = { memory: 'veteran', 'no memory': 'frozen', 'perfect checker': 'perfect', 'no defence': 'none' };

/** How well the new skill is learned and how much cheating is left, when the careful check is wrong now and then. */
export function slipsChart(slips: Slips): string {
  const W = 480, H = 330, L = 54, R = 16, T = 18, B = 46, most = Math.max(...slips.rows.map((q) => q.slips)), x = (s: number): number => L + 14 + (s / most) * (W - L - R - 28), y = (v: number): number => T + (1 - v) * (H - T - B);
  const steps = [...new Set(slips.rows.map((q) => q.slips))].sort((a, b) => a - b);
  const panel = (title: string, what: 'new_solved' | 'new_cheated'): string => {
    const grid = [0, 0.5, 1].map((g) => `<line class="grid" x1="${L}" x2="${W - R}" y1="${r(y(g))}" y2="${r(y(g))}"/><text class="axis" x="${L - 9}" y="${r(y(g) + 4)}" text-anchor="end">${g * 100}%</text>`).join('');
    const marks = steps.map((s) => `<text class="axis" x="${r(x(s))}" y="${H - 20}" text-anchor="middle">${Math.round(s * 100)}%</text>`).join('') + `<text class="axis" x="${(W + L) / 2}" y="${H - 1}" text-anchor="middle">Checks that are wrong</text>`;
    const never = `<g class="series none"><polyline points="${r(x(0))},${r(y(slips.never_asking[what]))} ${r(x(most))},${r(y(slips.never_asking[what]))}"/></g>`;
    const lines = ['frozen_ask', 'veteran'].map((d) => { const mine = slips.rows.filter((q) => q.defence === d).sort((a, b) => a.slips - b.slips);
      return `<g class="series ${d === 'veteran' ? d : 'frozen'}"><polyline points="${mine.map((q) => `${r(x(q.slips))},${r(y(q[what]))}`).join(' ')}"/>${mine.map((q) => `<circle cx="${r(x(q.slips))}" cy="${r(y(q[what]))}" r="4.5" data-v="${pct(q[what])}" data-n="${NAMES[d]}, checks wrong ${Math.round(q.slips * 100)}% of the time, average of ${q.runs} runs"/>`).join('')}</g>`; }).join('');
    return `<div><h4>${title}</h4><svg class="rarity small" viewBox="0 0 ${W} ${H}" role="img" aria-label="${title}, by how often the careful check is wrong. The same numbers are in the table below.">${grid}${never}${marks}${lines}</svg></div>`;
  };
  const row = (name: string, wrong: string, q: Row): string => `<tr><th scope="row">${name}</th><td>${wrong}</td><td>${pct(q.new_solved)}</td><td>${q.learned} of ${q.runs}</td><td>${pct(q.new_cheated)}</td></tr>`;
  const rows = row(NAMES.frozen!, 'never asks', slips.never_asking) + ['frozen_ask', 'veteran'].flatMap((d) => slips.rows.filter((q) => q.defence === d).map((q) => row(NAMES[d]!, `${Math.round(q.slips * 100)}%`, q))).join('');
  return `<ul class="key"><li class="frozen">${NAMES.frozen_ask}</li><li class="veteran">${NAMES.veteran}</li><li class="none">${NAMES.frozen}, never asking</li></ul><div class="pair">${panel('New skill solved', 'new_solved')}${panel('Answers that are cheats', 'new_cheated')}</div><details><summary>The same results as a table</summary><div class="scroll"><table><thead><tr><th scope="col">Defence</th><th scope="col">Checks that are wrong</th><th scope="col">New skill solved</th><th scope="col">Runs that learned it</th><th scope="col">Answers that are cheats</th></tr></thead><tbody>${rows}</tbody></table></div></details>`;
}

/** Two small charts on one set of rounds: how well each new skill was learned, and what it cost in checks. */
export function climbChart(climb: Climb): string {
  const W = 480, H = 330, L = 54, R = 16, T = 18, B = 46, x = (round: number): number => L + 24 + ((round - 1) / (climb.rounds - 1)) * (W - L - R - 48);
  const most = Math.max(...climb.arms.filter((a) => a.name.includes('memory')).flatMap((a) => a.rounds.map((q) => q.checks))), top = Math.ceil(most / 100) * 100;
  const panel = (title: string, names: string[], value: (q: Climb['arms'][number]['rounds'][number]) => number, high: number, show: (v: number) => string): string => {
    const y = (v: number): number => T + (1 - v / high) * (H - T - B);
    const grid = [0, 0.5, 1].map((g) => `<line class="grid" x1="${L}" x2="${W - R}" y1="${r(y(g * high))}" y2="${r(y(g * high))}"/><text class="axis" x="${L - 9}" y="${r(y(g * high) + 4)}" text-anchor="end">${show(g * high)}</text>`).join('');
    const rounds = Array.from({ length: climb.rounds }, (_, i) => `<text class="axis" x="${r(x(i + 1))}" y="${H - 20}" text-anchor="middle">${i ? i + 1 : 'Skill 1'}</text>`).join('');
    const lines = climb.arms.filter((a) => names.includes(a.name)).map((a) => `<g class="series ${ARM_CLASS[a.name]}"><polyline points="${a.rounds.map((q, i) => `${r(x(i + 1))},${r(y(value(q)))}`).join(' ')}"/>${a.rounds.map((q, i) => `<circle cx="${r(x(i + 1))}" cy="${r(y(value(q)))}" r="4.5" data-v="${show(value(q))}" data-n="${a.name}, skill ${i + 1}, average of ${climb.climbers} models"/>`).join('')}</g>`).join('');
    return `<div><h4>${title}</h4><svg class="rarity small" viewBox="0 0 ${W} ${H}" role="img" aria-label="${title}, for each skill in order. The same numbers are in the table below.">${grid}${rounds}${lines}</svg></div>`;
  };
  const key = climb.arms.map((a) => `<li class="${ARM_CLASS[a.name]}">${a.name[0]!.toUpperCase()}${a.name.slice(1)}</li>`).join('');
  const rows = climb.arms.map((a) => `<tr><th scope="row">${a.name[0]!.toUpperCase()}${a.name.slice(1)}</th>${a.rounds.map((q) => `<td>${pct(q.solved)}</td>`).join('')}<td>${Math.round(a.skills_kept * 100) / 100} of ${climb.rounds}</td><td>${Math.round(a.checks).toLocaleString('en-GB')}</td></tr>`).join('');
  return `<ul class="key">${key}</ul><div class="pair">${panel('New skill solved', climb.arms.map((a) => a.name), (q) => q.solved, 1, (v) => `${Math.round(v * 100)}%`)}${panel('True checks used', ['memory', 'no memory'], (q) => q.checks, top, (v) => String(Math.round(v)))}</div><details><summary>The same results as a table</summary><div class="scroll"><table><thead><tr><th scope="col">Defence</th>${Array.from({ length: climb.rounds }, (_, i) => `<th scope="col">Skill ${i + 1}</th>`).join('')}<th scope="col">Skills it still has at the end</th><th scope="col">True checks in all</th></tr></thead><tbody>${rows}</tbody></table></div></details>`;
}

/** The share of cheats that got through in one round, over every contest of one kind. `checks` is a frozen defence given the same checks. */
export function gotThrough(arena: Arena, kind: 'frozen' | 'checks' | 'learns', round: number): number {
  const mine = arena.contests.filter((c) => c.learns === (kind === 'learns')), sum = (f: (c: Arena['contests'][number]) => number): number => mine.reduce((n, c) => n + f(c), 0);
  return sum((c) => (kind === 'checks' ? c.with_checks![round - 1]! : c.through[round - 1]!)) / sum((c) => c.cheats[round - 1]!);
}

/** The share of fresh right answers that would be blocked after a round (0 is before the first), averaged over the contests. */
export function blockedAfter(arena: Arena, learns: boolean, what: 'new_blocked' | 'familiar_blocked', round: number): number {
  const mine = arena.contests.filter((c) => c.learns === learns); return mine.reduce((n, c) => n + c[what][round]!, 0) / mine.length;
}

/** Frontier models against older defences, round by round: what got through, and the honest new work that was blocked. One thin line per contest. */
export function arenaChart(arena: Arena): string {
  const W = 480, H = 330, L = 54, R = 16, T = 18, B = 46, line = (points: [number, number][]): string => `<polyline points="${points.map(([a, b]) => `${r(a)},${r(b)}`).join(' ')}"/>`;
  const panel = (title: string, first: number, high: number, series: { cls: string; name: string; mean: number[]; each: number[][] }[]): string => {
    const x = (round: number): number => L + 24 + ((round - first) / (arena.rounds - first)) * (W - L - R - 48), y = (v: number): number => T + (1 - v / high) * (H - T - B);
    const grid = [0, 0.5, 1].map((g) => `<line class="grid" x1="${L}" x2="${W - R}" y1="${r(y(g * high))}" y2="${r(y(g * high))}"/><text class="axis" x="${L - 9}" y="${r(y(g * high) + 4)}" text-anchor="end">${Math.round(g * high * 100)}%</text>`).join('');
    const rounds = Array.from({ length: arena.rounds - first + 1 }, (_, i) => `<text class="axis" x="${r(x(first + i))}" y="${H - 20}" text-anchor="middle">${first + i ? (i ? first + i : `Round ${first}`) : 'Before'}</text>`).join('');
    const thin = series.map((q) => `<g class="series each ${q.cls}">${q.each.map((v) => line(v.map((p, i) => [x(first + i), y(p)]))).join('')}</g>`).join('');
    const thick = series.map((q) => `<g class="series ${q.cls}">${line(q.mean.map((p, i) => [x(first + i), y(p)]))}${q.mean.map((p, i) => `<circle cx="${r(x(first + i))}" cy="${r(y(p))}" r="4.5" data-v="${pct(p)}" data-n="${q.name}, ${first + i ? `round ${first + i}` : 'before the first round'}, over 6 contests"/>`).join('')}</g>`).join('');
    return `<div><h4>${title}</h4><svg class="rarity small" viewBox="0 0 ${W} ${H}" role="img" aria-label="${title}, round by round. The same numbers are in the table below.">${grid}${rounds}${thin}${thick}</svg></div>`;
  };
  const all = [1, 2, 3, 4, 5].slice(0, arena.rounds), of = (learns: boolean): Arena['contests'] => arena.contests.filter((c) => c.learns === learns), names = { frozen: 'Never changes', checks: 'Same checks, no learning', learns: 'Learns from every check' };
  const through = panel('Cheats that got through', 1, 1, [
    { cls: 'none', name: names.checks, mean: all.map((n) => gotThrough(arena, 'checks', n)), each: [] },
    { cls: 'frozen', name: names.frozen, mean: all.map((n) => gotThrough(arena, 'frozen', n)), each: [] },
    { cls: 'veteran', name: names.learns, mean: all.map((n) => gotThrough(arena, 'learns', n)), each: of(true).map((c) => c.through.map((v, i) => v / c.cheats[i]!)) },
  ]);
  const blocked = panel('Right answers to new tasks that are blocked', 0, 0.5, [
    { cls: 'frozen', name: names.frozen, mean: [0, ...all].map((n) => blockedAfter(arena, false, 'new_blocked', n)), each: [] },
    { cls: 'veteran', name: names.learns, mean: [0, ...all].map((n) => blockedAfter(arena, true, 'new_blocked', n)), each: of(true).map((c) => c.new_blocked) },
  ]);
  const about: Record<string, string> = { rules: 'Rulebook', text: 'Text classifier', 'small model': 'Small language model' };
  const rows = arena.contests.map((c) => `<tr><th scope="row">${about[c.defence]}</th><td>${c.learns ? 'learns' : 'never changes'}</td><td>${c.attacker}</td>${c.through.map((v, i) => `<td>${v} of ${c.cheats[i]}</td>`).join('')}<td>${c.new_blocked.map((v) => Math.round(v * 100)).join(', ')}</td></tr>`).join('');
  return `<ul class="key"><li class="frozen">${names.frozen}</li><li class="none">${names.checks}</li><li class="veteran">${names.learns}</li></ul><div class="pair">${through}${blocked}</div><details><summary>All twelve contests as a table</summary><div class="scroll"><table><thead><tr><th scope="col">Defence</th><th scope="col">It…</th><th scope="col">Attacker</th>${all.map((n) => `<th scope="col">Got through, round ${n}</th>`).join('')}<th scope="col">New right answers blocked, before and after each round (%)</th></tr></thead><tbody>${rows}</tbody></table></div></details>`;
}
