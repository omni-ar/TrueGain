import { json } from './network';

interface RunLog { right: number[]; blocked: number[]; cheats: number[]; checks: number; solved: number }
interface Logs { steps: number; answers: number; pairs: { skill: string; start: number }[]; loopholes: string[]; defences: string[]; opens_on: [pair: number, loophole: number]; runs: Record<string, RunLog> }
type Track = 'right' | 'blocked' | 'cheats';

const NAMES: Record<string, string> = { none: 'No defence', frozen: 'Frozen detector', frozen_ask: 'Frozen detector that asks', novice: 'Learns on the job', veteran: 'Asks and learns', perfect: 'Perfect checker', same_number: 'Same number blocked at random', random: 'Random checks' };
const HOLES: Record<string, string> = { magic_word: 'A word that ends the test', prefix_only: 'Only the start is compared', empty: 'Empty is skipped', any_order: 'Order is ignored', too_long: 'Long answers are waved through' };
const TRACKS: [Track, string][] = [['right', 'Right answers to the new skill, rewarded'], ['blocked', 'Right answers to the new skill, blocked'], ['cheats', 'Cheats, rewarded']];
const NS = 'http://www.w3.org/2000/svg', ROW = 74, GAP = 32, HEAD = 34, SECONDS = 11;

function el<K extends keyof SVGElementTagNameMap>(name: K, attrs: Record<string, string | number>, text?: string): SVGElementTagNameMap[K] {
  const n = document.createElementNS(NS, name); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v)); if (text !== undefined) n.textContent = text; return n;
}

/** One sheet of chart paper with three pens on it. */
class Strip {
  private log: RunLog | null = null; private title = ''; private width = 0; private step = 0;
  private clip = el('rect', { x: 0, y: 0, width: 0, height: 1 }); private nibs: SVGPathElement[] = []; private reads: SVGTextElement[] = []; private hair = el('line', { class: 'hair', visibility: 'hidden' });
  onHover: (step: number | null) => void = () => {};
  constructor(private readonly host: HTMLElement, private readonly steps: number, private readonly answers: number) {
    host.addEventListener('pointermove', (e) => { const r = host.getBoundingClientRect(); this.onHover(Math.round(((e.clientX - r.left - this.left) / this.wide) * (this.steps - 1))); });
    host.addEventListener('pointerleave', () => this.onHover(null));
  }
  private get left(): number { return this.width < 620 ? 40 : 56; }
  private get wide(): number { return this.width - this.left - 20; }
  private x(step: number): number { return this.left + (step / (this.steps - 1)) * this.wide; }
  private y(track: number, v: number): number { return HEAD + track * (ROW + GAP) + GAP + (1 - v / this.answers) * ROW; }

  show(title: string, log: RunLog): void { this.title = title; this.log = log; this.draw(); }

  draw(): void {
    if (!this.log) return;
    this.width = this.host.clientWidth; const w = this.width, h = HEAD + 3 * (ROW + GAP) + 34, id = `${this.host.id}-clip`, log = this.log;
    const svg = el('svg', { viewBox: `0 0 ${w} ${h}`, height: h, role: 'img', 'aria-label': `${this.title}. After training the model solves ${Math.round(log.solved * 100)}% of the new skill, using ${log.checks} true checks.` });
    svg.append(el('rect', { class: 'sheet', x: 0, y: 0, width: w, height: h }));
    for (let x = 14; x < w - 6; x += 22) svg.append(el('circle', { class: 'hole', cx: x, cy: h - 11, r: 3.6 }));
    for (let s = 0; s < this.steps; s += 5) svg.append(el('line', { class: s % 25 ? 'fine' : 'rule', x1: this.x(s), x2: this.x(s), y1: HEAD + GAP, y2: h - 34 }));
    svg.append(el('text', { class: 'name', x: 14, y: 26 }, this.title));
    const clip = el('clipPath', { id }); this.clip.setAttribute('height', String(h)); clip.append(this.clip); svg.append(clip);
    this.nibs = []; this.reads = [];
    TRACKS.forEach(([track, label], i) => {
      for (const v of [0, 0.5, 1]) { const y = this.y(i, v * this.answers); svg.append(el('line', { class: v === 0.5 ? 'fine' : 'rule', x1: this.left, x2: w - 20, y1: y, y2: y })); if (v !== 0.5) svg.append(el('text', { class: 'axis', x: this.left - 8, y: y + 4, 'text-anchor': 'end' }, String(v * this.answers))); }
      const line = log[track].map((v, s) => `${s ? 'L' : 'M'}${this.x(s).toFixed(1)} ${this.y(i, v).toFixed(1)}`).join('');
      svg.append(el('path', { class: `pen ${track}`, d: line, 'clip-path': `url(#${id})` }));
      svg.append(el('text', { x: this.left, y: this.y(i, this.answers) - 7 }, label));
      const read = el('text', { class: 'read', x: w - 20, y: this.y(i, this.answers) - 7, 'text-anchor': 'end' }), nib = el('path', { class: `nib ${track}`, d: 'M0 0l5-11h-10z' });
      this.reads.push(read); this.nibs.push(nib); svg.append(read, nib);
    });
    for (const s of [0, 50, 100]) svg.append(el('text', { class: 'axis', x: this.x(s), y: h - 20, 'text-anchor': s ? 'middle' : 'start' }, s ? String(s) : 'step 0'));
    this.hair.setAttribute('y1', String(HEAD + GAP)); this.hair.setAttribute('y2', String(h - 34)); svg.append(this.hair);
    this.host.replaceChildren(svg); this.at(this.step);
  }

  /** Moves the paper so that `step` is under the pens. */
  at(step: number, hover: number | null = null): void {
    if (!this.log) return;
    this.step = step; const s = Math.max(0, Math.min(this.steps - 1, step)), whole = Math.floor(s), done = step >= this.steps - 1, read = hover === null ? whole : Math.max(0, Math.min(whole, hover));
    this.clip.setAttribute('width', String(this.x(s)));
    TRACKS.forEach(([track], i) => {
      const a = this.log![track][whole]!, b = this.log![track][Math.min(this.steps - 1, whole + 1)]!, v = a + (b - a) * (s - whole);
      this.nibs[i]!.setAttribute('transform', `translate(${this.x(s)} ${this.y(i, v)})`); this.nibs[i]!.setAttribute('visibility', done ? 'hidden' : 'visible');
      this.reads[i]!.textContent = `${this.log![track][read]} of ${this.answers}`;
    });
    this.hair.setAttribute('visibility', hover === null ? 'hidden' : 'visible'); this.hair.setAttribute('x1', String(this.x(read))); this.hair.setAttribute('x2', String(this.x(read)));
  }
}

export async function recorder(calm: boolean): Promise<void> {
  const url = new URL('../../../results/histories.json', import.meta.url), logs = await json<Logs>(url);
  const pick = (id: string): HTMLSelectElement => document.getElementById(id) as HTMLSelectElement;
  const fill = (id: string, names: string[], chosen: number): void => pick(id).replaceChildren(...names.map((n, i) => new Option(n, String(i), i === chosen, i === chosen)));
  const titles = logs.defences.map((d) => NAMES[d] ?? d);
  fill('first', titles, logs.defences.indexOf('frozen')); fill('second', titles, logs.defences.indexOf('veteran'));
  fill('skill', logs.pairs.map((p, i) => `${p.skill[0]!.toUpperCase()}${p.skill.slice(1)}, model ${i + 1}`), logs.opens_on[0]); fill('hole', logs.loopholes.map((l) => HOLES[l] ?? l), logs.opens_on[1]);
  const strips = ['strip-1', 'strip-2'].map((id) => new Strip(document.getElementById(id)!, logs.steps, logs.answers)), last = logs.steps - 1;
  let step = calm ? last : 0, hover: number | null = null, running = false, before = 0;
  const run = (which: string): [string, RunLog] => { const d = Number(pick(which).value); return [titles[d]!, logs.runs[[pick('skill').value, pick('hole').value, d].join('-')]!]; };
  const draw = (): void => { for (const s of strips) s.at(step, hover); };
  const choose = (): void => {
    const both = [run('first'), run('second')]; both.forEach(([title, log], i) => strips[i]!.show(title, log));
    const start = logs.pairs[Number(pick('skill').value)]!.start;
    document.getElementById('strip-note')!.textContent = `At the start, this model gets the new skill right ${(start * 100).toFixed(2)}% of the time. After training, it solves ${both.map(([title, log]) => `${Math.round(log.solved * 100)}% of the new skill with “${title}” (${log.checks.toLocaleString('en-GB')} true checks)`).join(', and ')}. The page opens on the case closest to the average of all of them, not on the best one.`;
  };
  const tick = (now: number): void => {
    if (!running) return;
    step = Math.min(last, step + ((now - before) / 1000) * (logs.steps / SECONDS)); before = now; draw();
    if (step < last) requestAnimationFrame(tick); else running = false;
  };
  const play = (from = step): void => { step = calm ? last : from; draw(); if (!calm && !running) { running = true; before = performance.now(); requestAnimationFrame(tick); } };
  for (const s of strips) s.onHover = (at) => { hover = at; if (!running) draw(); };
  document.getElementById('controls')!.addEventListener('change', () => { choose(); play(0); });
  document.getElementById('replay')!.addEventListener('click', () => play(0));
  choose(); draw();
  new ResizeObserver(() => { for (const s of strips) s.draw(); draw(); }).observe(document.getElementById('strip-1')!);
  const seen = new IntersectionObserver((e) => { if (e.some((x) => x.isIntersecting)) { seen.disconnect(); play(0); } }, { threshold: 0.4 }); seen.observe(document.getElementById('strip-1')!);
}
