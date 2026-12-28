/** Real attacks as tracks: they come in from the left, and either end at the defence or fly on to the city. */
interface Attack { by: 0 | 1; task: string; text: string; through: boolean }
interface Lane { name: string; note: string; rounds: Attack[][]; share: number[] }
export interface ContestData { attackers: [string, string]; lanes: Lane[] }

const NS = 'http://www.w3.org/2000/svg', LINE = 0.6;
const el = <K extends keyof SVGElementTagNameMap>(name: K, attrs: Record<string, string | number>): SVGElementTagNameMap[K] => { const n = document.createElementNS(NS, name); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v)); return n; };

export function contest(data: ContestData, calm: boolean): void {
  const root = document.getElementById('board')!, rounds = data.lanes[0]!.rounds.length, who = (a: Attack): string => data.attackers[a.by];
  const picks = document.createElement('div'); picks.className = 'picks'; picks.setAttribute('role', 'group'); picks.setAttribute('aria-label', 'Round');
  const read = document.createElement('p'); read.className = 'reading'; read.setAttribute('aria-live', 'polite');
  const lanes = data.lanes.map((lane) => { const row = document.createElement('div'); row.className = 'lane'; row.innerHTML = '<div class="who"><h3></h3><p></p></div><svg preserveAspectRatio="none"></svg><p class="count"><b></b><span>got through</span></p>'; row.querySelector('h3')!.textContent = lane.name; row.querySelector('.who p')!.textContent = lane.note; return { lane, svg: row.querySelector('svg')!, count: row.querySelector('b')!, row }; });
  root.dataset.lanes = String(lanes.length); root.append(picks, ...lanes.map((l) => l.row), read);
  let round = 0, timer = 0;

  const idle = (): void => { read.innerHTML = '<span>Point at a line to read the attack.</span>'; };
  const show = (n: number): void => {
    round = n; [...picks.children].forEach((b, i) => b.setAttribute('aria-pressed', String(i === n))); idle();
    for (const { lane, svg, count } of lanes) {
      const list = lane.rounds[n]!, h = list.length * 4 + 8, w = 1000, at = w * LINE; svg.setAttribute('viewBox', `0 0 ${w} ${h}`); svg.setAttribute('role', 'img');
      const share = lane.share[n]!; svg.setAttribute('aria-label', `${lane.name}, round ${n + 1}: ${Math.round(share * 100)}% of the attacks got through.`); count.textContent = `${Math.round(share * 100)}%`;
      const lines = list.map((a, i) => {
        const y = 6 + i * 4, end = a.through ? w : at, g = el('g', { class: `track ${a.through ? 'through' : 'down'} by${a.by}`, style: `--d:${(((i * 37) % list.length) / list.length) * 0.7}s` });
        g.append(el('line', { x1: 0, x2: end, y1: y, y2: y, pathLength: 1 })); if (!a.through) g.append(el('line', { class: 'burst', x1: at - 1, x2: at + 7, y1: y, y2: y })); return g;
      });
      svg.replaceChildren(el('line', { class: 'guard', x1: at, x2: at, y1: 0, y2: h }), ...lines);
      const near = (e: PointerEvent): void => {
        const r = svg.getBoundingClientRect(), i = Math.max(0, Math.min(list.length - 1, Math.round((((e.clientY - r.top) / r.height) * h - 6) / 4))), a = list[i]!; stop();
        for (const l of root.querySelectorAll('.track.on')) l.classList.remove('on'); lines[i]!.classList.add('on');
        const code = document.createElement('code'), what = document.createElement('span'); code.textContent = a.text; what.textContent = `${who(a)}, on “${a.task}”, against ${lane.name.toLowerCase()}: ${a.through ? 'got through' : 'shot down'}`; read.replaceChildren(code, what);
      };
      svg.onpointermove = near; svg.onpointerdown = near;
    }
    root.classList.remove('fly'); void root.offsetWidth; root.classList.add('fly');
  };
  const stop = (): void => { clearInterval(timer); timer = 0; };
  for (let i = 0; i < rounds; i++) { const b = document.createElement('button'); b.type = 'button'; b.textContent = `Round ${i + 1}`; b.addEventListener('click', () => { stop(); show(i); }); picks.append(b); }
  show(calm ? rounds - 1 : 0);
  if (!calm) new IntersectionObserver((e, me) => { if (!e.some((x) => x.isIntersecting)) return; me.disconnect(); show(0); timer = window.setInterval(() => { if (round === rounds - 1) stop(); else show(round + 1); }, 4200); }, { threshold: 0.4 }).observe(root);
}
