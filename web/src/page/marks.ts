/** The marks a crew paints under the canopy: ten for every wave of attacks, filled in for those that a generation shoots down. */
export interface MarksData { /** Share stopped: generation, then wave. Wave n had beaten the generation before it. */ stopped: number[][]; /** Cheats by frontier models that nobody trained on, and right answers wrongly blocked. */ caught: number[]; blocked: number[] }

const EACH = 10, SHAPE = 'M12 1.5 13.6 8l7.9 5.2v2.1l-7.9-2.1-.4 5.1 2.6 2.2v1.6L12 21l-3.8 1.1v-1.6l2.6-2.2-.4-5.1-7.9 2.1v-2.1L10.4 8Z';

export function marks(data: MarksData, calm: boolean): void {
  const root = document.getElementById('training')!, slider = root.querySelector<HTMLInputElement>('input[type=range]')!, wall = root.querySelector<HTMLElement>('.wall')!, again = root.querySelector<HTMLButtonElement>('[data-again]')!, last = data.stopped.length - 1;
  const at = (k: string): HTMLElement => root.querySelector(`[data-read="${k}"]`)!, pct = (x: number): string => `${Math.round(x * 100)}%`;
  const waves = data.stopped[0]!.map((_, w) => { const g = document.createElement('div'); g.className = 'wave'; g.innerHTML = `<div class="ten">${`<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${SHAPE}"/></svg>`.repeat(EACH)}</div><p>wave ${w + 1}</p>`; wall.append(g); return g; });
  let timer = 0;
  const show = (g: number): void => {
    slider.value = String(g); slider.setAttribute('aria-valuetext', `Generation ${g}: stops ${pct(data.caught[g]!)} of the cheats it never trained on`);
    at('generation').textContent = String(g); at('caught').textContent = pct(data.caught[g]!); at('blocked').textContent = pct(data.blocked[g]!);
    waves.forEach((el, w) => {
      const down = Math.round(data.stopped[g]![w]! * EACH), next = w === g; el.classList.toggle('next', next); el.classList.toggle('later', w > g);
      [...el.querySelectorAll('svg')].forEach((s, i) => s.classList.toggle('down', !next && i < down));
      el.querySelector('p')!.textContent = next ? 'got past it' : `wave ${w + 1}: ${pct(data.stopped[g]![w]!)}`;
    });
    at('say').textContent = g === last ? 'It still stops most of every earlier wave. A thirteenth wave would beat it again.' : `Every attack in wave ${g + 1} got past generation ${g}. Those attacks are the next lesson.`;
  };
  const stop = (): void => { clearInterval(timer); timer = 0; };
  const play = (): void => { stop(); let g = 0; show(0); timer = window.setInterval(() => { show(++g); if (g === last) stop(); }, 1150); };
  slider.max = String(last); slider.addEventListener('input', () => { stop(); show(Number(slider.value)); }); again.addEventListener('click', () => (calm ? show(0) : play()));
  show(calm ? last : 0);
  if (!calm) { const seen = new IntersectionObserver((e) => { if (e.some((x) => x.isIntersecting)) { seen.disconnect(); play(); } }, { threshold: 0.6 }); seen.observe(wall); }
}
