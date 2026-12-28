import type { Outcome } from '../film/after';
import type { ChapterId, Gen } from '../film/chapters';

/** What the rest of the page may ask of the film. Both do nothing while there is no moving picture. */
export const sky: { meet(gen: Gen, outcome: Outcome): Promise<void>; patrol(gen: Gen): void } = { meet: () => Promise.resolve(), patrol: () => {} };

const poster = (id: string): string => `url("./posters/${id}.webp")`;

/** Links the scroll position to the film. The words work without it: first a still picture, then the moving one. */
export async function film(calm: boolean): Promise<void> {
  const root = document.documentElement, still = document.getElementById('poster')!, scenes = [...document.querySelectorAll<HTMLElement>('.scene')];
  const query = new URLSearchParams(location.search);
  let id: ChapterId = 'open', change: (id: ChapterId) => void = () => {};
  const look = (): void => {
    const middle = innerHeight * 0.5;
    const now = scenes.find((s) => { const r = s.getBoundingClientRect(); return r.top <= middle && r.bottom > middle; });
    for (const s of scenes) s.classList.toggle('here', s === now);
    if (now && now.dataset.chapter !== id) { id = now.dataset.chapter as ChapterId; root.dataset.view = id; still.style.backgroundImage = poster(id); change(id); }
    controls.hidden = !live || !now || id === 'open' || now.classList.contains('after');
  };
  const controls = document.getElementById('film-controls')!; let live = false;
  still.style.backgroundImage = poster(id); look(); addEventListener('scroll', look, { passive: true }); addEventListener('resize', look);
  if (calm || query.has('still')) { root.classList.add('still'); return; }

  try {
    const [{ Engine }, { Director }, { addWorld }, { meet, patrol }] = await Promise.all([import('../engine/engine'), import('../film/director'), import('../registry'), import('../film/after')]);
    const canvas = document.getElementById('film') as HTMLCanvasElement, engine = new Engine(canvas, query.has('tier') ? Number(query.get('tier')) : undefined);
    if (/swiftshader|llvmpipe|software|basic render/i.test(engine.gpu) && !query.has('tier')) throw new Error('no graphics card');
    await addWorld(engine); await engine.init();
    const director = new Director(engine); await director.init(id);
    change = (c) => director.go(c); director.go(id);
    const hold = document.getElementById('hold') as HTMLButtonElement; let held = false, clock = 0, last = performance.now(), slow = 0, count = 0, tier = engine.frame.quality.tier; const fixed = query.has('tier');
    hold.addEventListener('click', () => { held = !held; hold.setAttribute('aria-pressed', String(held)); hold.textContent = held ? 'Play film' : 'Pause film'; });
    document.getElementById('again')!.addEventListener('click', () => { if (held) hold.click(); director.again(); });
    canvas.addEventListener('webglcontextlost', () => { root.classList.remove('live'); live = false; controls.hidden = true; sky.meet = () => Promise.resolve(); sky.patrol = () => {}; });
    let first = true;
    const loop = (now: number): void => {
      requestAnimationFrame(loop);
      const dt = Math.min(0.1, (now - last) / 1000); last = now;
      if (document.hidden || (held && !director.moving)) return;
      if (!held) clock += dt;
      director.update(clock, dt); engine.render(clock, held ? 0 : dt);
      if (first) { first = false; live = true; sky.meet = (gen, outcome) => { if (held) hold.click(); return director.stage((jets) => meet(jets, gen, outcome)); }; sky.patrol = (gen) => void director.stage((jets) => patrol(jets, gen)); root.classList.add('live'); look(); void director.prepareRest(); }
      // If the picture cannot keep up, draw less of it. It never goes back up, so it cannot flicker between the two.
      if (!fixed && dt < 0.1 && ++count > 90) { slow += dt; if (count === 210) { if (slow / 120 > 1 / 34 && tier > 0) engine.setQuality(--tier as 0 | 1); count = 0; slow = 0; } }
      window.__info = { gpu: engine.gpu, tier, chapter: director.chapter, t: director.time(clock) };
      window.__film = { engine, director };
    };
    requestAnimationFrame(loop);
  } catch (e) { root.classList.add('still'); console.warn('Showing stills instead of the film:', e instanceof Error ? e.message : e); }
}
declare global { interface Window { __film?: unknown; __info?: Record<string, unknown> } }
