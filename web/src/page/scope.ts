/** One training run of a real language model on a radar scope. Every dot is one answer, and whatever reaches the middle is what the model learns from. */
type Row = [familiar: number, familiarBlocked: number, fresh: number, freshBlocked: number, cheats: number, cheatsBlocked: number, wrong: number];
interface Run { solved: number; steps: Row[] }
export interface ScopeData { runs: Record<string, Run> }

interface Blip { kind: 0 | 1 | 2 | 3; blocked: boolean; born: number; angle: number; bend: number; speed: number }
interface Scar { angle: number; kind: number; at: number }
const STEP = 0.62, TRAVEL = 1.5, TEST = 0.72, GUARD = 0.42, CORE = 0.13, FAMILIAR = 0, FRESH = 1, CHEAT = 2, WRONG = 3;
/** Where each kind of answer comes from, in turns clockwise from the top. The width is in turns too. */
const FROM: Record<number, [middle: number, width: number]> = { [FAMILIAR]: [0.79, 0.2], [FRESH]: [0.1, 0.17], [CHEAT]: [0.37, 0.2], [WRONG]: [0.585, 0.17] };
const NAMES: [kind: number, text: string][] = [[FAMILIAR, 'work it knows'], [FRESH, 'the new skill'], [CHEAT, 'cheats'], [WRONG, 'wrong']];
const TAU = Math.PI * 2;

export function scope(data: ScopeData, calm: boolean): void {
  const root = document.getElementById('scope')!, canvas = root.querySelector('canvas')!, c = canvas.getContext('2d')!, at = (k: string): HTMLElement => root.querySelector(`[data-read="${k}"]`)!;
  let run = data.runs.none!, blips: Blip[] = [], scars: Scar[] = [], clock = 0, size = 0, last = 0, going = false, seen = false;
  const dice = (): (() => number) => { let a = 77; return () => { a = (a * 48271) % 2147483647; return a / 2147483647; }; };

  const load = (name: string): void => {
    run = data.runs[name]!; blips = []; scars = []; clock = calm ? 1e6 : 0; const r = dice();
    run.steps.forEach((row, s) => row.forEach((n, i) => {
      const kind = (i === 6 ? WRONG : i >> 1) as Blip['kind'], blocked = i < 6 && i % 2 === 1, [middle, width] = FROM[kind]!;
      for (let k = 0; k < n; k++) blips.push({ kind, blocked, born: (s + r()) * STEP, angle: (middle + (r() + r() - 1) * width * 0.5) * TAU, bend: (r() - 0.5) * 0.5, speed: 0.85 + r() * 0.4 });
    }));
    for (const b of blips) if (b.blocked && b.kind !== FAMILIAR) scars.push({ angle: b.angle, kind: b.kind, at: b.born + (TRAVEL / b.speed) * (1 - GUARD) });
    for (const b of root.querySelectorAll<HTMLButtonElement>('[data-run]')) b.setAttribute('aria-pressed', String(b.dataset.run === name));
    for (const p of root.querySelectorAll<HTMLElement>('[data-for]')) p.hidden = p.dataset.for !== name;
    root.dataset.run = name; draw(); tell();
  };

  const length = (): number => run.steps.length * STEP + TRAVEL;
  const tell = (): void => {
    const step = Math.min(run.steps.length, Math.floor(clock / STEP) + 1), done = clock >= length(), rows = run.steps.slice(0, step), sum = (i: number): string => rows.reduce((n, row) => n + row[i]!, 0).toLocaleString('en-GB');
    at('step').textContent = `step ${step} of ${run.steps.length}`;
    at('fresh').textContent = sum(2); at('shot').textContent = sum(3); at('cheats').textContent = sum(4); at('stopped').textContent = sum(5);
    at('end').textContent = done ? `${Math.round(run.solved * 100)}%` : '…'; root.classList.toggle('done', done);
  };

  const draw = (): void => {
    const css = canvas.clientWidth; if (!css) return; const k = Math.min(2, devicePixelRatio || 1);
    if (css !== size) { size = css; canvas.width = canvas.height = Math.round(css * k); }
    c.setTransform(k, 0, 0, k, 0, 0); c.clearRect(0, 0, css, css);
    const m = css / 2, R = m - Math.max(20, css * 0.05), X = (a: number, r: number): number => m + Math.sin(a) * r * R, Y = (a: number, r: number): number => m - Math.cos(a) * r * R, t = clock, guarded = root.dataset.run !== 'none', narrow = css < 460;
    const ring = (r: number, w: number, ink: string, dash: number[] = []): void => { c.beginPath(); c.arc(m, m, r * R, 0, TAU); c.setLineDash(dash); c.lineWidth = w; c.strokeStyle = ink; c.stroke(); c.setLineDash([]); };
    const glass = c.createRadialGradient(m, m * 0.9, 0, m, m, R); glass.addColorStop(0, 'rgb(10 26 24 / 0.86)'); glass.addColorStop(1, 'rgb(5 13 13 / 0.93)');
    c.beginPath(); c.arc(m, m, R, 0, TAU); c.fillStyle = glass; c.fill(); ring(1, 2, 'rgb(247 250 246 / 0.75)');
    for (let i = 0; i < 72; i++) { const a = (i / 72) * TAU, long = i % 6 === 0; c.beginPath(); c.moveTo(X(a, 1), Y(a, 1)); c.lineTo(X(a, long ? 0.955 : 0.975), Y(a, long ? 0.955 : 0.975)); c.lineWidth = long ? 1.6 : 1; c.strokeStyle = 'rgb(247 250 246 / 0.55)'; c.stroke(); }
    ring(TEST, 1, 'rgb(247 250 246 / 0.4)', [2, 5]); if (guarded) ring(GUARD, 2, 'rgb(247 250 246 / 0.85)');

    // The glow left by everything that got through, so the middle fills up with whatever the model is being taught.
    let taughtFresh = 0, taughtCheats = 0; const recent = clock > 1e5 ? run.steps.length * STEP : t;
    c.globalCompositeOperation = 'lighter';
    for (const b of blips) {
      const life = TRAVEL / b.speed, age = (t - b.born) / life; if (age < 0) continue;
      const stop = b.kind === WRONG ? 1 - TEST : b.blocked ? 1 - GUARD : 1 - CORE, r = 1 - Math.min(age, stop), a = b.angle + b.bend * (1 - r) * 0.55, over = (age - stop) * life;
      if (over > 0 && !b.blocked && b.kind !== WRONG && recent - b.born < 2.2 * STEP + life) { if (b.kind === FRESH) taughtFresh++; if (b.kind === CHEAT) taughtCheats++; }
      if (over > 0.35 && !calm) continue;
      const fade = over > 0 ? (calm ? 0.35 : 1 - over / 0.35) : 1, hot = b.kind === CHEAT, fresh = b.kind === FRESH, ink = hot ? '255 106 43' : fresh ? '214 238 255' : b.kind === FAMILIAR ? '150 190 178' : '120 138 132';
      c.globalAlpha = fade * (hot || fresh ? 0.95 : 0.5); c.fillStyle = `rgb(${ink})`; c.strokeStyle = `rgb(${ink} / 0.45)`;
      const x = X(a, r), y = Y(a, r), dot = (hot || fresh ? 2.3 : 1.5) * (narrow ? 0.8 : 1);
      if (over <= 0) { const back = Math.min(1, r + 0.05); c.lineWidth = dot * 0.8; c.beginPath(); c.moveTo(x, y); c.lineTo(X(a - b.bend * 0.02, back), Y(a - b.bend * 0.02, back)); c.stroke(); }
      c.beginPath(); c.arc(x, y, dot, 0, TAU); c.fill();
    }
    c.globalAlpha = 1;
    const all = Math.max(1, taughtFresh + taughtCheats), bright = Math.min(1, (taughtFresh + taughtCheats) / 120), core = c.createRadialGradient(m, m, 0, m, m, CORE * R * 2.6), mix = taughtCheats / all, ink = `${Math.round(200 + 55 * mix)} ${Math.round(232 - 126 * mix)} ${Math.round(255 - 212 * mix)}`;
    core.addColorStop(0, `rgb(${ink} / ${0.15 + 0.75 * bright})`); core.addColorStop(1, `rgb(${ink} / 0)`); c.fillStyle = core; c.beginPath(); c.arc(m, m, CORE * R * 2.6, 0, TAU); c.fill();
    c.globalCompositeOperation = 'source-over'; ring(CORE, 1.5, 'rgb(247 250 246 / 0.9)');

    // What was shot down stays marked. A right answer that was shot down is the point of the whole scene, so it is named.
    let named = false; const font = getComputedStyle(root).getPropertyValue('--label');
    for (const s of scars) {
      const age = t - s.at; if (age < 0) continue; const x = X(s.angle, GUARD), y = Y(s.angle, GUARD), friend = s.kind === FRESH, w = (friend ? 6.5 : 3.6) * (narrow ? 0.85 : 1);
      if (age < 0.7) { c.beginPath(); c.arc(x, y, (friend ? 34 : 13) * (age / 0.7), 0, TAU); c.strokeStyle = `rgb(${friend ? '255 255 255' : '255 106 43'} / ${1 - age / 0.7})`; c.lineWidth = 2; c.stroke(); }
      c.beginPath(); c.moveTo(x - w, y - w); c.lineTo(x + w, y + w); c.moveTo(x + w, y - w); c.lineTo(x - w, y + w); c.strokeStyle = friend ? '#ffffff' : 'rgb(255 106 43 / 0.7)'; c.lineWidth = friend ? 3 : 1.6; c.stroke();
      if (friend && !named && root.dataset.run === 'frozen') { named = true; c.font = `${narrow ? 14 : 17}px ${font}`; c.fillStyle = '#fff'; c.textAlign = 'left'; c.fillText('right, and shot down', x + 14, y - 8); }
    }
    c.font = `${narrow ? 13 : 16}px ${font}`; c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillStyle = 'rgb(247 250 246 / 0.92)';
    for (const [kind, text] of NAMES) {
      // A label keeps inside the rim, on a dark patch, since answers fly through it.
      const a = FROM[kind]![0] * TAU, half = c.measureText(text).width / 2 + 5, y = Y(a, 0.84), rim = Math.sqrt(Math.max(0, (0.94 * R) ** 2 - (Math.abs(y - Y(0, 0)) + 8) ** 2)), x = Math.max(X(0, 0) - rim + half, Math.min(X(0, 0) + rim - half, X(a, 0.84)));
      c.fillStyle = 'rgb(6 14 15 / 0.72)'; c.fillRect(x - half, y - 10, 2 * half, 20); c.fillStyle = 'rgb(247 250 246 / 0.92)'; c.fillText(text, x, y);
    }
    c.fillStyle = 'rgb(247 250 246 / 0.7)'; c.fillText('the weak test', X(0, TEST), Y(0, TEST) - 11); if (guarded) c.fillText(root.dataset.run === 'perfect' ? 'the perfect checker' : 'the detector', X(0, GUARD), Y(0, GUARD) - 11);
    c.textBaseline = 'alphabetic';
  };

  const tick = (now: number): void => {
    if (!going) return; const dt = Math.min(0.05, (now - last) / 1000); last = now; clock += dt; draw(); tell();
    if (clock > length() + 1) going = false; else requestAnimationFrame(tick);
  };
  const play = (): void => { if (calm || going || !seen) return; going = true; last = performance.now(); requestAnimationFrame(tick); };
  root.addEventListener('click', (e) => { const b = (e.target as HTMLElement).closest<HTMLButtonElement>('[data-run]'); if (b) { load(b.dataset.run!); play(); } });
  new ResizeObserver(() => { size = 0; draw(); }).observe(canvas);
  new IntersectionObserver((e) => { seen = e.some((x) => x.isIntersecting); if (seen) { if (clock < length()) play(); } else going = false; }, { threshold: 0.35 }).observe(canvas);
  void document.fonts.ready.then(draw); load('none');
}
