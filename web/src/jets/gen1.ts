import type { Engine } from '../engine/engine';
import { curve, heightAt, mix, oval, smooth, steps, Wing, type P2, type Rib, type V3 } from './geo';
import { Canopy, Kit, type Jet } from './kit';
import { blade, cockpit, crew, deck, lamp, leg, pipe, use } from './parts';
import { Sheet } from './sheet';

/** About 1950: polished aluminium, a hole for a nose, swept wings, guns. */
export async function gen1(engine: Engine): Promise<Jet> {
  const k = new Kit(engine, 1, 5.7), { skin, parts } = k, S0 = 0, S1 = 10.4, L = 11.3;
  const w = curve([[0, 0.395], [0.7, 0.505], [1.8, 0.6], [3.2, 0.665], [5, 0.7], [6.6, 0.68], [8.2, 0.565], [9.5, 0.43], [S1, 0.355]], 0.9);
  const top = curve([[0, 0.35], [0.7, 0.49], [1.8, 0.61], [2.8, 0.68], [4, 0.79], [5.2, 0.83], [6.6, 0.77], [8.2, 0.64], [9.5, 0.5], [S1, 0.42]], 0.9);
  const bot = curve([[0, -0.44], [0.7, -0.57], [1.8, -0.68], [3.2, -0.76], [5, -0.79], [6.6, -0.71], [8.2, -0.52], [9.5, -0.36], [S1, -0.29]], 0.9);
  const full = curve([[0, 2.05], [2, 2.25], [5, 2.45], [8, 2.2], [S1, 2]], 0.8), body = (s: number, n = 56): P2[] => oval(w(s), top(s), (top(s) + bot(s)) / 2, bot(s), full(s) - 0.12, full(s) + 0.12, n);
  const under = (s: number, x: number): number => heightAt(body(s, 40), x, false), over = (s: number, x: number): number => heightAt(body(s, 40), x, true);

  // Low swept wing.
  const wr: Rib = { x: 0.5, y: -0.43, s: 3.55, c: 3.05, t: 0.112 }, wt: Rib = { x: 5.6, y: -0.2, s: 7.35, c: 1.5, t: 0.092 }, wing = new Wing([wr, { x: 2.6, y: mix(-0.43, -0.2, 2.1 / 5.1), s: mix(3.55, 7.35, 2.1 / 5.1), c: 2.36, t: 0.104 }, ...Wing.tip(wr, wt, 0.42)], 'round', { fillet: 0.3, under: 0.25, camber: 0.008 });
  const fr: Rib = { x: 0, y: 0.62, s: 7.75, c: 2.55, t: 0.1 }, ft: Rib = { x: 0, y: 2.95, s: 9.75, c: 1.18, t: 0.09 }, fin = new Wing([{ x: 0, y: 0.25, s: 6.2, c: 3.9, t: 0.05 }, fr, ...Wing.tip(fr, ft, 0.3)], 'round', { fillet: 0.12 });
  const tr: Rib = { x: 0.03, y: 1.38, s: 8.8, c: 1.42, t: 0.09 }, tt: Rib = { x: 2.15, y: 1.5, s: 10.42, c: 0.72, t: 0.085 }, tail = new Wing([tr, ...Wing.tip(tr, tt, 0.22)], 'round', { fillet: 0.08 });
  const canopy = new Canopy(2.28, 5.0, curve([[2.28, 0.66], [2.62, 0.95], [3.0, 1.2], [3.45, 1.335], [3.95, 1.3], [4.5, 1.08], [5.0, 0.82]], 0.35), curve([[2.28, 0.2], [2.6, 0.335], [3.1, 0.415], [3.7, 0.42], [4.4, 0.33], [5.0, 0.13]], 0.35), over);

  k.both(() => {
    k.intake((s) => body(s), S0, [...steps(0.06, 2, 20), ...steps(2.1, S1, 78)], { t: 0.026, depth: 2.3, rake: (_, y) => -0.14 * y - 0.02, reach: 1.6 });
    // Exhaust rim.
    skin.loft([S1, S1 + 0.02, S1 + 0.012, S1 - 0.05, S1 - 0.35], (s) => { const p = body(S1); const i = [S1, S1 + 0.02, S1 + 0.012, S1 - 0.05, S1 - 0.35].indexOf(s); const d = [0, 0.012, 0.028, 0.034, 0.04][i]!; return p.map((q): P2 => { const l = Math.hypot(q[0], q[1] - 0.065) || 1; return [q[0] - (q[0] / l) * d, q[1] - ((q[1] - 0.065) / l) * d]; }); });
    skin.data = [1, 0, 0];
    wing.build(skin, 1, [k.flap(wing, 0.5, 2.55, 0.77, (p) => 0.55 * smooth(0.3, 1, p.gear)), k.flap(wing, 2.62, 4.62, 0.77, (p, q) => -0.32 * p.roll * q)], { span: 34, chord: 20 });
    tail.build(skin, 1, [k.flap(tail, 0.14, 1.98, 0.7, (p) => -0.42 * p.pitch)], { span: 18, chord: 14 });
    // Wing fence.
    skin.data = [1, 0, 0]; { const d = 2.5, a = [0.02, 0.1, 0.25, 0.42, 0.6].map((c) => wing.at(d, Math.sqrt(c))), t = a.map((p, i): V3 => [p[0], p[1] + [0.012, 0.06, 0.075, 0.07, 0.015][i]!, p[2]]); skin.plate([...a.map((p): V3 => [p[0], p[1] - 0.02, p[2]]), ...t.reverse()], [1, 0, 0], 0.008); }
  });
  skin.data = [2, 0, 0]; fin.build(skin, 2, [k.flap(fin, 0.98, 2.42, 0.7, (p) => 0.42 * p.yaw, false)], { span: 28, chord: 16 });
  // Bullet where fin and tailplane cross.
  skin.data = [0, 0, 0]; skin.lathe(0, 1.38, steps(8.55, 10.5, 24).map((s): P2 => { const t = (s - 8.55) / 1.95; return [s, 0.002 + 0.115 * Math.sin(Math.PI * t ** 0.7) ** 0.8]; }), 24);

  canopy.glass(k); const eye: V3 = [0, 1.02, 3.5];
  k.both(() => {
    use(parts, '#9a9c9b', 0.4, 0.75); const n = 9, ring = (s: number, lean: number): P2[] => Array.from({ length: n + 1 }, (_, i): P2 => [s - lean * (i / n), i / n]);
    canopy.strap(parts, ring(2.98, 0.12), 0.05); canopy.strap(parts, ring(4.62, -0.05), 0.035); canopy.strap(parts, [[2.9, 0.36], [2.62, 0.4], [2.34, 0.5]], 0.032);
    canopy.strap(parts, steps(2.3, 4.97, 24).map((s): P2 => [s, 0.985]), 0.06, 0.012);
  });
  cockpit(parts, eye, { w: 0.36, front: 1.0, aft: 0.75, floor: 0.02, sill: 0.62, nose: 0.5, sight: true, color: '#4a5148' }); crew(parts, eye, { helmet: '#c9bfa6', suit: '#4d4f36', visor: '#15120d' });
  deck(parts, canopy, over, 2.3, 2.55); deck(parts, canopy, over, 4.22, 4.95); use(parts, '#3c3f40', 0.7); parts.block([[-0.3, 0.6, 3.95], [0.3, 0.6, 3.95], [0.14, 0.72, 4.75], [-0.14, 0.72, 4.75], [-0.28, 0.86, 3.98], [0.28, 0.86, 3.98], [0.1, 0.86, 4.7], [-0.1, 0.86, 4.7]]);

  // Intake splitter, jet pipe, guns, aerials.
  use(parts, '#a9aba8', 0.45, 0.3); parts.box([-0.012, -0.36, 0.42], [0.012, 0.28, 2.2]); parts.lathe(0, -0.03, [[0.36, 0.002], [0.42, 0.012], [0.42, 0.012]], 8);
  pipe(parts, 0, 0.065, S1 - 0.02, 0.33, 1.7);
  k.both(() => {
    for (const [y, s] of [[0.13, 1.2], [-0.07, 1.12], [-0.27, 1.2]] as const) { const p = body(s, 60), x = p.reduce((a, q) => (Math.abs(q[1] - y) < Math.abs(a[1] - y) ? q : a))[0]; use(parts, '#0b0b0c', 0.7, 0.3); parts.tube([[x - 0.02, y, s + 0.3], [x + 0.002, y, s - 0.04]], 0.026, 12, false); use(parts, '#26282a', 0.35, 0.9); parts.tube([[x - 0.02, y, s + 0.3], [x + 0.0, y, s - 0.08]], 0.014, 10); }
    use(parts, '#d8d9d6', 0.35, 0.6); const g = wing.at(4.9, 0.0); parts.tube([[g[0], g[1] - 0.005, g[2] + 0.02], [g[0], g[1] - 0.02, g[2] - 0.75]], (t) => 0.016 - 0.008 * t, 8);
    lamp(parts, '#1fae5a', 3); const tp = wing.at(wing.span - 0.02, 0.32); parts.ball([tp[0] + 0.01, tp[1], tp[2]], [0.03, 0.025, 0.07], 10);
  });
  use(parts, '#2a2c2d', 0.6); blade(parts, [0, 0.8, 5.5], 0.26, 0.2); blade(parts, [0, -0.77, 4.7], 0.2, 0.16, [0, -1, 0]);

  // Undercarriage.
  const ground = -1.72, nose = k.swing([0, -0.35, 2.15], [1, 0, 0], -1.75, false), main = k.swing([1.62, -0.42, 6.05], [0, 0, 1], -1.5, true);
  k.both(() => {
    k.bay(0, 0.19, 1.35, 2.35, under, 0.62, [{ x0: 0, x1: 0.19, edge: 1, open: 1.6 }]);
    k.bay(0.62, 1.72, 5.72, 6.42, (s, x) => { const d = Math.max(0, x - 0.5), c = (s - wing.rib(d).s) / wing.rib(d).c; return wing.at(d, -Math.sqrt(Math.min(0.99, Math.max(0.01, c))))[1]; }, 0.13, [{ x0: 0.62, x1: 1.2, edge: -1, open: 1.45 }]);
    parts.bone = main; leg(parts, [1.62, -0.42, 6.05], [1.56, ground + 0.33, 6.08], { R: 0.33, w: 0.2, r: 0.055, side: -0.2, brace: [1.0, -0.5, 6.05] });
    skin.bone = main; skin.data = [3, 0, 0]; skin.plate([[1.71, -0.5, 5.86], [1.69, -1.12, 5.86], [1.69, -1.12, 6.28], [1.71, -0.5, 6.28]], [1, 0, 0], 0.014); skin.bone = 0; parts.bone = 0;
  });
  parts.bone = nose; leg(parts, [0, -0.35, 2.15], [0, ground + 0.27, 2.02], { R: 0.27, w: 0.16, r: 0.045, fork: true, brace: [0, -0.42, 1.55], lamp: true }); parts.bone = 0;

  return k.finish({
    sheet: paint(engine, wing, fin, body, L), length: L, nozzles: [[0, 0.065, S1]], rails: [], tip: [5.6, -0.2, 8.6], ground, glass: { tint: '#0c1210', amount: 0.05, f0: '#4d5250' }, pit: [3.55, 1.05, 0.33, 0.3], cook: (x) => x * 0.8,
    style: { metal: ['#c9cccd', '#e6e7e6', '#a9adb0'], metalRough: [0.2, 0.4], paintRough: [0.45, 0.62], wear: 0.55, grime: 0.42, oil: 0.5, wavy: 1, joint: 0.85, panelTone: 0.6, heat: { x: 0, y: 0.065, r: 0.75, a: 8.6, b: 10.6 } },
  });
}

function paint(engine: Engine, wing: Wing, fin: Wing, body: (s: number) => P2[], L: number): Sheet {
  const z = new Sheet(engine.frame.quality.tier === 0 ? 1024 : 2048, L, 5.75, 0.95, 1.85, 2.9, 11, '#c9ccce', 0), r = z.rnd;
  const frames = [0.62, 1.05, 1.55, 2.28, 2.95, 3.6, 4.3, 4.95, 5.6, 6.3, 6.95, 7.5, 8.05, 8.62, 9.2, 9.75], long = [0.42, 0.12, -0.18, -0.46];
  // fuselage, side
  for (let i = 0; i < frames.length; i++) {
    const a = frames[i]!, b = frames[i + 1] ?? 10.3; z.line('side', [[a, 1], [a, -1]], { rivets: 0.038 });
    for (let j = 0; j <= long.length; j++) { const t0 = j ? long[j - 1]! : 1, t1 = long[j] ?? -1, k = 1 - 0.32 * smooth(7, 10.3, a); if (r() > 0.25) z.tint('side', [[a, t0 * k], [b, t0 * k], [b, t1 * k], [a, t1 * k]]); if (j < long.length && r() > 0.12) z.line('side', [[a, t1 * k], [b, t1 * k]], { rivets: 0.038 }); }
    for (const c of ['top', 'bottom'] as const) { const x = 0.75; z.line(c, [[a, 0], [a, x]], { rivets: 0.038 }); z.tint(c, [[a, 0], [b, 0], [b, 0.3], [a, 0.3]]); z.tint(c, [[a, 0.3], [b, 0.3], [b, x], [a, x]]); if (i % 2 || c === 'bottom') z.line(c, [[a, 0.3], [b, 0.3]], { rivets: 0.038 }); }
  }
  z.line('side', [[7.5, 1], [7.5, -1]]); z.line('side', [[7.512, 1], [7.512, -1]]);
  z.hatch('side', 1.72, 0.02, 0.95, 0.34, { rivets: 0.06, tint: 0.75 }); z.hatch('side', 1.72, -0.36, 0.95, 0.24, { rivets: 0.06, tint: 0.2 }); z.hatch('side', 8.05, -0.02, 1.0, 0.42, { round: 0.06, tint: 0.85 }); z.hatch('side', 5.9, 0.2, 0.36, 0.26); z.hatch('side', 4.6, -0.3, 0.24, 0.34, { round: 0.1 }); z.hatch('side', 6.6, -0.02, 0.2, 0.16); z.hatch('side', 3.35, 0.05, 0.42, 0.26, { round: 0.05 }); z.vent('side', 7.0, 0.36, 0.26, 0.1, 6); z.vent('side', 5.25, -0.42, 0.2, 0.1, 5);
  // gun gas
  for (const y of [0.13, -0.07, -0.27]) { z.paint('side', Array.from({ length: 16 }, (_, i): P2 => [1.2 + Math.cos(i * 0.4) * 0.16, y + Math.sin(i * 0.4) * 0.045]), '#26282a', 0.35); z.streak('side', 1.15, y, 1.8, 0.2, 0.85); z.streak('side', 1.2, y, 0.8, 0.12, 0.9); }
  // wings
  const at = (d: number, c: number): P2 => { const q = wing.rib(d); return [q.s + c * q.c, q.x]; }, W = wing.span;
  for (const c of ['top', 'bottom'] as const) {
    const spars = c === 'top' ? [0.045, 0.16, 0.36, 0.56, 0.765] : [0.045, 0.2, 0.4, 0.6, 0.765], ribs = [0.1, 0.52, 1.05, 1.55, 2.05, 2.55, 3.05, 3.6, 4.1, 4.62, W - 0.25];
    for (const p of spars) z.line(c, ribs.map((d) => at(d, p)), { rivets: 0.036 });
    ribs.forEach((d, i) => { z.line(c, [at(d, 0.0), at(d, 0.765)], { rivets: 0.036 }); const e = ribs[i + 1]; if (e) for (let j = 0; j < spars.length - 1; j++) if (r() > 0.2) z.tint(c, [at(d, spars[j]!), at(e, spars[j]!), at(e, spars[j + 1]!), at(d, spars[j + 1]!)]); if (e) for (let j = 1; j < 4; j++) { const m = mix(d, e, j / 4); z.rivets(c, [at(m, 0.06), at(m, 0.75)], 0.045); } });
    for (const [d, p] of [[1.3, 0.3], [2.3, 0.48], [3.3, 0.3], [4.35, 0.5], [0.8, 0.62]] as const) { const [s, t] = at(d, p); z.hatch(c, s, t, 0.22, 0.16, { round: 0.05 }); }
    z.streaks(c, 60, [5.2, 9], [0.9, 5.2], [0.3, 1.4], [0.05, 0.28]); z.mark(c, ...at(1.7, 0.66), 0.3, 3, '#2b2d2e'); z.mark(c, ...at(3.9, 0.66), 0.22, 2, '#7d1f17');
    z.stroke(c, [at(0.75, 0.24), at(0.75, 0.74)], '#33363a', 0.018); z.stroke(c, [at(0.75, 0.74), at(2.4, 0.74)], '#33363a', 0.018);
    // tailplane
    const T = (d: number, p: number): P2 => [mix(8.8, 10.42, d / 2.12) + p * mix(1.42, 0.72, d / 2.12), d + 0.03]; for (const p of [0.07, 0.4, 0.7]) z.line(c, [T(0.1, p), T(2, p)], { rivets: 0.036 }); for (const d of [0.14, 0.7, 1.3, 1.98]) z.line(c, [T(d, 0), T(d, 0.7)], { rivets: 0.036 });
  }
  // fin
  const F = (d: number, c: number): P2 => { const q = fin.rib(d); return [q.s + c * q.c, d]; }, ds = [0.42, 0.98, 1.4, 1.9, 2.42]; for (const c of [0.08, 0.34, 0.7]) z.line('fin', ds.map((d) => F(d, c)), { rivets: 0.036 }); ds.forEach((d, i) => { z.line('fin', [F(d, 0), F(d, i === 0 ? 1 : 0.7)], { rivets: 0.036 }); const e = ds[i + 1]; if (e) for (const [a, b] of [[0.08, 0.34], [0.34, 0.7], [0.7, 1]] as const) z.tint('fin', [F(d, a), F(e, a), F(e, b), F(d, b)]); });
  const cap: P2[] = [F(2.42, 0), F(2.42, 1), F(2.95, 1), F(2.95, 0)]; z.paint('fin', cap, '#7e1d16'); z.line('fin', [F(2.42, 0), F(2.42, 1)]);
  // anti-glare panel in front of the windscreen, red nose ring, walkway notes
  for (const c of ['top', 'side'] as const) z.paint(c, c === 'top' ? [[0.42, 0], [0.42, 0.24], [2.3, 0.27], [2.9, 0.42], [2.9, 0]] : [[0.42, 0.44], [2.2, 0.55], [2.9, 0.58], [2.9, 1], [0.42, 1]], '#23261f');
  for (const c of ['top', 'bottom', 'side'] as const) { z.paint(c, [[-0.1, -1.2], [0.17, -1.2], [0.17, 1.2], [-0.1, 1.2]], '#7e1d16'); z.line(c, [[0.3, -1.2], [0.3, 1.2]], { rivets: 0.036 }); }
  z.stroke('side', [[7.3, 0.9], [7.3, -0.9]], '#7e1d16', 0.05); for (const [s, t, w, n, c] of [[3.0, 0.25, 0.3, 4, '#26282a'], [2.55, -0.2, 0.2, 2, '#7d1f17'], [4.9, 0.1, 0.26, 3, '#26282a'], [8.5, 0.3, 0.2, 2, '#26282a'], [6.1, -0.3, 0.3, 2, '#7d1f17'], [1.5, 0.27, 0.35, 1, '#26282a']] as const) z.mark('side', s, t, w, n, c, 0.011);
  z.streaks('side', 70, [1, 9.5], [-0.6, 0.6], [0.3, 1.6], [0.04, 0.3]); z.streaks('bottom', 60, [2.5, 9], [0, 0.6], [0.6, 3], [0.1, 0.5], [0.02, 0.1]); void body;
  return z;
}
