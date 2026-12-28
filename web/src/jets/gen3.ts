import type { Engine } from '../engine/engine';
import { curve, heightAt, mix, oval, smooth, steps, Wing, type P2, type Rib, type V3 } from './geo';
import { ring } from './gen4';
import { capRoot } from './gen5';
import { Canopy, Kit, type Jet } from './kit';
import { blade, cockpit, crew, deck, lamp, leg, missile, nozzle, pod, pylon, use } from './parts';
import { Sheet } from './sheet';

/** About 1970: two big engines, two big mouths, camouflage and soot. */
export async function gen3(engine: Engine): Promise<Jet> {
  const k = new Kit(engine, 3, 9.6), { skin, parts } = k, L = 17.7, END = 17.3;
  const w = curve([[0, 0.012], [0.12, 0.055], [0.5, 0.165], [1.3, 0.335], [2.5, 0.5], [4, 0.6], [6, 0.7], [9, 0.8], [11.8, 0.78], [13.6, 0.56], [15.6, 0.32], [END, 0.07]], 0.5), top = curve([[0, -0.248], [0.12, -0.205], [0.5, -0.1], [1.3, 0.09], [2.5, 0.31], [4, 0.6], [5.2, 0.82], [6.4, 0.96], [8, 1.03], [11, 1.0], [13, 0.9], [15, 0.76], [END, 0.56]], 0.5), bot = curve([[0, -0.272], [0.12, -0.315], [0.5, -0.42], [1.3, -0.59], [2.5, -0.75], [4, -0.85], [6, -0.91], [9, -0.93], [11.6, -0.82], [13, -0.36], [14.4, 0.05], [15.8, 0.3], [END, 0.44]], 0.5);
  const n = curve([[0, 2], [3, 2.15], [6, 2.7], [11, 2.7], [14, 2.2], [END, 2]], 0.6), body = (s: number, m = 52): P2[] => oval(w(s), top(s), (top(s) + bot(s)) / 2, bot(s), n(s), n(s), m), over = (s: number, x: number): number => heightAt(body(s, 40), x, true);
  // Intake trunks: tall boxes at the front, round at the nozzles.
  const X0 = curve([[5.1, 0.84], [6.4, 0.62], [8, 0.4], [12, 0.14], [13.75, 0.085]], 0.5), X1 = curve([[5.1, 1.44], [6.4, 1.53], [8.5, 1.58], [11, 1.5], [12.6, 1.3], [13.75, 1.175]], 0.6), Y1 = curve([[5.1, 0.58], [6.4, 0.7], [8.5, 0.76], [11, 0.66], [12.6, 0.42], [13.75, 0.265]], 0.6), Y0 = curve([[5.1, -0.66], [6.4, -0.78], [8.5, -0.9], [11, -0.94], [12.6, -0.88], [13.75, -0.825]], 0.6), box = curve([[5.1, 8], [7, 5.5], [9.5, 3.6], [12, 2.6], [13.75, 2]], 0.5);
  const trunk = (s: number): P2[] => ring((X0(s) + X1(s)) / 2, (Y0(s) + Y1(s)) / 2, (X1(s) - X0(s)) / 2, (Y1(s) - Y0(s)) / 2, box(s)), belly = (s: number, x: number): number => { const c = (X0(s) + X1(s)) / 2, h = (X1(s) - X0(s)) / 2, q = Math.min(0.985, Math.abs(x - c) / h), e = box(s); return (Y0(s) + Y1(s)) / 2 - ((Y1(s) - Y0(s)) / 2) * (1 - q ** e) ** (1 / e); };
  const NX = 0.63, NY = -0.28;

  const wr: Rib = { x: 1.2, y: 0.6, s: 6.3, c: 5.3, t: 0.062 }, saw: Rib = { x: 3.42, y: 0.52, s: 8.62, c: 3.35, t: 0.056 }, out: Rib = { x: 3.45, y: 0.519, s: 8.36, c: 3.6, t: 0.052 }, wt: Rib = { x: 5.65, y: 0.44, s: 10.62, c: 1.72, t: 0.05 }, wing = new Wing([wr, saw, out, ...Wing.tip(out, wt, 0.3)], 'thin', { fillet: 0.26, under: 0.6, camber: 0.006 });
  const fin = new Wing([{ x: 0, y: 0.6, s: 9.6, c: 6.6, t: 0.028 }, { x: 0, y: 1.05, s: 11.5, c: 4.75, t: 0.045 }, { x: 0, y: 2.85, s: 14.05, c: 2.35, t: 0.042 }, { x: 0, y: 3.05, s: 14.5, c: 1.8, t: 0.042 }], 'thin', { fillet: 0.14 });
  const tail = new Wing([{ x: 0.36, y: 0.42, s: 13.95, c: 2.65, t: 0.05 }, { x: 2.72, y: -0.62, s: 16.05, c: 1.3, t: 0.042 }, { x: 2.86, y: -0.68, s: 16.35, c: 0.9, t: 0.042 }], 'thin', {});
  const canopy = new Canopy(2.6, 6.2, curve([[2.6, 0.34], [3.0, 0.68], [3.5, 1.03], [4.05, 1.27], [4.7, 1.31], [5.3, 1.2], [6.2, 0.98]], 0.35), curve([[2.6, 0.12], [2.95, 0.3], [3.5, 0.41], [4.2, 0.45], [5.0, 0.42], [5.7, 0.32], [6.2, 0.16]], 0.35), over, 2.25);

  k.both(() => {
    skin.data = [0, 0, 0]; skin.loft([...steps(0.002, 0.5, 12, 0.8), ...steps(0.58, END, 96), END + 0.02], (s) => (s > END ? body(END).map((p): P2 => [p[0] * 0.2, 0.5 + (p[1] - 0.5) * 0.2]) : body(s)));
    k.intake(trunk, 5.1, steps(5.2, 13.75, 56), { t: 0.016, depth: 3.4, rake: (_, y) => (0.58 - y) * 0.3, reach: 1.8, closed: true, tone: '#c6c8c2', front: '#4c5140', end: (p, t) => { const a = Math.atan2(p[0] - 1.14, p[1] + 0.04), q = smooth(0.1, 1, t); return [mix(p[0] - 0.2 * t, 0.86 + Math.sin(a) * 0.48, q), mix(p[1], -0.1 + Math.cos(a) * 0.48, q)]; } });
    // Splitter plate standing off the fuselage.
    skin.data = [2, 0.4, 0]; skin.plate([[0.79, 0.64, 4.62], [0.79, -0.72, 5.0], [0.76, -0.8, 6.3], [0.76, 0.72, 6.3]], [1, 0, 0], 0.022);
    skin.data = [1, 0, 0]; wing.build(skin, 1, [k.flap(wing, 0.42, 2.12, 0.79, (p, q) => -0.1 * p.roll * q + 0.55 * smooth(0.4, 1, p.gear)), k.flap(wing, 2.28, 4.0, 0.76, (p, q) => -0.36 * p.roll * q)], { span: 32, chord: 16 });
    skin.bone = k.bone({ at: [0.36, 0.42, 15.4], axis: [1, 0, 0], turn: (p, q) => -0.36 * p.pitch - 0.08 * p.roll * q }, true); tail.build(skin, 1, [], { span: 16, chord: 12 }); capRoot(skin, tail); skin.bone = 0;
    nozzle(parts, NX, NY, 13.72, 14.95, 0.535, 0.43, { petals: 14, depth: 1.9, tone: '#5f5751', bone: k.bone({ at: [NX, NY, 13.75], axis: [0, 0, 1], grow: (p) => 0.86 + 0.2 * smooth(0.95, 2, p.power) + 0.12 * smooth(0.35, 0, p.power) }, true) });
    // Stores: tank inboard, missile outboard.
    const under = (x: number): number => wing.at(x - 1.2, -0.6)[1]; use(parts, '#4a5040', 0.55, 0.05); pylon(parts, 2.55, under(2.55) + 0.06, under(2.55) - 0.3, [8.0, 11.0], [8.2, 10.8], 0.06); pod(parts, 2.55, under(2.55) - 0.6, 7.1, 11.9, 0.31); for (const a of [0.8, -0.8]) parts.plate([[2.55 + Math.sin(a) * 0.12, under(2.55) - 0.6 - Math.cos(a) * 0.12, 10.9], [2.55 + Math.sin(a) * 0.5, under(2.55) - 0.6 - Math.cos(a) * 0.5, 11.55], [2.55 + Math.sin(a) * 0.5, under(2.55) - 0.6 - Math.cos(a) * 0.5, 11.85], [2.55 + Math.sin(a) * 0.03, under(2.55) - 0.6 - Math.cos(a) * 0.03, 11.75]], [Math.cos(a), Math.sin(a), 0], 0.014);
    use(parts, '#4a5040', 0.55, 0.05); pylon(parts, 4.3, under(4.3) + 0.04, under(4.3) - 0.2, [9.7, 11.9], [9.7, 11.6], 0.045); use(parts, '#8c908c', 0.45, 0.4); parts.box([4.27, under(4.3) - 0.27, 9.3], [4.33, under(4.3) - 0.19, 11.8]); missile(parts, 4.3, under(4.3) - 0.34, 8.75, { l: 2.9, body: '#cbcbc4' });
    lamp(parts, '#1fae5a', 2.5); const t = wing.at(wing.span - 0.03, 0.3); parts.ball([t[0], t[1], t[2]], [0.03, 0.02, 0.07], 8); use(parts, '#15171a', 0.7); parts.box([w(12.2) * 0.2, 0.96, 12.4], [w(12.2) * 0.32, 1.0, 12.9]);
  });
  skin.data = [2, 0, 0]; fin.build(skin, 2, [k.flap(fin, 0.62, 2.0, 0.78, (p) => 0.4 * p.yaw, false)], { span: 28, chord: 16 });
  // Camera and gun fairing under the nose, probe, aerials.
  skin.data = [0, 0, 0]; pod(skin, 0, -0.62, 0.95, 3.9, 0.2, 28, 0.7); use(parts, '#0b0c0d', 0.2, 0.2); parts.lathe(0, -0.62, [[0.94, 0.002], [0.97, 0.05], [1.03, 0.085]], 20);
  use(parts, '#a7aaa8', 0.35, 0.7); parts.tube([[0, -0.26, 0.05], [0, -0.26, -0.22], [0, -0.26, -0.24], [0, -0.26, -0.7]], (t) => (t < 0.5 ? 0.02 : 0.01), 8); use(parts, '#4b5141', 0.55, 0.05); parts.tube([[0.52, 0.2, 5.0], [0.6, 0.3, 4.6], [0.64, 0.34, 3.4], [0.63, 0.34, 2.9]], (t) => 0.055 - 0.02 * t, 12); use(parts, '#a7aaa8', 0.3, 0.8); parts.tube([[0.63, 0.34, 2.92], [0.63, 0.34, 2.6]], 0.026, 10); use(parts, '#34392e', 0.6); blade(parts, [0, 1.02, 7.6], 0.26, 0.34); blade(parts, [0, -0.9, 6.0], 0.22, 0.26, [0, -1, 0]);

  canopy.glass(k, 52, 20); const eye: V3 = [0, 1.0, 4.25];
  k.both(() => { use(parts, '#3c4233', 0.6, 0.05); const m = 9, bow = (s: number, lean: number): P2[] => Array.from({ length: m + 1 }, (_, i): P2 => [s - lean * (i / m), i / m]); canopy.strap(parts, bow(3.55, 0.2), 0.075, 0.016); canopy.strap(parts, bow(5.1, 0), 0.085, 0.014); canopy.strap(parts, [[3.42, 0.4], [3.05, 0.42], [2.68, 0.55]], 0.055, 0.014); canopy.strap(parts, steps(2.62, 6.16, 30).map((s): P2 => [s, 0.98]), 0.09, 0.015); });
  k.both(() => { skin.data = [0, 0, 0]; skin.grid(14, 15, (i, j) => { const s = mix(5.12, 6.19, i / 13), q = canopy.at(s, j / 14), e = canopy.normal(s, j / 14); return [q[0] + e[0] * 0.006, q[1] + e[1] * 0.006, q[2] + e[2] * 0.006]; }, { sym: 1 }); });
  deck(parts, canopy, over, 2.62, 3.15); deck(parts, canopy, over, 5.0, 6.15); cockpit(parts, eye, { w: 0.37, front: 1.15, aft: 0.78, floor: -0.1, sill: 0.56, nose: 0.62, sight: true, color: '#3d4744' }); crew(parts, eye, { helmet: '#c7c4b4', suit: '#4c5036', visor: '#0f100e' });

  const ground = -2.08, nose = k.swing([0, -0.5, 4.2], [1, 0, 0], 1.7, false), main = k.swing([1.05, -0.55, 10.3], [1, 0, 0], -1.6, true);
  k.both(() => {
    k.bay(0, 0.24, 3.35, 4.7, (s, x) => heightAt(body(s, 40), x, false), 0.55, [{ x0: 0, x1: 0.24, edge: 1, open: 1.6 }]); k.bay(0.72, 1.3, 9.9, 11.4, belly, 0.6, [{ x0: 0.72, x1: 1.3, edge: 1, open: 1.8 }]);
    parts.bone = main; leg(parts, [1.05, -0.45, 10.3], [1.5, ground + 0.41, 10.35], { R: 0.41, w: 0.27, r: 0.075, side: 0.22, brace: [1.0, -0.6, 11.1] }); parts.bone = 0;
  });
  parts.bone = nose; leg(parts, [0, -0.45, 4.2], [0, ground + 0.28, 4.3], { R: 0.28, w: 0.15, r: 0.06, twin: 0.15, brace: [0, -0.6, 3.55], lamp: true }); parts.bone = 0;

  const my = wing.at(3.1, -0.6)[1] - 0.34;
  return k.finish({
    sheet: paint(engine, wing, fin, tail), length: L, nozzles: [[-NX, NY, 14.9], [NX, NY, 14.9]], rails: [[-4.3, my, 8.75], [4.3, my, 8.75]], tip: [5.66, 0.44, 12.2], ground, glass: { tint: '#0c1210', amount: 0.07, f0: '#50554f' }, pit: [4.4, 1.62, 0.36, 0.3],
    style: { metal: ['#8a8781', '#a19e97', '#6f7072'], metalRough: [0.34, 0.52], camo: '#5e5440', camoSize: 3.1, camoBelly: '#8f9593', camoLine: -0.36, paintRough: [0.52, 0.7], wear: 0.5, grime: 0.72, oil: 0.85, wavy: 0.65, joint: 1, panelTone: 0.7, fade: 0.45, heat: { x: NX, y: NY, r: 0.85, a: 12.0, b: 14.0 } },
  });
}

function paint(engine: Engine, wing: Wing, fin: Wing, tail: Wing): Sheet {
  const z = new Sheet(engine.frame.quality.tier === 0 ? 1024 : 2048, 17.7, 5.85, 1.4, 2.5, 2.7, 31, '#404b34', 1), r = z.rnd, ink = '#1f231b', at = (q: Wing, d: number, c: number): P2 => { const e = q.rib(d); return [e.s + c * e.c, e.x]; };
  const frames = [1.35, 2.1, 2.6, 3.3, 4.1, 4.8, 5.5, 6.2, 6.9, 7.6, 8.3, 9.0, 9.7, 10.4, 11.1, 11.8, 12.5, 13.2, 14.2, 15.2, 16.2];
  for (const [i, a] of frames.entries()) { const b = frames[i + 1] ?? 17; z.line('side', [[a, 1.3], [a, -1]], { rivets: 0.046 }); for (const [t0, t1] of [[1.3, 0.62], [0.62, 0.2], [0.2, -0.25], [-0.25, -1]] as const) if (r() > 0.2) z.tint('side', [[a, t0], [b, t0], [b, t1], [a, t1]]); for (const c of ['top', 'bottom'] as const) { const x = a < 5 ? 0.65 : a < 13.5 ? 1.6 : 0.5; z.line(c, [[a, 0], [a, x]], { rivets: 0.046 }); for (const [t0, t1] of [[0, 0.5], [0.5, 1.05], [1.05, 1.6]] as const) if (r() > 0.2) z.tint(c, [[a, t0], [b, t0], [b, t1], [a, t1]]); } }
  for (const y of [0.62, 0.2, -0.25, -0.62]) z.line('side', [[2.1, y * 0.8], [4.8, y], [13.6, y]], { rivets: 0.046 }); for (const c of ['top', 'bottom'] as const) for (const x of [0.5, 1.05]) z.line(c, [[5.5, x], [13.6, x]], { rivets: 0.046 });
  for (const [s, t, a, b] of [[2.4, -0.1, 0.4, 0.3], [3.7, -0.3, 0.6, 0.34], [4.5, 0.2, 0.4, 0.3], [6.55, 0, 0.5, 0.4], [7.9, -0.4, 0.9, 0.4], [8.7, 0.3, 0.5, 0.3], [9.4, -0.4, 0.5, 0.4], [10.8, -0.3, 0.9, 0.5], [12.2, -0.3, 0.8, 0.5]] as const) z.hatch('side', s, t, a, b); z.vent('side', 7.2, 0.4, 0.4, 0.2, 7); z.vent('side', 10.0, 0.35, 0.36, 0.18, 6); z.vent('side', 12.9, 0.05, 0.3, 0.2, 5); z.vent('top', 9.3, 0.26, 0.5, 0.24, 8); z.vent('top', 11.4, 0.26, 0.4, 0.24, 7);
  for (const [s, t, a, b] of [[7.0, 0.26, 0.6, 0.3], [8.2, 0.76, 0.6, 0.36], [10.3, 0.76, 0.7, 0.36], [12.2, 0.6, 0.6, 0.4]] as const) { z.hatch('top', s, t, a, b); z.hatch('bottom', s, t, a, b); } z.hatch('bottom', 10.65, 1.01, 1.5, 0.58, { round: 0.02 }); z.hatch('bottom', 4.02, 0.12, 1.35, 0.24, { round: 0.02 });
  for (const c of ['top', 'bottom'] as const) {
    const W = wing.span; for (const p of [0.09, 0.3, 0.55, 0.785]) z.line(c, [at(wing, 0.1, p), at(wing, 2.2, p), at(wing, W - 0.2, p)], { rivets: 0.046 }); const ds = [0.2, 0.85, 1.5, 2.2, 2.85, 3.45, 4.05]; for (const [i, d] of ds.entries()) { z.line(c, [at(wing, d, 0), at(wing, d, 0.785)], { rivets: 0.046 }); const e = ds[i + 1]; if (e) for (const [a, b] of [[0.09, 0.3], [0.3, 0.55], [0.55, 0.785], [0.785, 1]] as const) if (r() > 0.15) z.tint(c, [at(wing, d, a), at(wing, e, a), at(wing, e, b), at(wing, d, b)]); }
    for (const [d, p] of [[0.55, 0.42], [1.2, 0.68], [1.85, 0.42], [2.55, 0.66], [3.2, 0.42]] as const) z.hatch(c, ...at(wing, d, p), 0.32, 0.22, { round: 0.08 }); z.stroke(c, [at(wing, 0.35, 0.32), at(wing, 0.35, 0.76), at(wing, 2.0, 0.76)], ink, 0.024); z.mark(c, ...at(wing, 1.4, 0.82), 0.3, 2, ink); z.mark(c, ...at(wing, 2.9, 0.6), 0.24, 3, ink); z.streaks(c, 120, [7, 13], [0.3, 5.3], [0.3, 1.9], [0.08, 0.4], [0.03, 0.14]);
    z.line(c, [at(tail, 0.1, 0.1), at(tail, 2.4, 0.12)], { rivets: 0.046 }); z.line(c, [at(tail, 0.1, 0.66), at(tail, 2.4, 0.64)], { rivets: 0.046 }); for (const d of [0.7, 1.4, 2.1]) z.line(c, [at(tail, d, 0.1), at(tail, d, 0.9)], { rivets: 0.046 }); z.paint(c, [at(tail, 0, -0.02), at(tail, 0, 1.02), at(tail, 0.62, 1.02), at(tail, 0.62, -0.02)], '#807c75', 0.05);
    z.paint(c, [[-0.1, 0], [1.35, 0], [1.35, 0.8], [-0.1, 0.8]], '#1b1d1c');
  }
  z.paint('side', [[-0.1, 1], [1.35, 1], [1.35, -0.46], [-0.1, -0.46]], '#1b1d1c'); z.paint('top', [[1.4, 0], [1.4, 0.24], [2.6, 0.3], [3.1, 0.42], [3.1, 0]], '#1f221c'); z.paint('side', [[1.4, 0.03], [2.6, 0.26], [3.1, 0.34], [3.1, 1.2], [1.4, 1.2]], '#1f221c');
  // Bare, burnt metal behind the engines' hot sections.
  z.paint('side', [[12.9, 0.35], [13.3, -1.1], [14.2, -1.1], [14.2, 0.2], [16.4, 0.42], [16.4, 0.05], [14.2, -0.2]], '#807c75', 0.05); z.paint('side', [[12.9, 0.3], [14.0, 0.3], [14.0, -1.1], [12.9, -1.1]], '#807c75', 0.05); z.paint('bottom', [[12.9, 0], [16.6, 0], [16.6, 0.6], [14.0, 1.3], [12.9, 1.4]], '#807c75', 0.05); z.paint('top', [[13.0, 0.62], [14.0, 0.62], [14.0, 1.4], [12.9, 1.4]], '#807c75', 0.05);
  const F = (d: number, c: number): P2 => { const q = fin.rib(d); return [q.s + c * q.c, d]; }; for (const c of [0.08, 0.4, 0.78]) z.line('fin', [F(0.46, c), F(2.3, c)], { rivets: 0.046 }); for (const d of [0.46, 1.0, 1.55, 2.0]) { z.line('fin', [F(d, 0), F(d, 0.78)], { rivets: 0.046 }); z.tint('fin', [F(d, 0.08), F(d + 0.5, 0.08), F(d + 0.5, 0.4), F(d, 0.4)]); z.tint('fin', [F(d, 0.4), F(d + 0.5, 0.4), F(d + 0.5, 0.78), F(d, 0.78)]); } z.paint('fin', [F(2.1, -0.1), F(2.1, 1.1), F(2.7, 1.2), F(2.7, -0.1)], '#2a2e26'); z.mark('fin', ...F(1.4, 0.3), 0.7, 1, '#1d2119', 0.16); z.mark('fin', ...F(1.0, 0.4), 0.4, 2, ink, 0.02);
  for (const [s, t, a, n, c] of [[3.4, 0.05, 0.3, 4, ink], [5.8, 0.3, 0.3, 3, '#8f2f22'], [7.6, 0.1, 0.3, 3, ink], [9.6, 0.1, 0.24, 2, ink], [11.6, 0.1, 0.3, 3, '#8f2f22']] as const) z.mark('side', s, t, a, n, c, 0.013);
  z.streaks('side', 150, [2, 13.5], [-0.9, 0.9], [0.4, 2.6], [0.08, 0.42], [0.02, 0.14]); z.streaks('bottom', 120, [4, 13.5], [0, 1.4], [0.8, 4], [0.14, 0.6], [0.03, 0.18]); z.streak('side', 13.0, -0.2, 3.5, 0.7, 0.7); return z;
}
