import type { Engine } from '../engine/engine';
import { curve, heightAt, inset, mix, oval, smooth, steps, Wing, type P2, type Rib, type V3 } from './geo';
import { Canopy, Kit, type Jet } from './kit';
import { blade, cockpit, crew, deck, lamp, leg, missile, nozzle, pylon, use } from './parts';
import { Sheet } from './sheet';

/** About 1960: a needle with a cone in its mouth and a paper-thin delta. Built for speed and nothing else. */
export async function gen2(engine: Engine): Promise<Jet> {
  const k = new Kit(engine, 2, 8.7), { skin, parts } = k, LIP = 0.95, END = 14.35, L = 15.1;
  const w = curve([[LIP, 0.43], [1.8, 0.505], [3.4, 0.59], [5.4, 0.63], [7, 0.6], [8.6, 0.565], [10.4, 0.6], [12, 0.615], [13.4, 0.56], [END, 0.505]], 0.8), top = curve([[LIP, 0.43], [1.8, 0.515], [3.2, 0.62], [5.2, 0.76], [7.5, 0.75], [10, 0.7], [12.2, 0.64], [END, 0.51]], 0.8), bot = curve([[LIP, -0.43], [1.8, -0.52], [3.4, -0.61], [5.4, -0.64], [8.4, -0.59], [10.6, -0.61], [12.4, -0.6], [END, -0.5]], 0.8);
  const body = (s: number, n = 56): P2[] => oval(w(s), top(s), 0.02, bot(s), 2.06, 2.1, n), over = (s: number, x: number): number => heightAt(body(s, 40), x, true), under = (s: number, x: number): number => heightAt(body(s, 40), x, false);

  const wr: Rib = { x: 0.4, y: -0.16, s: 5.42, c: 7.25, t: 0.04 }, wt: Rib = { x: 3.72, y: -0.24, s: 11.12, c: 1.62, t: 0.036 }, wing = new Wing([wr, wt, { x: 3.92, y: -0.245, s: 11.62, c: 1.08, t: 0.036 }, { x: 4.0, y: -0.247, s: 11.95, c: 0.7, t: 0.04 }], 'thin', { fillet: 0.26, camber: 0.004 });
  const fin = new Wing([{ x: 0, y: 0.45, s: 8.0, c: 5.9, t: 0.03 }, { x: 0, y: 0.86, s: 9.45, c: 4.4, t: 0.045 }, { x: 0, y: 2.75, s: 12.1, c: 1.85, t: 0.04 }, { x: 0, y: 2.95, s: 12.62, c: 1.3, t: 0.04 }], 'thin', { fillet: 0.1 });
  const canopy = new Canopy(3.0, 5.65, curve([[3.0, 0.62], [3.35, 0.86], [3.75, 1.1], [4.15, 1.2], [4.6, 1.16], [5.1, 1.02], [5.65, 0.9]], 0.3), curve([[3.0, 0.1], [3.3, 0.25], [3.7, 0.345], [4.3, 0.37], [5.0, 0.31], [5.65, 0.16]], 0.3), over, 2.1);

  k.both(() => {
    k.intake((s) => body(s), LIP, [...steps(1.0, 3, 20), ...steps(3.1, END, 88)], { t: 0.012, depth: 2.6, tone: '#8f9391', front: '#a4a7a8' });
    skin.loft([END, END + 0.02, END + 0.01, END - 0.25], (s) => { const i = [END, END + 0.02, END + 0.01, END - 0.25].indexOf(s); return inset(body(END), [0, 0.01, 0.022, 0.03][i]!); });
    // Spine from the canopy to the fin.
    skin.loft(steps(5.2, 12.4, 40), (s) => { const u = smooth(5.2, 6.0, s) * (1 - smooth(10.5, 12.4, s)), h = mix(0.02, 0.2, u); return oval(mix(0.17, 0.2, u), top(s) + h, top(s) - 0.12, top(s) - 0.3, 2.3, 2, 28); });
    skin.data = [1, 0, 0]; wing.build(skin, 1, [k.flap(wing, 0.34, 1.75, 0.875, (p, q) => -0.4 * p.pitch - 0.2 * p.roll * q), k.flap(wing, 1.8, 3.15, 0.8, (p, q) => -0.34 * p.pitch - 0.34 * p.roll * q)], { span: 32, chord: 18 });
    const px = 2.12, d = px - 0.4, wy = wing.at(d, -0.75)[1]; use(parts, '#a9acac', 0.4, 0.6); pylon(parts, px, wy + 0.04, wy - 0.2, [9.4, 11.6], [9.3, 11.2], 0.045); parts.box([px - 0.03, wy - 0.26, 8.9], [px + 0.03, wy - 0.19, 11.5]); missile(parts, px, wy - 0.33, 8.35, { l: 2.85, r: 0.062, slim: true, body: '#d9d9d3' });
    lamp(parts, '#1fae5a', 2.5); const t = wing.at(3.3, 0.06); parts.ball([t[0], t[1], t[2] + 0.02], [0.04, 0.02, 0.07], 8);
    // Air brakes stand slightly proud.
    use(parts, '#8c8f90', 0.45, 0.7); parts.tube([[w(1.9) * 0.93, 0.2, 1.9], [w(1.9) + 0.06, 0.22, 1.86], [w(1.9) + 0.07, 0.22, 1.66]], 0.011, 6);
  });
  skin.data = [2, 0, 0]; fin.build(skin, 2, [k.flap(fin, 0.62, 2.18, 0.76, (p) => 0.4 * p.yaw, false)], { span: 28, chord: 16 });
  use(parts, '#a4a7a8', 0.4, 0.7); parts.plate([[0, -0.55, 11.0], [0, -0.98, 11.9], [0, -0.98, 13.2], [0, -0.55, 13.6]], [1, 0, 0], 0.03);

  // Shock cone, held in the mouth by a strut.
  use(parts, '#3f463f', 0.42); parts.lathe(0, 0, [[0, 0.004], [0.03, 0.013], [0.5, 0.165], [0.84, 0.272], [0.97, 0.301], [1.12, 0.312], [1.5, 0.3], [2.4, 0.26]], 48); use(parts, '#8d9192', 0.4, 0.7); parts.lathe(0, 0, [[0.5, 0.168], [0.52, 0.176], [0.54, 0.181]], 48); parts.box([-0.02, -0.46, 1.5], [0.02, 0.46, 2.6]); parts.box([-0.46, -0.02, 1.5], [0.46, 0.02, 2.6]);
  use(parts, '#c4c6c5', 0.3, 0.8); parts.tube([[0, 0.445, 1.25], [0, 0.47, 0.9], [0, 0.475, 0.4], [0, 0.475, 0.38], [0, 0.475, -0.35]], (t) => (t < 0.55 ? 0.022 : 0.011), 10); parts.plate([[0, 0.475, -0.02], [0.05, 0.475, 0.08], [0, 0.475, 0.12], [-0.05, 0.475, 0.08]], [0, 1, 0], 0.004);
  nozzle(parts, 0, 0.005, END - 0.12, 15.05, 0.46, 0.37, { petals: 18, depth: 1.7, tone: '#6d655e', bone: k.bone({ at: [0, 0.005, END], axis: [0, 0, 1], grow: (p) => 0.88 + 0.18 * smooth(0.95, 2, p.power) + 0.1 * smooth(0.35, 0, p.power) }) });

  canopy.glass(k, 48, 20); const eye: V3 = [0, 0.93, 4.2];
  k.both(() => { use(parts, '#8b8f90', 0.42, 0.6); const n = 9, ring = (s: number, lean: number): P2[] => Array.from({ length: n + 1 }, (_, i): P2 => [s - lean * (i / n), i / n]); canopy.strap(parts, ring(3.82, 0.2), 0.065, 0.014); canopy.strap(parts, ring(4.95, 0), 0.07, 0.012); canopy.strap(parts, [[3.72, 0.42], [3.4, 0.46], [3.06, 0.6]], 0.045, 0.012); canopy.strap(parts, steps(3.02, 5.62, 26).map((s): P2 => [s, 0.98]), 0.075, 0.014); });
  // The rear of the canopy is metal.
  k.both(() => { skin.data = [0, 0, 0]; skin.grid(12, 15, (i, j) => { const q = canopy.at(mix(4.98, 5.64, i / 11), j / 14), n = canopy.normal(mix(4.98, 5.64, i / 11), j / 14); return [q[0] + n[0] * 0.006, q[1] + n[1] * 0.006, q[2] + n[2] * 0.006]; }, { sym: 1 }); });
  deck(parts, canopy, over, 3.02, 3.4); deck(parts, canopy, over, 4.9, 5.6); cockpit(parts, eye, { w: 0.31, front: 0.95, aft: 0.72, floor: -0.12, sill: 0.62, nose: 0.6, sight: true, color: '#43615c' }); crew(parts, eye, { helmet: '#dfdfda', suit: '#6a6b4a', visor: '#10110f' });
  use(parts, '#2c3030', 0.55); blade(parts, [0, 0.92, 6.9], 0.2, 0.2); blade(parts, [0, -0.62, 5.2], 0.16, 0.16, [0, -1, 0]);

  const ground = -1.78, nose = k.swing([0, -0.35, 3.75], [1, 0, 0], 1.7, false), main = k.swing([1.2, -0.26, 9.35], [0, 0, 1], -1.5, true), low = (s: number, x: number): number => { const d = Math.max(0, x - 0.4), r = wing.rib(d); return wing.at(d, -Math.sqrt(Math.min(0.98, Math.max(0.02, (s - r.s) / r.c))))[1]; };
  k.both(() => {
    k.bay(0, 0.18, 2.75, 4.0, under, 0.5, [{ x0: 0, x1: 0.18, edge: 1, open: 1.55 }]); k.bay(0.62, 1.32, 9.0, 9.7, low, 0.14, [{ x0: 0.62, x1: 1.0, edge: -1, open: 1.5 }]);
    parts.bone = main; leg(parts, [1.2, -0.26, 9.35], [1.38, ground + 0.36, 9.42], { R: 0.36, w: 0.19, r: 0.055, side: -0.19, brace: [0.72, -0.35, 9.35] }); skin.bone = main; skin.data = [3, 0, 0]; skin.plate([[1.3, -0.34, 9.14], [1.46, -1.05, 9.18], [1.46, -1.05, 9.62], [1.3, -0.34, 9.62]], [1, 0.2, 0], 0.012); skin.bone = 0; parts.bone = 0;
  });
  parts.bone = nose; leg(parts, [0, -0.35, 3.75], [0, ground + 0.26, 3.85], { R: 0.26, w: 0.14, r: 0.046, fork: true, brace: [0, -0.5, 3.1], lamp: true }); parts.bone = 0;

  const my = wing.at(1.72, -0.75)[1] - 0.33;
  return k.finish({
    sheet: paint(engine, wing, fin), length: L, nozzles: [[0, 0.005, 15.0]], rails: [[-2.12, my, 8.35], [2.12, my, 8.35]], tip: [3.98, -0.247, 12.5], ground, glass: { tint: '#0c1210', amount: 0.06, f0: '#50554f' }, pit: [4.3, 1.2, 0.29, 0.3],
    style: { metal: ['#b4b5b3', '#d2d1cc', '#8f9294'], metalRough: [0.24, 0.44], paintRough: [0.34, 0.5], wear: 0.42, grime: 0.42, oil: 0.4, wavy: 0.8, joint: 0.85, panelTone: 0.6, fade: 0.15, heat: { x: 0, y: 0, r: 0.8, a: 11.9, b: 14.5 } },
  });
}

function paint(engine: Engine, wing: Wing, fin: Wing): Sheet {
  const z = new Sheet(engine.frame.quality.tier === 0 ? 1024 : 2048, 15.1, 4.1, 1.25, 2.05, 2.75, 7, '#b9bab8', 0), r = z.rnd, at = (d: number, c: number): P2 => { const q = wing.rib(d); return [q.s + c * q.c, q.x]; }, ink = '#33383b';
  const frames = [1.75, 2.5, 3.0, 3.7, 4.5, 5.3, 6.1, 6.8, 7.5, 8.2, 8.9, 9.6, 10.3, 11, 11.7, 12.4, 13.1, 13.7];
  for (const [i, a] of frames.entries()) { const b = frames[i + 1] ?? 14.3; z.line('side', [[a, 1.2], [a, -0.8]], { rivets: 0.042 }); for (const [t0, t1] of [[1.2, 0.36], [0.36, 0.02], [0.02, -0.3], [-0.3, -0.8]] as const) if (r() > 0.25) z.tint('side', [[a, t0], [b, t0], [b, t1], [a, t1]]); for (const c of ['top', 'bottom'] as const) { z.line(c, [[a, 0], [a, 0.62]], { rivets: 0.042 }); z.tint(c, [[a, 0], [b, 0], [b, 0.62], [a, 0.62]]); } }
  for (const y of [0.36, 0.02, -0.3]) z.line('side', [[1.75, y * 0.85], [14, y]], { rivets: 0.042 }); z.line('bottom', [[3, 0.2], [14, 0.2]], { rivets: 0.042 });
  for (const [s, t, a, b] of [[2.1, 0.02, 0.5, 0.34], [5.7, 0.18, 0.5, 0.26], [6.5, -0.12, 0.4, 0.3], [8.55, 0.2, 0.5, 0.28], [10.0, -0.12, 0.6, 0.3], [11.4, 0.18, 0.7, 0.3], [12.75, 0, 0.7, 0.4]] as const) z.hatch('side', s, t, a, b); z.vent('side', 7.15, 0.45, 0.3, 0.12, 7); z.vent('side', 9.2, 0.42, 0.24, 0.1, 6); z.vent('side', 13.4, 0.28, 0.22, 0.16, 5); z.hatch('bottom', 3.38, 0.09, 1.25, 0.18, { round: 0.01 }); z.hatch('bottom', 6.6, 0.12, 1.2, 0.24, { round: 0.05 });
  // Painted: dark nose ring, white spine and wings with bare leading edges, blue-grey fin cap.
  for (const c of ['top', 'bottom', 'side'] as const) { const a = c === 'side' ? -1 : 0; z.paint(c, [[0.5, a], [1.32, a], [1.32, 1.2], [0.5, 1.2]], '#5c1f1a'); z.line(c, [[1.32, a], [1.32, 1.2]], { rivets: 0.036 }); }
  z.paint('top', [[1.45, 0], [1.45, 0.2], [3.0, 0.26], [3.7, 0.4], [3.7, 0]], '#20241f'); z.paint('side', [[1.45, 0.43], [3.0, 0.5], [3.7, 0.56], [3.7, 1.2], [1.45, 1.2]], '#20241f');
  z.paint('side', [[5.0, 0.52], [5.0, 1.25], [12.6, 1.25], [12.6, 0.5]], '#c9cbc6'); z.paint('top', [[5.0, 0], [5.0, 0.36], [12.6, 0.34], [12.6, 0]], '#c9cbc6'); z.stroke('side', [[4.4, 0.02], [13.6, 0.02]], '#5c1f1a', 0.06);
  const W = wing.span;
  for (const c of ['top', 'bottom'] as const) {
    z.paint(c, [at(0, 0.09), at(3.0, 0.16), at(3.3, 0.18), at(3.3, 1.02), at(0, 1.02)], c === 'top' ? '#c3c6c2' : '#b4b8b6');
    for (const p of [0.05, 0.875]) z.line(c, [at(0.1, p), at(1.77, p)], { rivets: 0.042 }); z.line(c, [at(1.77, 0.8), at(3.2, 0.8)], { rivets: 0.042 }); z.line(c, [at(0, 0.09), at(3.3, 0.18)], { rivets: 0.042 });
    for (const s of [7.2, 8.1, 9.0, 9.9, 10.8, 11.5]) { const e = Math.min(3.4, 0.4 + (s - 5.42) / 1.72); z.line(c, [[s, 0.4], [s, e]], { rivets: 0.042 }); z.tint(c, [[s, 0.4], [s + 0.9, 0.4], [s + 0.9, e], [s, e]]); } for (const x of [0.9, 1.45, 2.1, 2.75, 3.3]) { z.line(c, [[5.42 + (x - 0.4) * 1.72 + 0.2, x], [12.2, x]], { rivets: 0.042 }); z.tint(c, [[9, x], [11.6, x], [11.6, x + 0.5], [9, x + 0.5]]); }
    for (const [s, t] of [[8.55, 0.7], [9.45, 1.2], [10.35, 1.75], [10.4, 0.7], [11.2, 2.4]] as const) z.hatch(c, s, t, 0.3, 0.2, { round: 0.07 }); z.mark(c, 11.0, 1.05, 0.3, 3, ink); z.mark(c, 9.6, 0.62, 0.24, 2, '#7d1f17'); z.streaks(c, 60, [6.5, 12], [0.5, 3.4], [0.3, 1.6], [0.05, 0.24]); void W;
  }
  const F = (d: number, c: number): P2 => { const q = fin.rib(d); return [q.s + c * q.c, d]; }; for (const c of [0.07, 0.38, 0.76]) z.line('fin', [F(0.42, c), F(2.2, c)], { rivets: 0.042 }); for (const d of [0.42, 0.95, 1.5, 2.18]) { z.line('fin', [F(d, 0), F(d, 0.76)], { rivets: 0.042 }); z.tint('fin', [F(d, 0.07), F(d + 0.5, 0.07), F(d + 0.5, 0.38), F(d, 0.38)]); z.tint('fin', [F(d, 0.38), F(d + 0.5, 0.38), F(d + 0.5, 0.76), F(d, 0.76)]); }
  z.paint('fin', [F(2.18, -0.1), F(2.18, 1.1), F(2.8, 1.2), F(2.8, -0.1)], '#46534f'); z.stroke('fin', [F(1.75, -0.02), F(1.75, 1.02)], '#5c1f1a', 0.2); for (const [s, t, a, n] of [[4.8, 0.18, 0.28, 3], [6.0, -0.1, 0.24, 3], [7.8, 0.2, 0.3, 2], [10.6, 0.2, 0.26, 3], [2.3, 0.2, 0.24, 2]] as const) z.mark('side', s, t, a, n, ink, 0.011);
  z.streaks('side', 60, [2, 13.5], [-0.55, 0.6], [0.3, 1.6], [0.04, 0.24]); z.streaks('bottom', 50, [4, 13.5], [0, 0.5], [0.6, 3], [0.1, 0.5], [0.02, 0.1]); return z;
}
