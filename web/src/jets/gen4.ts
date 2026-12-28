import type { Engine } from '../engine/engine';
import { cage, clamp, curve, facet, facetIndex, heightAt, mix, smooth, steps, Wing, type Corner, type P2, type Rib, type V3 } from './geo';
import { capRoot } from './gen5';
import { Canopy, Kit, type Jet } from './kit';
import { blade, cockpit, crew, deck, lamp, leg, missile, nozzle, pylon, use } from './parts';
import { Sheet } from './sheet';

/** Closed rounded box, from the inner side over the top. n = 2 is an ellipse, more is boxier. */
export function ring(cx: number, cy: number, w: number, h: number, n: number, m = 56): P2[] {
  return Array.from({ length: m + 1 }, (_, i): P2 => { const a = (i / m) * Math.PI * 2 - Math.PI / 2, s = Math.sin(a), c = Math.cos(a), k = 2 / n; return [cx + w * Math.sign(s) * Math.abs(s) ** k, cy + h * Math.sign(c) * Math.abs(c) ** k]; });
}
/** Seven corners that draw an ellipse. */
const round = (w: number, top: number, mid: number, bottom: number): Corner[] => [0, 34, 66, 96, 124, 152, 180].map((d): Corner => { const a = (d / 180) * Math.PI, k = d % 180 ? 1.035 : 1, c = Math.cos(a); return [w * Math.sin(a) * k, mid + (c > 0 ? top - mid : mid - bottom) * c * k, 1]; });

/** About 1985: wing and body flow into each other, two engines hang below, two fins stand above. */
export async function gen4(engine: Engine): Promise<Jet> {
  const k = new Kit(engine, 4, 9.7), { skin, parts } = k, L = 17.8, END = 15.7;
  const rows: { s: number; p: Corner[] }[] = [
    { s: 0, p: round(0.018, -0.142, -0.16, -0.178) }, { s: 0.15, p: round(0.078, -0.082, -0.158, -0.234) }, { s: 0.5, p: round(0.178, 0.022, -0.15, -0.322) }, { s: 1.2, p: round(0.325, 0.185, -0.13, -0.445) }, { s: 2.2, p: round(0.475, 0.37, -0.09, -0.56) }, { s: 3.2, p: round(0.585, 0.54, -0.04, -0.65) },
    { s: 4.4, p: [[0, 0.75, 1], [0.41, 0.7, 1], [0.66, 0.42, 1], [0.72, 0.1, 0.8], [0.66, -0.24, 1], [0.42, -0.66, 1], [0, -0.7, 1]] },
    { s: 5.5, p: [[0, 0.92, 1], [0.48, 0.86, 1], [0.76, 0.46, 1], [0.9, 0.14, 0.2], [0.74, -0.06, 0.9], [0.5, -0.62, 1], [0, -0.69, 1]] },
    { s: 6.7, p: [[0, 1.0, 1], [0.53, 0.93, 1], [0.92, 0.43, 1], [1.38, 0.17, 0.09], [0.88, 0.02, 0.9], [0.46, -0.48, 1], [0, -0.55, 1]] },
    { s: 7.9, p: [[0, 1.0, 1], [0.56, 0.93, 1], [1.1, 0.45, 1], [2.0, 0.19, 0.07], [1.3, 0.05, 0.9], [0.5, -0.22, 1], [0, -0.3, 1]] },
    { s: 9.5, p: [[0, 0.95, 1], [0.6, 0.88, 1], [1.24, 0.47, 1], [2.16, 0.2, 0.07], [1.5, 0.05, 0.9], [0.6, -0.08, 1], [0, -0.12, 1]] },
    { s: 11.5, p: [[0, 0.82, 1], [0.62, 0.76, 1], [1.28, 0.47, 1], [2.16, 0.2, 0.07], [1.5, 0.05, 0.9], [0.6, -0.04, 1], [0, -0.05, 1]] },
    { s: 13.3, p: [[0, 0.62, 1], [0.58, 0.58, 1], [1.2, 0.42, 1], [2.1, 0.19, 0.07], [1.5, 0.07, 0.9], [0.6, 0.0, 1], [0, 0.0, 1]] },
    { s: 14.6, p: [[0, 0.42, 1], [0.46, 0.4, 1], [0.9, 0.32, 1], [1.5, 0.19, 0.1], [1.1, 0.1, 0.9], [0.5, 0.05, 1], [0, 0.05, 1]] },
    { s: END, p: [[0, 0.22, 1], [0.34, 0.21, 1], [0.6, 0.19, 1], [0.72, 0.17, 0.2], [0.6, 0.15, 0.9], [0.3, 0.14, 1], [0, 0.14, 1]] },
  ];
  const cg = cage(rows, 0.42), body = (s: number): P2[] => facet(cg(s), 3, 7), edge = facetIndex(3, 3, 7), over = (s: number, x: number): number => heightAt(body(s), x, true);
  // Engine boxes under the wing root, square at the mouth and round at the nozzle.
  const NX = 0.98, cx = curve([[6.7, 1.03], [9, 1.0], [12, NX], [15.3, NX]], 0.8), top = curve([[6.7, 0.02], [8, 0.12], [10, 0.28], [12.5, 0.5], [14.4, 0.555], [15.3, 0.53]], 0.8), low = curve([[6.7, -0.98], [8, -1.0], [10, -0.93], [12, -0.8], [13.6, -0.62], [15.3, -0.49]], 0.8);
  const hw = curve([[6.7, 0.42], [8, 0.49], [10, 0.57], [12, 0.59], [14, 0.56], [15.3, 0.51]], 0.8), box = curve([[6.7, 9], [8, 6.5], [10, 3.8], [12, 2.6], [13.6, 2.1], [15.3, 2]], 0.6);
  const pod = (s: number): P2[] => ring(cx(s), (top(s) + low(s)) / 2, hw(s), (top(s) - low(s)) / 2, box(s)), under = (s: number, x: number): number => (Math.abs(x - cx(s)) < hw(s) * 0.98 ? pod(s).filter((p) => p[1] < (top(s) + low(s)) / 2).reduce((a, p) => (Math.abs(p[0] - x) < Math.abs(a[0] - x) ? p : a), [99, 0] as P2)[1] : low(s));

  const wr: Rib = { x: 1.95, y: 0.17, s: 7.98, c: 5.55, t: 0.046 }, wt: Rib = { x: 5.32, y: 0.07, s: 11.1, c: 1.72, t: 0.042 }, wing = new Wing([wr, wt], 'thin', { fillet: 0.14, camber: 0.006 });
  const cant = 0.1, bx = 1.72, fin = new Wing([{ x: bx, y: 0.12, s: 12.0, c: 3.75, t: 0.05 }, { x: bx + Math.sin(cant) * 2.55, y: 0.12 + Math.cos(cant) * 2.55, s: 14.45, c: 1.72, t: 0.042 }, { x: bx + Math.sin(cant) * 2.82, y: 0.12 + Math.cos(cant) * 2.82, s: 14.85, c: 1.2, t: 0.042 }], 'thin', { fillet: 0.12 });
  const tail = new Wing([{ x: 2.13, y: 0.08, s: 14.25, c: 2.55, t: 0.045 }, { x: 4.12, y: 0.06, s: 16.1, c: 1.4, t: 0.042 }, { x: 4.3, y: 0.06, s: 16.45, c: 0.95, t: 0.042 }], 'thin', {});
  const canopy = new Canopy(2.95, 6.55, curve([[2.95, 0.5], [3.4, 0.88], [3.9, 1.22], [4.45, 1.45], [5.0, 1.46], [5.6, 1.3], [6.15, 1.08], [6.55, 0.97]], 0.35), curve([[2.95, 0.12], [3.25, 0.32], [3.7, 0.44], [4.4, 0.5], [5.1, 0.49], [5.8, 0.38], [6.55, 0.1]], 0.35), over, 2.15);

  k.both(() => {
    skin.data = [0, 0, 0]; skin.loft([...steps(0.002, 0.5, 14, 0.8), ...steps(0.58, END, 100)], body, { hard: [edge] });
    k.intake(pod, 6.7, [...steps(6.8, 15.3, 56)], { t: 0.015, depth: 3.6, rake: (_, y) => (0.02 - y) * 0.62, reach: 2.2, closed: true, tone: '#c9cbc8', front: '#8f989d', end: (p, t) => { const a = Math.atan2(p[0] - 1.0, p[1] + 0.48), q = smooth(0.15, 1, t); return [mix(p[0], NX + Math.sin(a) * 0.45, q), mix(p[1] + 0.12 * t, -0.2 + Math.cos(a) * 0.45, q)]; } });
    skin.data = [1, 0, 0];
    wing.build(skin, 1, [k.flap(wing, 0.15, 1.75, 0.77, (p, q) => -0.18 * p.roll * q + 0.32 * smooth(0.4, 1, p.gear)), k.flap(wing, 1.8, 3.2, 0.76, (p, q) => -0.36 * p.roll * q)], { span: 26, chord: 16 });
    fin.build(skin, 2, [k.flap(fin, 0.45, 2.3, 0.72, (p, q) => 0.4 * p.yaw * q)], { span: 20, chord: 13 });
    skin.bone = k.bone({ at: [2.1, 0.08, 15.75], axis: [1, 0, 0], turn: (p, q) => -0.42 * p.pitch - 0.16 * p.roll * q }, true); tail.build(skin, 1, [], { span: 16, chord: 12 }); capRoot(skin, tail); skin.bone = 0;
    // Booms outside the engines carry fins and tailplanes.
    const boom = cage([{ s: 11.6, p: [[1.35, 0.3, 0.6], [2.05, 0.17, 0.25], [1.95, 0.1, 0.5], [1.4, 0.0, 0.6]] }, { s: 13.4, p: [[1.4, 0.36, 0.7], [2.09, 0.24, 0.5], [2.06, -0.08, 0.6], [1.42, -0.14, 0.7]] }, { s: 15.4, p: [[1.44, 0.34, 0.7], [2.08, 0.24, 0.6], [2.06, -0.06, 0.6], [1.46, -0.12, 0.7]] }, { s: 16.75, p: [[1.7, 0.13, 0.7], [1.96, 0.12, 0.6], [1.95, 0.07, 0.6], [1.7, 0.06, 0.7]] }], 0.3);
    const loop = (s: number): P2[] => { const c = boom(s), m: Corner = [(c[3]![0] + c[0]![0]) / 2, (c[3]![1] + c[0]![1]) / 2, 0]; return facet([m, ...c, m], 3, 6); }; skin.data = [0, 0, 0]; skin.loft([...steps(11.6, 16.75, 26)], loop, { closed: true });
    const e = loop(16.75), hub = skin.vertex([1.83, 0.095, 16.77], [0, 0, 1]), rim = e.map((p) => skin.vertex([p[0], p[1], 16.75], [0, 0, 1])); for (let i = 0; i < rim.length - 1; i++) skin.tri(hub, rim[i + 1]!, rim[i]!);
    // Tail boom between the nozzles.
    skin.loft([...steps(13.2, 17.45, 26), 17.5, 17.52], (s) => { const t = clamp((s - 13.2) / 4.3), w = mix(0.36, 0.1, t ** 1.3) * Math.sqrt(clamp((17.525 - s) / 0.08)); return facet(round(Math.max(w, 0.002), mix(0.5, 0.26, t) * 1 - (0.1 - Math.min(0.1, w)), mix(0.24, 0.16, t), mix(0.0, 0.06, t) + (0.1 - Math.min(0.1, w))), 3, 7); });
    nozzle(parts, NX, 0.02, 15.27, 16.65, 0.515, 0.41, { petals: 16, depth: 1.9, bone: k.bone({ at: [NX, 0.02, 15.3], axis: [0, 0, 1], grow: (p) => 0.86 + 0.2 * smooth(0.95, 2, p.power) + 0.12 * smooth(0.35, 0, p.power) }, true) });
    // Launch rails and missiles.
    use(parts, '#8c9499', 0.5, 0.1); const tip = wing.at(wing.span, 0.45); parts.block([[5.3, 0.03, 10.55], [5.42, 0.045, 10.55], [5.42, 0.045, 13.05], [5.3, 0.03, 13.05], [5.3, 0.11, 10.6], [5.42, 0.095, 10.6], [5.42, 0.095, 13.05], [5.3, 0.11, 13.05]]); void tip;
    missile(parts, 5.5, 0.07, 9.95, { l: 2.95 }); const wy = wing.at(1.75, -0.5)[1]; use(parts, '#8c9499', 0.5, 0.1); pylon(parts, 3.7, wy + 0.06, wy - 0.24, [9.9, 12.2], [10.2, 12.0], 0.05); use(parts, '#7f878b', 0.5, 0.1); parts.box([3.665, wy - 0.3, 9.9], [3.735, wy - 0.22, 12.3]); missile(parts, 3.7, wy - 0.385, 9.35, { l: 3.0, r: 0.07 });
  });
  canopy.glass(k, 56, 22); const eye: V3 = [0, 1.1, 4.55];
  k.both(() => { use(parts, '#5a6165', 0.5, 0.2); canopy.strap(parts, steps(2.98, 6.5, 34).map((s): P2 => [s, 0.985]), 0.06, 0.01); canopy.strap(parts, Array.from({ length: 10 }, (_, i): P2 => [3.62 - 0.1 * (i / 9), i / 9]), 0.045, 0.008); canopy.strap(parts, Array.from({ length: 10 }, (_, i): P2 => [5.75, i / 9]), 0.04, 0.008); });
  cockpit(parts, eye, { w: 0.42, front: 1.2, aft: 0.85, floor: 0.0, sill: 0.68, nose: 0.62, screens: true, sight: true, color: '#474c50' }); crew(parts, eye, { helmet: '#b9bcbb', suit: '#474d3a', visor: '#0b0c0e' });
  deck(parts, canopy, over, 2.97, 3.4); deck(parts, canopy, over, 5.38, 6.5); use(parts, '#3a3e41', 0.7); parts.block([[-0.34, 0.6, 5.1], [0.34, 0.6, 5.1], [0.12, 0.85, 6.2], [-0.12, 0.85, 6.2], [-0.32, 0.9, 5.15], [0.32, 0.9, 5.15], [0.1, 0.94, 6.2], [-0.1, 0.94, 6.2]]);
  // Probe, aerials, vanes, grille of the gun.
  use(parts, '#9aa0a3', 0.35, 0.7); parts.tube([[0, -0.16, 0.05], [0, -0.16, -0.25], [0, -0.16, -0.27], [0, -0.16, -0.62]], (t) => (t < 0.45 ? 0.017 : 0.009), 8); use(parts, '#4c5256', 0.55, 0.1); blade(parts, [0, 0.98, 7.4], 0.24, 0.3); blade(parts, [0, -0.7, 4.6], 0.18, 0.2, [0, -1, 0]);
  k.both(() => { use(parts, '#9aa0a3', 0.35, 0.7); const p = body(2.0)[facetIndex(3, 3, 7)]!; parts.tube([[p[0] - 0.01, p[1] - 0.05, 2.05], [p[0] + 0.05, p[1] - 0.05, 2.03], [p[0] + 0.065, p[1] - 0.05, 1.86]], 0.01, 6); lamp(parts, '#1fae5a', 2.5); const t = wing.at(3.25, 0.05); parts.ball([t[0], t[1], t[2] + 0.02], [0.05, 0.02, 0.06], 8); });

  const ground = -2.02, nose = k.swing([0, -0.45, 5.0], [1, 0, 0], 1.72, false), main = k.swing([1.35, -0.55, 10.7], [1, 0, 0], -1.6, true);
  k.both(() => {
    k.bay(0, 0.26, 4.15, 5.7, (s, x) => heightAt(body(s), x, false), 0.6, [{ x0: 0, x1: 0.26, edge: 1, open: 1.6 }]);
    k.bay(1.12, 1.48, 10.3, 11.7, under, 0.55, [{ x0: 1.12, x1: 1.48, edge: 1, open: 1.8 }]);
    parts.bone = main; leg(parts, [1.33, -0.5, 10.7], [1.52, ground + 0.42, 10.75], { R: 0.42, w: 0.27, r: 0.072, side: 0.23, brace: [1.3, -0.6, 11.4] }); parts.bone = 0;
  });
  parts.bone = nose; leg(parts, [0, -0.4, 5.0], [0, ground + 0.29, 5.1], { R: 0.29, w: 0.17, r: 0.058, twin: 0.14, brace: [0, -0.55, 4.35], lamp: true }); parts.bone = 0;

  return k.finish({
    sheet: paint(engine, wing, fin, tail), length: L, nozzles: [[-NX, 0.02, 16.6], [NX, 0.02, 16.6]], rails: [[-5.5, 0.07, 9.95], [5.5, 0.07, 9.95], [-3.7, wing.at(1.75, -0.5)[1] - 0.385, 9.35], [3.7, wing.at(1.75, -0.5)[1] - 0.385, 9.35]], tip: [5.45, 0.07, 12.9], ground, glass: { tint: '#0e1210', amount: 0.07, f0: '#5a5c52' }, pit: [4.7, 1.72, 0.41, 0.4],
    style: { metal: ['#8f8d8a', '#a3a19c', '#77797b'], metalRough: [0.32, 0.48], camo: '#7b868d', camoSize: 5.5, camoBelly: '#a4abaf', camoLine: -0.02, paintRough: [0.58, 0.74], wear: 0.22, grime: 0.42, oil: 0.45, wavy: 0.5, joint: 0.9, panelTone: 0.45, fade: 0.3, heat: { x: NX, y: 0.02, r: 0.72, a: 13.6, b: 15.9 } },
  });
}

function paint(engine: Engine, wing: Wing, fin: Wing, tail: Wing): Sheet {
  const z = new Sheet(engine.frame.quality.tier === 0 ? 1024 : 2048, 17.8, 5.6, 1.1, 2.25, 3.0, 23, '#929ca2', 1), r = z.rnd, ink = '#4a5257', at = (w: Wing, d: number, c: number): P2 => { const q = w.rib(d); return [q.s + c * q.c, q.x]; };
  const frames = [2.05, 2.75, 3.4, 4.3, 5.1, 5.9, 6.6, 7.3, 8.1, 8.9, 9.7, 10.5, 11.3, 12.1, 12.9, 13.6, 14.3, 15.0];
  for (let i = 0; i < frames.length; i++) {
    const a = frames[i]!, b = frames[i + 1] ?? 15.6; z.line('side', [[a, 1.1], [a, -1.15]], { rivets: 0.05 }); for (const [t0, t1] of [[1.1, 0.42], [0.42, 0.05], [0.05, -0.4], [-0.4, -1.1]] as const) if (r() > 0.3) z.tint('side', [[a, t0], [b, t0], [b, t1], [a, t1]]);
    for (const c of ['top', 'bottom'] as const) { const x = a < 6 ? 0.8 : 2.1; z.line(c, [[a, 0], [a, x]], { rivets: 0.05 }); for (const [t0, t1] of [[0, 0.36], [0.36, 0.9], [0.9, 1.5], [1.5, 2.1]] as const) if (r() > 0.25) z.tint(c, [[a, t0], [b, t0], [b, t1], [a, t1]]); }
  }
  for (const y of [0.42, 0.05, -0.42]) z.line('side', [[2.05, y * 0.8], [5, y], [15.2, y]], { rivets: 0.05 });
  for (const c of ['top', 'bottom'] as const) { z.line(c, [[5.1, 0.36], [15.2, 0.36]], { rivets: 0.05 }); z.line(c, [[6.6, 0.92], [15.2, 0.92]], { rivets: 0.05 }); z.line(c, [[8.1, 1.5], [16.4, 1.5]], { rivets: 0.05 }); z.line(c, [[7.95, 1.98], [13.5, 1.98]]); }
  // hatches, vents, air brake
  z.hatch('top', 8.7, 0, 2.2, 0.62, { round: 0.12, tint: 0.7 }); for (const [s, t, w, h] of [[10.6, 0.62, 0.5, 0.3], [11.7, 0.64, 0.5, 0.3], [12.6, 1.2, 0.7, 0.36], [9.3, 1.2, 0.5, 0.36], [7.6, 0.64, 0.42, 0.26], [13.9, 1.0, 0.6, 0.4], [10.1, 1.75, 0.34, 0.24]] as const) z.hatch('top', s, t, w, h);
  z.vent('top', 11.2, 1.2, 0.4, 0.26, 8); z.vent('top', 13.2, 0.62, 0.34, 0.24, 7); z.vent('side', 7.0, 0.5, 0.36, 0.14, 7); z.vent('side', 13.1, -0.2, 0.3, 0.16, 6); z.vent('side', 5.6, 0.32, 0.3, 0.05, 9);
  for (const [s, t, w, h] of [[2.45, 0, 0.5, 0.3], [3.3, -0.16, 0.6, 0.34], [4.7, -0.2, 0.6, 0.3], [5.6, -0.3, 0.4, 0.3], [8.5, -0.6, 0.7, 0.3], [9.4, -0.3, 0.4, 0.26], [11.0, -0.5, 0.9, 0.34], [12.4, -0.2, 0.7, 0.34], [14.0, -0.1, 0.5, 0.3], [4.0, 0.3, 0.3, 0.18]] as const) z.hatch('side', s, t, w, h);
  for (const [s, t, w, h] of [[3.0, 0.16, 0.5, 0.22], [7.8, 1.0, 0.7, 0.44], [8.9, 1.0, 0.8, 0.5], [12.6, 1.0, 0.9, 0.6], [13.8, 1.0, 0.8, 0.6], [9.6, 0.2, 0.6, 0.3], [12.2, 0.2, 0.6, 0.3]] as const) z.hatch('bottom', s, t, w, h);
  z.hatch('bottom', 11.0, 1.3, 1.4, 0.36, { round: 0.02, tint: 0.35 }); z.hatch('bottom', 4.92, 0.13, 1.55, 0.26, { round: 0.02, tint: 0.35 });
  for (const c of ['top', 'bottom'] as const) {
    const W = wing.span; for (const p of [0.075, 0.24, 0.5, 0.77]) z.line(c, [at(wing, 0.1, p), at(wing, W, p)], { rivets: 0.05 }); const ds = [0.15, 0.7, 1.25, 1.78, 2.4, 3.2]; for (const [i, d] of ds.entries()) { z.line(c, [at(wing, d, 0.0), at(wing, d, 0.77)], { rivets: 0.05 }); const e = ds[i + 1]; if (e) for (const [a, b] of [[0.075, 0.24], [0.24, 0.5], [0.5, 0.77], [0.77, 1]] as const) if (r() > 0.2) z.tint(c, [at(wing, d, a), at(wing, e, a), at(wing, e, b), at(wing, d, b)]); }
    for (const [d, p] of [[0.45, 0.36], [1.0, 0.63], [1.5, 0.36], [2.1, 0.62], [2.8, 0.38]] as const) { const [s, t] = at(wing, d, p); z.hatch(c, s, t, 0.3, 0.2, { round: 0.08 }); }
    z.line(c, [at(tail, 0.1, 0.1), at(tail, 2.1, 0.12)], { rivets: 0.05 }); z.line(c, [at(tail, 0.1, 0.72), at(tail, 2.1, 0.7)], { rivets: 0.05 }); for (const d of [0.12, 0.8, 1.5]) z.line(c, [at(tail, d, 0.1), at(tail, d, 0.72)], { rivets: 0.05 });
    z.stroke(c, [at(wing, 0.35, 0.28), at(wing, 0.35, 0.74), at(wing, 1.7, 0.74)], ink, 0.02); z.mark(c, ...at(wing, 1.1, 0.8), 0.24, 2, ink); z.mark(c, ...at(wing, 2.5, 0.8), 0.2, 2, ink); z.mark(c, 9.0, 0.7, 0.3, 3, ink); z.mark(c, 12.0, 1.55, 0.24, 2, ink);
    z.streaks(c, 90, [7, 15], [0.1, 5.1], [0.3, 1.8], [0.05, 0.26], [0.02, 0.1]);
    z.paint(c, [[-0.1, 0], [-0.1, 0.8], [2.05, 0.8], [2.05, 0]], '#7f898f', 0.5);
  }
  z.paint('side', [[-0.1, 1], [-0.1, -1], [2.05, -1], [2.05, 1]], '#7f898f', 0.5); for (const c of ['top', 'side', 'bottom'] as const) z.line(c, [[2.05, -1], [2.05, 1]], { rivets: 0.04 });
  z.paint('top', [[2.1, 0], [2.1, 0.2], [3.1, 0.3], [3.4, 0.46], [3.4, 0]], '#565f64', 0.5); z.paint('side', [[2.1, 0.33], [3.1, 0.45], [3.4, 0.5], [3.4, 1.1], [2.1, 1.1]], '#565f64', 0.5);
  // bare metal round the hot end
  for (const c of ['top', 'bottom', 'side'] as const) z.paint(c, c === 'side' ? [[14.0, 1.1], [14.0, -1.1], [15.45, -1.1], [15.45, 1.1]] : [[14.0, 0.36], [14.0, 1.5], [15.45, 1.5], [15.45, 0.36]], '#8b8782', 0.04);
  for (const s of [14.35, 14.7, 15.02]) for (const c of ['top', 'bottom', 'side'] as const) z.line(c, c === 'side' ? [[s, 1.1], [s, -1.1]] : [[s, 0.36], [s, 1.5]], { rivets: 0.035 });
  const F = (d: number, c: number): P2 => { const q = fin.rib(d); return [q.s + c * q.c, d]; }; for (const c of [0.1, 0.36, 0.72]) z.line('fin', [F(0.1, c), F(2.55, c)], { rivets: 0.05 }); for (const d of [0.45, 1.05, 1.7, 2.3]) { z.line('fin', [F(d, 0), F(d, 0.72)], { rivets: 0.05 }); z.tint('fin', [F(d, 0.1), F(d + 0.5, 0.1), F(d + 0.5, 0.36), F(d, 0.36)]); z.tint('fin', [F(d, 0.36), F(d + 0.6, 0.36), F(d + 0.6, 0.72), F(d, 0.72)]); }
  z.paint('fin', [F(2.42, -0.1), F(2.42, 1.1), F(3, 1.1), F(3, -0.1)], '#6f797f', 0.5); z.line('fin', [F(2.42, 0), F(2.42, 1)]); z.mark('fin', ...F(1.5, 0.3), 0.6, 1, '#6b757b', 0.13); z.mark('fin', ...F(1.15, 0.32), 0.5, 1, '#6b757b', 0.05); z.mark('fin', ...F(0.7, 0.4), 0.3, 3, ink, 0.012);
  for (const [s, t, w, n, c] of [[3.0, 0.1, 0.3, 4, ink], [5.2, 0.2, 0.24, 3, '#7b2a20'], [6.4, -0.3, 0.3, 2, ink], [8.2, -0.3, 0.3, 3, ink], [10.4, -0.2, 0.26, 2, '#7b2a20'], [12.0, 0.1, 0.3, 2, ink], [13.4, 0.2, 0.2, 3, ink]] as const) z.mark('side', s, t, w, n, c, 0.012);
  z.streaks('side', 90, [2, 15], [-0.9, 0.8], [0.3, 2], [0.05, 0.28], [0.02, 0.1]); z.streaks('bottom', 90, [4, 15], [0, 1.7], [0.6, 3.4], [0.1, 0.5], [0.02, 0.13]);
  return z;
}
