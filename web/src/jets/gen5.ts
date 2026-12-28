import type { Engine } from '../engine/engine';
import { cage, curve, facet, facetIndex, heightAt, mix, smooth, steps, Wing, type Corner, type P2, type Rib, type V3 } from './geo';
import { Canopy, Kit, type Jet } from './kit';
import { cockpit, crew, deck, lamp, leg, use, hot } from './parts';
import { Sheet } from './sheet';

/** About 2010: flat facets, aligned edges, everything hidden inside. */
export async function gen5(engine: Engine): Promise<Jet> {
  const k = new Kit(engine, 5, 10.9), { skin, parts } = k, L = 18.7, END = 16.2;
  // Half sections: crown, shoulder, slope, chine, under the chine, belly edge, keel.
  const rows: { s: number; p: Corner[] }[] = [
    { s: 0, p: [[0, 0.012, 1], [0.012, 0.009, 1], [0.018, 0.004, 0.5], [0.024, 0, 0.02], [0.018, -0.006, 0.5], [0.009, -0.011, 0.5], [0, -0.012, 1]] },
    { s: 0.25, p: [[0, 0.072, 1], [0.055, 0.06, 1], [0.105, 0.032, 0.5], [0.145, 0, 0.02], [0.112, -0.035, 0.5], [0.06, -0.068, 0.5], [0, -0.076, 1]] },
    { s: 0.8, p: [[0, 0.2, 1], [0.14, 0.175, 1], [0.27, 0.088, 0.5], [0.37, 0, 0.02], [0.29, -0.1, 0.5], [0.165, -0.19, 0.5], [0, -0.215, 1]] },
    { s: 1.7, p: [[0, 0.355, 1], [0.24, 0.31, 1], [0.46, 0.155, 0.5], [0.62, 0.005, 0.02], [0.51, -0.17, 0.5], [0.31, -0.34, 0.5], [0, -0.375, 1]] },
    { s: 3, p: [[0, 0.52, 1], [0.35, 0.46, 1], [0.67, 0.24, 0.5], [0.87, 0.02, 0.02], [0.76, -0.23, 0.5], [0.48, -0.5, 0.7], [0, -0.54, 1]] },
    { s: 4.5, p: [[0, 0.65, 1], [0.43, 0.59, 1], [0.82, 0.32, 0.5], [1.04, 0.04, 0.02], [0.93, -0.25, 0.7], [0.63, -0.61, 0.6], [0, -0.65, 1]] },
    { s: 5.9, p: [[0, 0.76, 1], [0.48, 0.7, 1], [0.9, 0.38, 0.5], [1.13, 0.06, 0.02], [1.02, -0.25, 0.6], [0.76, -0.67, 0.5], [0, -0.71, 1]] },
    { s: 7.2, p: [[0, 0.86, 1], [0.56, 0.8, 1], [1.17, 0.48, 0.5], [1.88, 0.08, 0.02], [1.06, -0.04, 0.5], [0.82, -0.7, 0.4], [0, -0.74, 1]] },
    { s: 8.3, p: [[0, 0.92, 1], [0.63, 0.86, 1], [1.32, 0.56, 0.5], [2.1, 0.1, 0.02], [1.2, -0.06, 0.4], [0.9, -0.72, 0.4], [0, -0.76, 1]] },
    { s: 9.4, p: [[0, 0.92, 1], [0.67, 0.87, 1], [1.4, 0.58, 0.5], [2.13, 0.1, 0.02], [1.97, -0.12, 0.3], [1.73, -0.72, 0.28], [0, -0.78, 1]] },
    { s: 11.5, p: [[0, 0.86, 1], [0.69, 0.82, 1], [1.42, 0.56, 0.5], [2.13, 0.1, 0.02], [1.97, -0.12, 0.3], [1.71, -0.7, 0.28], [0, -0.76, 1]] },
    { s: 13.5, p: [[0, 0.72, 1], [0.69, 0.69, 1], [1.38, 0.5, 0.5], [2.1, 0.1, 0.02], [1.92, -0.1, 0.3], [1.62, -0.58, 0.3], [0, -0.64, 1]] },
    { s: 15, p: [[0, 0.56, 1], [0.68, 0.545, 1], [1.32, 0.43, 0.5], [2.02, 0.09, 0.02], [1.85, -0.07, 0.3], [1.48, -0.42, 0.3], [0, -0.47, 1]] },
    { s: END, p: [[0, 0.43, 1], [0.66, 0.425, 1], [1.26, 0.37, 0.5], [1.94, 0.08, 0.02], [1.8, -0.045, 0.3], [1.36, -0.29, 0.3], [0, -0.33, 1]] },
  ];
  const cg = cage(rows, 0.34), body = (s: number): P2[] => facet(cg(s), 4, 6), chine = facetIndex(3, 4, 6);
  const under = (s: number, x: number): number => heightAt(body(s), x, false), over = (s: number, x: number): number => heightAt(body(s), x, true);
  // Engine boxes: whole loops from the slanted mouth back until the body has grown round them.
  const box = cage([
    { s: 6.35, p: [[1.17, 0.035, 0.05], [1.92, 0.035, 0.12], [1.76, -0.7, 0.18], [0.95, -0.78, 0.18]] },
    { s: 7.6, p: [[1.0, 0.04, 0.05], [1.955, 0.045, 0.08], [1.76, -0.725, 0.2], [0.8, -0.79, 0.2]] },
    { s: 8.6, p: [[0.8, 0.03, 0.05], [1.985, 0.05, 0.06], [1.755, -0.73, 0.24], [0.6, -0.793, 0.2]] },
    { s: 9.7, p: [[0.7, 0.0, 0.05], [2.0, -0.02, 0.06], [1.742, -0.725, 0.27], [0.4, -0.782, 0.2]] },
  ], 0.2);
  const nacelle = (s: number): P2[] => { const c = box(s), mid = (a: Corner, b: Corner): Corner => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 0]; const m = mid(c[3]!, c[0]!); return facet([m, c[0]!, c[1]!, c[2]!, c[3]!, m], 6, 6); };

  const wr: Rib = { x: 1.6, y: 0.075, s: 7.68, c: 7.55, t: 0.047 }, wt: Rib = { x: 6.42, y: -0.06, s: 12.68, c: 1.52, t: 0.045 }, wing = new Wing([wr, wt, { x: 6.6, y: -0.063, s: 13.02, c: 0.98, t: 0.045 }, { x: 6.74, y: -0.066, s: 13.36, c: 0.44, t: 0.05 }], 'wedge', { fillet: 0.42, under: 0.15, camber: 0.004, edge: 0.003 });
  const cant = 0.48, fx = (d: number): number => 1.48 + Math.sin(cant) * d, fy = (d: number): number => 0.24 + Math.cos(cant) * d, fin = new Wing([{ x: fx(0), y: fy(0), s: 11.75, c: 4.2, t: 0.055 }, { x: fx(2.72), y: fy(2.72), s: 14.35, c: 1.75, t: 0.045 }, { x: fx(2.95), y: fy(2.95), s: 14.85, c: 0.95, t: 0.045 }], 'wedge', { fillet: 0.16, edge: 0.003 });
  const tail = new Wing([{ x: 1.98, y: 0.04, s: 15.0, c: 3.05, t: 0.045 }, { x: 3.15, y: 0.02, s: 16.21, c: 2.42, t: 0.045 }, { x: 4.35, y: 0.0, s: 17.45, c: 0.98, t: 0.045 }, { x: 4.5, y: 0.0, s: 17.78, c: 0.45, t: 0.05 }], 'wedge', { edge: 0.003 });
  const canopy = new Canopy(3.0, 7.55, (s) => canTop(s), (s) => canW(s), over, 2.05), canTop = curveOf([[3.0, 0.54], [3.5, 0.86], [4.1, 1.13], [4.75, 1.27], [5.4, 1.27], [6.2, 1.13], [7.0, 0.95], [7.55, 0.86]]), canW = curveOf([[3.0, 0.07], [3.25, 0.25], [3.7, 0.41], [4.4, 0.5], [5.2, 0.52], [6.0, 0.47], [6.9, 0.3], [7.55, 0.08]]);

  k.both(() => {
    skin.loft([...steps(0.004, 0.5, 14, 0.8), ...steps(0.6, END, 104)], body, { hard: [chine] });
    k.intake(nacelle, 6.35, steps(6.45, 9.7, 24), { t: 0.016, depth: 3.4, rake: (x, y) => (x - 1.05) * 1.02 + (0.03 - y) * 0.42, reach: 2.6, closed: true, hard: [facetIndex(1, 6, 6), facetIndex(2, 6, 6)], tone: '#a9abaa', front: '#62676b', end: (p, t) => { const a = Math.atan2(p[0] - 1.4, p[1] + 0.36), q = smooth(0.2, 1, t); return [mix(p[0] - 0.75 * t * t, 0.72 + Math.sin(a) * 0.5, q), mix(p[1] + 0.25 * t * t, -0.08 + Math.cos(a) * 0.5, q)]; } });
    wing.build(skin, 1, [k.flap(wing, 0.64, 2.57, 0.78, (p, q) => -0.2 * p.roll * q + 0.3 * smooth(0.4, 1, p.gear)), k.flap(wing, 2.62, 4.52, 0.76, (p, q) => -0.36 * p.roll * q)], { span: 30, chord: 14 });
    fin.build(skin, 2, [k.flap(fin, 0.42, 2.5, 0.7, (p, q) => 0.4 * p.yaw * q)], { span: 20, chord: 12 });
    skin.bone = k.bone({ at: [2, 0.04, 16.75], axis: [1, 0, 0], turn: (p, q) => -0.42 * p.pitch - 0.16 * p.roll * q }, true); tail.build(skin, 1, [], { span: 18, chord: 12 }); capRoot(skin, tail); skin.bone = 0;
    // Tail booms that carry the tailplanes, reaching past the nozzles.
    const boom = cage([{ s: END - 0.35, p: [[1.24, 0.39, 0.3], [1.96, 0.085, 0.05], [1.8, -0.05, 0.4], [1.3, -0.3, 0.3]] }, { s: 17, p: [[1.36, 0.27, 0.3], [1.94, 0.07, 0.05], [1.8, -0.03, 0.4], [1.4, -0.16, 0.3]] }, { s: 17.75, p: [[1.72, 0.07, 0.3], [1.92, 0.045, 0.05], [1.88, 0.02, 0.4], [1.74, 0.0, 0.3]] }], 0.15);
    skin.data = [0, 0, 0]; const loop = (s: number): P2[] => { const c = boom(s), m: Corner = [(c[3]![0] + c[0]![0]) / 2, (c[3]![1] + c[0]![1]) / 2, 0]; return facet([m, ...c, m], 3, 5); }; skin.loft(steps(END - 0.35, 17.75, 12), loop, { closed: true, hard: [facetIndex(1, 3, 5), facetIndex(2, 3, 5)] });
    flatNozzle(k);
  });

  canopy.glass(k, 60, 22); const eye: V3 = [0, 0.93, 4.95];
  k.both(() => { use(parts, '#2b2e31', 0.45, 0.3); canopy.strap(parts, steps(3.03, 7.5, 34).map((s): P2 => [s, 0.985]), 0.055, 0.008); canopy.strap(parts, Array.from({ length: 10 }, (_, i): P2 => [6.35 + 0.18 * (i / 9), i / 9]), 0.06, 0.006); });
  cockpit(parts, eye, { w: 0.43, front: 1.35, aft: 0.95, floor: -0.12, sill: 0.62, nose: 0.62, screens: true, sight: true, color: '#33363a' }); crew(parts, eye, { helmet: '#3d4043', suit: '#3f4639', visor: '#0b0a08' });
  deck(parts, canopy, over, 3.02, 3.66); deck(parts, canopy, over, 5.88, 7.5); use(parts, '#2a2d30', 0.7); parts.block([[-0.36, 0.5, 5.5], [0.36, 0.5, 5.5], [0.14, 0.7, 7.1], [-0.14, 0.7, 7.1], [-0.34, 0.84, 5.55], [0.34, 0.84, 5.55], [0.12, 0.84, 7.05], [-0.12, 0.84, 7.05]]);

  const ground = -1.98, nose = k.swing([0, -0.45, 4.25], [1, 0, 0], 1.7, false), main = k.swing([1.5, -0.35, 11.75], [0, 0, 1], 1.45, true);
  k.both(() => {
    k.bay(0, 0.3, 3.3, 5.1, under, 0.62, [{ x0: 0, x1: 0.3, edge: 1, open: 1.55 }]);
    k.bay(0.95, 1.66, 11.1, 12.55, under, 0.7, [{ x0: 0.95, x1: 1.66, edge: 1, open: 1.75 }]);
    parts.bone = main; leg(parts, [1.42, -0.2, 11.8], [1.62, ground + 0.44, 11.8], { R: 0.44, w: 0.29, r: 0.075, side: 0.24, brace: [1.05, -0.35, 11.4], side2: [1.05, -0.35, 12.3] }); parts.bone = 0;
    lamp(parts, '#1fae5a', 2.5); const tp = wing.at(4.72, 0.02); parts.ball([tp[0], tp[1], tp[2] + 0.03], [0.05, 0.014, 0.06], 8);
    use(parts, '#8d9072', 0.5); for (const [s0, s1] of [[1.95, 2.5], [9.9, 10.5]] as const) { const e = (s: number, u: number): V3 => { const q = cg(s), a = q[2]!, c = q[3]!; const p = heightAt(body(s), mix(a[0], c[0], u), true); return [mix(a[0], c[0], u), p + 0.004, s]; }; const m = parts.count; parts.quad(e(s0, 0.35), e(s1, 0.35), e(s1, 0.62), e(s0, 0.62), [0, 0, (s0 + s1) / 2]); void m; }
  });
  parts.bone = nose; leg(parts, [0, -0.35, 4.3], [0, ground + 0.3, 4.42], { R: 0.3, w: 0.2, r: 0.06, fork: true, brace: [0, -0.5, 3.6], lamp: true }); parts.bone = 0;
  // Air data vanes.
  k.both(() => { use(parts, '#8c8f91', 0.3, 0.8); const p = body(1.15)[facetIndex(2, 4, 6)]!; parts.tube([[p[0] - 0.01, p[1], 1.2], [p[0] + 0.045, p[1] + 0.03, 1.17], [p[0] + 0.06, p[1] + 0.035, 1.02]], 0.009, 6); });

  return k.finish({
    sheet: paint(engine, wing, fin, tail), length: L, nozzles: [[-0.7, 0.05, 17.5], [0.7, 0.05, 17.5]], rails: [[-0.45, -1.0, 9.6], [0.45, -1.0, 9.6], [-2.1, -0.4, 9.2], [2.1, -0.4, 9.2]], tip: [6.7, -0.06, 13.5], ground, glass: { tint: '#2a1a07', amount: 0.36, f0: '#d9993c' }, pit: [5.2, 2.15, 0.43, 0.35],
    style: { metal: ['#6a6d70', '#808386', '#5d5f61'], metalRough: [0.36, 0.5], paintRough: [0.4, 0.56], paintMetal: 0.22, clearcoat: 0.1, wear: 0.12, grime: 0.24, oil: 0.22, wavy: 0.42, tape: 0.24, joint: 0.75, panelTone: 0.55, fade: 0.12, heat: { x: 0.68, y: 0.05, r: 1.0, a: 15.4, b: 17.9 } },
  });
}

const curveOf = (k: P2[]): ((s: number) => number) => curve(k, 0.4);

/** Closes the root of an all-moving tailplane. */
export function capRoot(b: Kit['skin'], w: Wing): void {
  const n = 12, base = b.count; for (let i = 0; i <= n; i++) { b.vertex(w.at(0, i / n), [-1, 0, 0], 1, [1, 0, 0]); b.vertex(w.at(0, -i / n), [-1, 0, 0], 1, [1, 0, 0]); }
  for (let i = 0; i < n; i++) { const a = base + i * 2; b.idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
}

/** Right-hand flat nozzle: ribbed flaps with a pointed edge above and below, side plates, and the duct in from the round engine. */
function flatNozzle(k: Kit): void {
  const { skin, parts } = k, x0 = 0.07, x1 = 1.3, a = 15.95, xm = (x0 + x1) / 2, edge = (x: number, l: number): number => l + 0.42 * (1 - Math.abs((x - xm) / ((x1 - x0) / 2)));
  const top = (t: number): number => mix(0.415, 0.165, t) + 0.05 * Math.sin(t * Math.PI), bot = (t: number): number => mix(-0.315, -0.07, t) - 0.045 * Math.sin(t * Math.PI), cols = 28, rows = 14;
  const up = k.bone({ at: [0, 0.38, 16.2], axis: [1, 0, 0], turn: (p) => 0.05 * p.power - 0.12 * p.pitch }, false), down = k.bone({ at: [0, -0.3, 16.2], axis: [1, 0, 0], turn: (p) => -0.05 * p.power - 0.12 * p.pitch }, false);
  for (const [bone, y, l, s] of [[up, top, 17.35, 1], [down, bot, 17.22, -1]] as const) {
    const w = (i: number): number => smooth(0, 0.35, i / rows);
    // The body narrows towards x1 a little, so the flap follows it.
    skin.bone = bone; skin.data = [0, 0, 0]; skin.grid(rows + 1, cols + 1, (i, j) => { const x = mix(x0, x1, j / cols), t = i / rows, e = edge(x, l); return [x, y(t) - s * 0.05 * smooth(0.6, 1, x / x1) * (1 - t), mix(a, e, t)]; }, { flip: s < 0, weight: (i) => w(i) });
    parts.bone = bone; use(parts, '#7a6f66', 0.55, 0.8, 0.2);
    parts.grid(rows + 1, cols * 2 + 1, (i, j) => { const x = mix(x0 + 0.03, x1 - 0.03, j / cols / 2), t = i / rows, e = edge(x, l), throat = 0.13 * Math.sin(Math.min(1, t * 1.5) * Math.PI) ** 1.5; return [x, y(t) - s * (0.05 * smooth(0.6, 1, x / x1) * (1 - t) + 0.045 * (1 - t * 0.85) + throat + (j % 8 === 0 ? 0.012 : 0)), mix(a + 0.05, e - 0.012, t)]; }, { flip: s > 0, weight: (i) => w(i), data: (i) => [0.55, 0.8, 0.5 * (1 - i / rows) ** 1.6] });
    skin.grid(2, cols + 1, (i, j) => { const x = mix(x0, x1, j / cols); return [x, y(1) - s * 0.007 * i, edge(x, l) - 0.004 * i]; }, { flip: s < 0, weight: () => 1 }); skin.bone = parts.bone = 0;
  }
  for (const [x, s] of [[x0, -1], [x1, 1]] as const) {
    const plate = (off: number, flip: boolean, b: typeof skin): void => b.grid(9, 7, (i, j) => { const t = i / 8, v = j / 6, z = mix(a, 17.3, t); return [x + off, mix(top(t) - 0.02, bot(t) + 0.02, v) * (s < 0 ? 1 : mix(0.86, 1, t)), z - 0.3 * Math.abs(v - 0.5) * t]; }, { flip });
    skin.data = [0, 0, 0]; plate(s * 0.004, s < 0, skin); use(parts, '#6f655d', 0.55, 0.8, 0.08); plate(-s * 0.03, s > 0, parts);
  }
  // Round to square duct, flame holder and turbine.
  use(parts, '#6a5c51', 0.6, 0.7, 0.6); parts.grid(15, 49, (i, j) => { const t = i / 14, u = (j / 48) * Math.PI * 2, c = Math.sin(u), d = Math.cos(u), q = 1 / Math.max(Math.abs(c) ** 5 + Math.abs(d) ** 5, 1e-3) ** 0.2, m = smooth(0.1, 0.95, t); return [mix(0.7, xm, m) + c * mix(0.46, 0.58 * q, m), mix(0.02, 0.05, m) + d * mix(0.46, 0.3 * q, m), mix(14.3, a + 0.12, t)]; }, { wrap: true, flip: true });
  use(parts, '#3a322c', 0.6, 0.6, 0.85); parts.grid(6, 73, (i, j) => { const r = mix(0.12, 0.46, i / 5), u = ((j + i * 0.5) / 72) * Math.PI * 2; return [0.7 + Math.sin(u) * r, 0.02 + Math.cos(u) * r, 14.32 + (j % 2) * 0.05]; }, { wrap: true, flip: true, color: (_, j) => (j % 2 ? [0.012, 0.011, 0.01] : [0.11, 0.1, 0.09]), data: (i) => [0.6, 0.6, hot(i / 5)] }); parts.lathe(0.7, 0.02, [[14.3, 0.2], [14.6, 0.16], [14.95, 0.01]], 24);
  for (const r of [0.2, 0.34]) parts.lathe(0.7, 0.02, Array.from({ length: 9 }, (_, i): P2 => { const u = (i / 8) * Math.PI * 2; return [15.0 - Math.cos(u) * 0.03, r + Math.sin(u) * 0.016]; }), 36);
}

function paint(engine: Engine, wing: Wing, fin: Wing, tail: Wing): Sheet {
  const base = '#66696a', z = new Sheet(engine.frame.quality.tier === 0 ? 1024 : 2048, 18.7, 6.85, 1.0, 2.0, 3.05, 5, base, 1), r = z.rnd, light = '#787d81', dark = '#575c60', bare = '#6b6864';
  /** Sawtooth across the airflow. */
  const saw = (s: number, t0: number, t1: number, n: number, h = 0.13): P2[] => Array.from({ length: n * 2 + 1 }, (_, i): P2 => [s + (i % 2 ? h : 0), mix(t0, t1, i / (n * 2))]);
  const door = (c: 'top' | 'bottom' | 'side', s0: number, s1: number, t0: number, t1: number, n: number, h = 0.13, v?: number): void => { const p = [...saw(s0, t0, t1, n, -h), ...saw(s1, t1, t0, n, h)]; z.tint(c, p, v); z.line(c, p, { close: true }); };
  const at = (w: Wing, d: number, c: number): P2 => { const q = w.rib(w === wing ? d + 0.42 : d); return [q.s + c * q.c, q.x]; };
  // radome and forebody
  for (const c of ['top', 'bottom', 'side'] as const) { const lo = c === 'side' ? -0.9 : 0, hi = c === 'side' ? 0.9 : 1.2; z.paint(c, [[-0.1, lo], ...saw(1.72, lo, hi, 5, 0.16), [-0.1, hi]], '#5a5f63'); z.line(c, saw(1.72, lo, hi, 5, 0.16)); for (const s of [2.65, 5.95]) z.line(c, saw(s, lo, hi, 5, 0.12)); }
  for (const s of [7.7, 9.35, 10.7, 12.1, 13.4, 14.6, 15.7]) { z.line('top', saw(s, 0, 2.05, 4)); z.line('side', saw(s, -0.85, 0.95, 4)); }
  for (const s of [8.0, 14.0, 15.3]) z.line('bottom', saw(s, 0, 1.9, 5));
  z.line('top', [[7.7, 0.62], [15.8, 0.62]]); z.line('top', [[8.6, 1.45], [12.1, 1.4], [15.6, 1.3]]); z.line('top', [[6.4, 1.18], [7.7, 1.2], [15.5, 1.96]], { thin: true });
  door('top', 9.8, 10.9, 0.12, 0.5, 2, 0.1); door('top', 11.4, 12.4, 0.1, 0.52, 2, 0.1, 0.8); door('top', 8.2, 9.0, 0.78, 1.3, 2, 0.1); door('top', 12.8, 13.9, 0.75, 1.25, 2, 0.1); door('top', 2.0, 2.5, 0.12, 0.36, 1, 0.08);
  // belly: main weapon bay, side bays, wheel doors
  door('bottom', 7.1, 10.85, 0.02, 0.62, 3, 0.17, 0.62); z.line('bottom', [[6.95, 0], [11.0, 0]]); door('bottom', 11.1, 12.55, 0.95, 1.66, 3, 0, 0.35); door('bottom', 3.3, 5.1, 0, 0.3, 2, 0, 0.6); door('bottom', 11.4, 13.4, 0.1, 0.72, 3, 0.13); door('bottom', 13.7, 14.9, 0.3, 1.1, 3, 0.12); door('bottom', 7.6, 10.6, 0.98, 1.5, 3, 0.15);
  door('side', 8.2, 10.55, -0.62, -0.16, 2, 0.14, 0.7); door('side', 2.95, 4.2, -0.28, -0.04, 2, 0.1); door('side', 4.6, 5.6, -0.46, -0.12, 2, 0.1); door('side', 12.7, 13.9, -0.42, -0.1, 2, 0.1);
  for (const [s, t] of [[2.2, -0.2], [3.4, 0.24], [6.2, 0.35], [11.4, 0.4], [11.9, -0.4]] as const) z.hatch('side', s, t, 0.17, 0.12, { round: 0.02 });
  for (const c of ['top', 'bottom'] as const) {
    const W = 4.4; for (const p of [0.1, 0.78]) z.line(c, [at(wing, 0.05, p), at(wing, W, p)]); z.line(c, [at(wing, 0.15, 0.1), at(wing, 0.15, 0.98)]); for (const [d, p, q] of [[1.1, 0.1, 0.78], [2.17, 0.0, 1], [3.2, 0.1, 0.77], [4.12, 0, 1]] as const) z.line(c, [at(wing, d, p), at(wing, d, q)]);
    for (const p of [0.33, 0.56]) z.line(c, [at(wing, 0.15, p), at(wing, 4.12, p)], { thin: true });
    // leading edge and trailing edge strips of absorbing material
    z.paint(c, [at(wing, 0, -0.02), at(wing, W, -0.05), at(wing, W, 0.13), at(wing, 0, 0.06)], light, 0.62); z.paint(c, [at(wing, 0.15, 0.965), at(wing, W, 0.9), at(wing, W, 1.1), at(wing, 0.15, 1.02)], light, 0.62);
    z.line(c, [at(tail, 0, 0.12), at(tail, 2.4, 0.16)]); z.line(c, [at(tail, 0, 0.88), at(tail, 1.2, 0.86), at(tail, 2.4, 0.72)]); z.line(c, [at(tail, 1.17, 0.13), at(tail, 1.17, 0.86)], { thin: true }); z.paint(c, [at(tail, 0, -0.02), at(tail, 2.55, -0.05), at(tail, 2.55, 0.15), at(tail, 0, 0.09)], light, 0.62);
    for (const [d, p] of [[0.6, 0.66], [1.6, 0.66], [2.7, 0.66], [3.6, 0.64]] as const) { const [s, t] = at(wing, d, p); z.hatch(c, s, t, 0.3, 0.14, { round: 0.01, skew: 0.3 }); }
    z.streaks(c, 46, [8.5, 14.8], [0.2, 5.8], [0.4, 2.0], [0.04, 0.2], [0.02, 0.09]); z.streaks(c, 26, [14, 16], [0.1, 1.9], [0.6, 1.8], [0.08, 0.3]);
    for (const [d, p] of [[0.8, 0.2], [2.4, 0.2], [3.3, 0.5]] as const) z.mark(c, ...at(wing, d, p), 0.24, 2, '#858a8e', 0.011);
    // hot section in bare alloy
    z.paint(c, [...saw(16.0, 0, 1.3, 4, 0.14), [18, 1.3], [18, 0]], bare, 0.06); for (let i = 1; i < 6; i++) z.line(c, [[16.3, 0.07 + i * 0.205], [17.7, 0.07 + i * 0.205]], { thin: true });
  }
  z.paint('side', [[16.02, 1], [18, 1], [18, -1], [16.02, -1]], bare, 0.06);
  const F = (d: number, c: number): P2 => { const q = fin.rib(d); return [q.s + c * q.c, d]; }; z.paint('fin', [F(0, -0.02), F(2.9, -0.05), F(2.9, 0.14), F(0, 0.07)], light, 0.62); z.paint('fin', [F(2.5, 0), F(2.5, 1), F(3, 1.1), F(3, -0.1)], light, 0.62);
  z.line('fin', [F(0.1, 0.11), F(2.5, 0.13)]); z.line('fin', [F(2.5, 0), F(2.5, 1)]); z.line('fin', [F(0.4, 0), F(0.4, 1)]); z.line('fin', [F(0.4, 0.4), F(2.5, 0.4)], { thin: true }); z.line('fin', [F(1.4, 0.12), F(1.4, 0.7)], { thin: true }); z.mark('fin', ...F(1.0, 0.5), 0.6, 1, '#83888c', 0.09); z.mark('fin', ...F(0.7, 0.5), 0.35, 2, '#83888c', 0.014);
  for (const [s, t, w, n] of [[3.3, -0.1, 0.25, 3], [6.0, 0.1, 0.3, 2], [9.0, 0.3, 0.3, 2], [12.4, 0.2, 0.25, 3], [5.0, 0.42, 0.2, 2]] as const) z.mark('side', s, t, w, n, '#83888c', 0.011);
  z.streaks('side', 60, [2, 15.5], [-0.75, 0.7], [0.4, 2.2], [0.04, 0.2], [0.02, 0.1]); z.streaks('bottom', 50, [5, 15], [0, 1.7], [0.6, 3], [0.06, 0.34], [0.02, 0.1]);
  for (const c of ['top', 'bottom'] as const) for (let i = 0; i < 9; i++) { const s = 7.5 + r() * 7, t = r() * 1.6; z.paint(c, [[s, t], [s + 0.3 + r() * 0.5, t], [s + 0.3 + r() * 0.5, t + 0.2 + r() * 0.2], [s, t + 0.25]], r() > 0.5 ? light : dark, 0.62); }
  return z;
}
