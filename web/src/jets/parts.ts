import { add, clamp, cross, mix, random, smooth, steps, sub, unit, type Builder, type P2, type V3 } from './geo';
import { flat } from './materials';

/** Colour with roughness and metalness, for everything that is not painted skin. */
export const use = (b: Builder, hex: string, rough: number, metal = 0, glow = 0): void => { b.color = flat(hex); b.data = [rough, metal, glow]; };
export const lamp = (b: Builder, hex: string, power: number): void => { b.color = flat(hex); b.data = [-power, 0, 0]; };

/** Wheel with its axle along x. */
export function wheel(b: Builder, c: V3, R: number, w: number, seg = 40): void {
  const turn = (prof: P2[], hard?: number[]): void => { const cut = [0, ...(hard ?? []), prof.length - 1]; for (let k = 0; k < cut.length - 1; k++) { const a = cut[k]!; b.grid(cut[k + 1]! - a + 1, seg + 1, (i, j) => { const q = prof[a + i]!, t = (j / seg) * Math.PI * 2; return [c[0] + q[0], c[1] + Math.cos(t) * q[1], c[2] + Math.sin(t) * q[1]]; }, { wrap: true }); } };
  const h = w / 2, r = R * 0.6, tyre: P2[] = [[-h * 0.62, r]];
  for (let i = 0; i <= 14; i++) { const a = mix(-1, 1, i / 14) * 1.35, g = Math.abs(i - 7) === 2 || i === 7 ? 0.985 : 1; tyre.push([Math.sin(a) * h * 1.02, (r + (R - r) * Math.cos(a * 0.98) ** 0.42) * g]); } tyre.push([h * 0.62, r]);
  use(b, '#141414', 0.86); turn([...tyre].reverse());
  use(b, '#8d9091', 0.45, 0.6); turn([[-h * 0.62, r], [-h * 0.66, r * 0.93], [-h * 0.34, r * 0.86], [-h * 0.2, r * 0.45], [-h * 0.5, r * 0.36], [-h * 0.55, r * 0.05]], [1, 2]); turn([[h * 0.55, r * 0.05], [h * 0.5, r * 0.36], [h * 0.2, r * 0.45], [h * 0.34, r * 0.86], [h * 0.66, r * 0.93], [h * 0.62, r]], [3, 4]);
  use(b, '#1a1b1c', 0.7, 0.4); for (let i = 0; i < 8; i++) { const a = (i / 8) * Math.PI * 2, y = c[1] + Math.cos(a) * r * 0.66, z = c[2] + Math.sin(a) * r * 0.66; b.tube([[c[0] - h * 0.42, y, z], [c[0] + h * 0.42, y, z]], r * 0.11, 8); }
}

/** Undercarriage leg from the airframe down to its wheels. `ground` is the height of the runway. */
export function leg(b: Builder, top: V3, foot: V3, o: { R: number; w: number; r: number; twin?: number; side?: number; brace?: V3; side2?: V3; lamp?: boolean; fork?: boolean }): void {
  const d = sub(foot, top), at = (t: number): V3 => add(top, d, t), R = o.r, off = o.side ?? 0;
  use(b, '#c9cbc8', 0.42, 0.05); b.tube([at(0), at(0.02), at(0.6), at(0.6), at(0.64)], (t) => (t > 0.74 ? R * 1.18 : R), 16);
  use(b, '#e4e6e8', 0.12, 1); b.tube([at(0.6), at(0.9)], R * 0.68, 14);
  use(b, '#c9cbc8', 0.42, 0.05); b.tube([at(0.86), at(1.02)], R * 0.95, 14);
  // torque links
  for (const s of [-1, 1]) { const k = R * 3.6; b.tube([add(at(0.58), [s * R * 0.5, 0, R]), add(at(0.76), [s * R * 0.12, 0, k]), add(at(0.92), [s * R * 0.5, 0, R])], R * 0.24, 6); }
  use(b, '#16171a', 0.5); b.tube([add(at(0.02), [R * 0.9, 0, -R]), add(at(0.35), [R * 1.1, 0, -R * 0.8]), add(at(0.62), [R * 1.5, 0, -R * 1.5]), add(at(0.94), [R * 0.9, 0, -R * 0.9])], R * 0.12, 6); b.tube([add(at(0.02), [-R * 0.8, 0, -R]), add(at(0.5), [-R * 1.05, 0, -R * 0.7]), add(at(0.93), [-R * 1.0, 0, -R * 0.7])], R * 0.09, 6);
  use(b, '#b9bcba', 0.45, 0.1); for (const e of [o.brace, o.side2]) if (e) { b.tube([at(0.5), e], R * 0.52, 10); b.tube([add(at(0.47), [0, 0, 0]), add(at(0.53), [0, 0, 0])], R * 1.3, 12); }
  const axle = o.twin ?? 0;
  if (axle) { b.tube([add(foot, [-axle - 0.02, 0, 0]), add(foot, [axle + 0.02, 0, 0])], R * 0.55, 10); for (const s of [-1, 1]) wheel(b, add(foot, [s * axle, 0, 0]), o.R, o.w); }
  else if (o.fork) { for (const s of [-1, 1]) b.tube([at(0.93), add(at(0.95), [s * (o.w * 0.72), 0, 0.0]), add(foot, [s * (o.w * 0.72), 0, 0])], R * 0.42, 8); b.tube([add(foot, [-o.w * 0.8, 0, 0]), add(foot, [o.w * 0.8, 0, 0])], R * 0.4, 8); wheel(b, foot, o.R, o.w); }
  else { b.tube([foot, add(foot, [off * 1.35, 0, 0])], R * 0.6, 10); wheel(b, add(foot, [off, 0, 0]), o.R, o.w); }
  if (o.lamp) { use(b, '#8d9091', 0.4, 0.6); const p = add(at(0.36), [0, 0, -R * 2.4]); b.lathe(p[0], p[1], [[p[2] + 0.07, 0.005], [p[2] + 0.05, 0.045], [p[2], 0.066]], 16, { flip: true }); lamp(b, '#fff2d8', 60); b.lathe(p[0], p[1], [[p[2] + 0.012, 0.06], [p[2] + 0.004, 0.001]], 16, {}); }
}

/** Dark box behind a wheel door, open at the bottom. */
export function well(b: Builder, x0: number, x1: number, s0: number, s1: number, y0: number, y1: number): void {
  use(b, '#aeb2a6', 0.7); const c: V3 = [(x0 + x1) / 2, (y0 + y1) / 2, (s0 + s1) / 2], q = (a: V3, d: V3, e: V3, f: V3): void => { const m = b.count; b.quad(a, d, e, f, c); for (let i = m; i < b.count; i++) for (let k = 0; k < 3; k++) b.nor[i * 3 + k]! *= -1; };
  q([x0, y1, s0], [x1, y1, s0], [x1, y1, s1], [x0, y1, s1]); q([x0, y0, s0], [x1, y0, s0], [x1, y1, s0], [x0, y1, s0]); q([x0, y0, s1], [x1, y0, s1], [x1, y1, s1], [x0, y1, s1]);
  if (x0 > 0.001) q([x0, y0, s0], [x0, y1, s0], [x0, y1, s1], [x0, y0, s1]); q([x1, y0, s0], [x1, y1, s0], [x1, y1, s1], [x1, y0, s1]);
  use(b, '#8f958c', 0.6); for (let i = 1; i < 6; i++) { const s = mix(s0, s1, i / 6); b.tube([[Math.max(x0, 0.0), y1 - 0.03, s], [x1 - 0.02, y1 - 0.03, s], [x1 - 0.02, y0 + 0.06, s]], 0.014, 5, false); }
  use(b, '#1d1f22', 0.5); for (let i = 0; i < 3; i++) { const x = mix(x0, x1, 0.25 + 0.25 * i); b.tube([[x, y1 - 0.06, s0 + 0.03], [x + 0.02, y1 - 0.09, (s0 + s1) / 2], [x, y1 - 0.05, s1 - 0.03]], 0.011, 5, false); }
}

/** Seat with a pilot. `h` is the eye point. */
export function crew(b: Builder, h: V3, o: { helmet?: string; suit?: string; visor?: string; lean?: number } = {}): void {
  const [x, y, s] = h, lean = o.lean ?? 0.3, back = (d: number, up: number): V3 => [x, y + up, s + d + up * lean];
  // seat
  use(b, '#1c1e20', 0.65); const slab = (w: number, s0: number, s1: number, u0: number, u1: number): void => { b.block([[x - w, ...(back(s0, u0).slice(1) as P2)], [x + w, ...(back(s0, u0).slice(1) as P2)], [x + w, ...(back(s1, u0).slice(1) as P2)], [x - w, ...(back(s1, u0).slice(1) as P2)], [x - w, ...(back(s0, u1).slice(1) as P2)], [x + w, ...(back(s0, u1).slice(1) as P2)], [x + w, ...(back(s1, u1).slice(1) as P2)], [x - w, ...(back(s1, u1).slice(1) as P2)]] as V3[]); };
  slab(0.23, 0.19, 0.36, -0.85, -0.02); slab(0.15, 0.17, 0.38, -0.02, 0.17); use(b, '#2b2d2a', 0.8); slab(0.11, 0.12, 0.2, -0.08, 0.12); slab(0.2, 0.13, 0.22, -0.8, -0.15);
  use(b, '#8b8f92', 0.35, 0.8); for (const k of [-1, 1]) b.tube([add(back(0.37, -0.85), [k * 0.13, 0, 0]), add(back(0.37, 0.2), [k * 0.13, 0, 0])], 0.022, 8);
  use(b, '#c8a51a', 0.5); for (const k of [-1, 1]) b.tube([add(back(0.24, 0.17), [k * 0.03, 0, 0]), add(back(0.2, 0.225), [k * 0.05, 0, 0]), add(back(0.24, 0.17), [k * 0.09, 0, 0])], 0.008, 6);
  // body
  use(b, o.suit ?? '#4a4d38', 0.9); b.ball(back(0.05, -0.42), [0.2, 0.27, 0.13], 18); b.ball(back(0.06, -0.24), [0.23, 0.1, 0.11], 16);
  for (const k of [-1, 1]) { b.tube([add(back(0.05, -0.23), [k * 0.2, 0, 0]), add(back(-0.02, -0.5), [k * 0.27, 0, 0]), add(back(-0.27, -0.58), [k * 0.2, 0, 0])], (t) => 0.062 - t * 0.018, 10); b.tube([add(back(-0.02, -0.68), [k * 0.1, 0, 0]), add(back(-0.42, -0.62), [k * 0.13, 0, 0]), add(back(-0.72, -0.85), [k * 0.13, 0, 0])], 0.08, 10); }
  use(b, '#20221f', 0.8); for (const k of [-1, 1]) b.tube([add(back(-0.02, -0.17), [k * 0.1, 0, 0]), add(back(-0.1, -0.35), [k * 0.08, 0, 0]), add(back(-0.1, -0.6), [k * 0.03, 0, 0])], 0.02, 6);
  use(b, '#2f312d', 0.85); b.tube([back(0.05, -0.2), back(0.02, -0.08)], 0.06, 10);
  // helmet, visor, mask, hose
  use(b, o.helmet ?? '#d9d8d0', 0.28); b.ball([x, y + 0.035, s + 0.045], [0.127, 0.14, 0.15], 24); for (const k of [-1, 1]) b.ball([x + k * 0.112, y - 0.015, s + 0.05], [0.032, 0.062, 0.06], 12);
  use(b, o.visor ?? '#0a0b0d', 0.07, 0.15); b.grid(13, 17, (i, j) => { const a = mix(0.95, 1.72, i / 12), t = mix(-1.25, 1.25, j / 16); return [x + Math.sin(a) * Math.sin(t) * 0.133, y + 0.03 + Math.cos(a) * 0.142, s + 0.04 - Math.sin(a) * Math.cos(t) * 0.158]; }, { flip: true });
  use(b, '#26282a', 0.6); b.ball([x, y - 0.075, s - 0.1], [0.05, 0.055, 0.055], 12); b.tube([[x, y - 0.1, s - 0.13], [x + 0.02, y - 0.2, s - 0.14], [x + 0.09, y - 0.32, s - 0.1], [x + 0.14, y - 0.45, s + 0.02]], 0.021, 8);
}

/** Floor, side consoles, instrument panel, hood and gunsight around an eye point. */
export function cockpit(b: Builder, h: V3, o: { w: number; front: number; aft: number; floor: number; sill: number; /** width at the front as a share of w */ nose?: number; screens?: boolean; sight?: boolean; color?: string }): void {
  const [x, y, s] = h, w = o.w, f = s - o.front, r = s + o.aft, tub = o.color ?? '#3b3f41', g = o.nose ?? 1;
  use(b, tub, 0.75); b.grid(2, 5, (i, j) => { const q = ([[-w, o.sill], [-w * 0.92, o.floor], [0, o.floor], [w * 0.92, o.floor], [w, o.sill]] as P2[])[j]!; return [x + q[0] * (i ? 1 : g), q[1], i ? r : f]; });
  b.quad([x - w, o.floor, r], [x + w, o.floor, r], [x + w, o.sill + 0.02, r + 0.02], [x - w, o.sill + 0.02, r + 0.02], [x, y, r + 1]); b.quad([x - w * g, o.floor, f], [x + w * g, o.floor, f], [x + w * g, o.sill, f], [x - w * g, o.sill, f], [x, y, f - 1]);
  use(b, '#232527', 0.6); for (const k of [-1, 1]) { const c = x + k * (w - 0.075); b.block([[c - 0.075, o.floor, f + 0.2], [c + 0.075, o.floor, f + 0.2], [c + 0.075, o.floor, r - 0.2], [c - 0.075, o.floor, r - 0.2], [c - 0.075, y - 0.4, f + 0.2], [c + 0.075, y - 0.4, f + 0.2], [c + 0.075, y - 0.46, r - 0.2], [c - 0.075, y - 0.46, r - 0.2]]); use(b, '#777b7d', 0.5, 0.3); for (let i = 0; i < 9; i++) b.box([c - 0.045 + 0.045 * (i % 3), y - 0.405, f + 0.32 + 0.13 * Math.floor(i / 3)], [c - 0.025 + 0.045 * (i % 3), y - 0.375, f + 0.34 + 0.13 * Math.floor(i / 3)]); use(b, '#232527', 0.6); }
  const p = s - 0.62, top = y - 0.16; use(b, '#1b1d1f', 0.7); b.block([[x - w, top - 0.42, p - 0.02], [x + w, top - 0.42, p - 0.02], [x + w, top - 0.42, p + 0.06], [x - w, top - 0.42, p + 0.06], [x - w * 0.86, top, p - 0.12], [x + w * 0.86, top, p - 0.12], [x + w * 0.86, top, p - 0.04], [x - w * 0.86, top, p - 0.04]]);
  use(b, '#0f1011', 0.95); b.grid(5, 13, (i, j) => { const a = mix(-1, 1, j / 12), t = i / 4; return [x + a * w * 0.9 * mix(1, g, t * t), top + 0.055 * (1 - a * a) - t * 0.05 + 0.012, mix(p + 0.0, f + 0.05, t)]; }, { flip: true });
  if (o.screens) for (const [i, c] of ['#0e2a1c', '#11241f', '#0e2a1c'].entries()) { lamp(b, c, 1.2); const cx = x + (i - 1) * w * 0.5; b.quad([cx - 0.075, top - 0.25, p + 0.034], [cx + 0.075, top - 0.25, p + 0.034], [cx + 0.075, top - 0.09, p - 0.004], [cx - 0.075, top - 0.09, p - 0.004], [cx, top, p - 1]); }
  else { for (let i = 0; i < 8; i++) { const cx = x + ((i % 4) - 1.5) * w * 0.42, cy = top - 0.1 - 0.14 * Math.floor(i / 4), z = p + 0.018 + 0.08 * ((top - cy) / 0.42); use(b, '#9b9c98', 0.4, 0.4); b.lathe(cx, cy, [[z - 0.01, 0.052], [z + 0.012, 0.052], [z + 0.012, 0.043]], 16, { flip: true }); use(b, '#060707', 0.15); b.lathe(cx, cy, [[z + 0.006, 0.043], [z + 0.007, 0.0005]], 16); } }
  if (o.sight) { use(b, '#17181a', 0.5); b.box([x - 0.07, top + 0.03, p - 0.16], [x + 0.07, top + 0.1, p + 0.02]); use(b, '#5d7466', 0.06, 0.2); b.quad([x - 0.075, top + 0.1, p - 0.02], [x + 0.075, top + 0.1, p - 0.02], [x + 0.07, top + 0.24, p - 0.11], [x - 0.07, top + 0.24, p - 0.11], [x, top, p - 1]); }
  use(b, '#101112', 0.5); b.tube([[x, o.floor, s - 0.3], [x, y - 0.6, s - 0.31], [x, y - 0.5, s - 0.34]], 0.017, 8);
}

/** Closes the cockpit opening in front of and behind the tub, a hand's width below the skin. */
export function deck(b: Builder, c: { width: (s: number) => number }, over: (s: number, x: number) => number, s0: number, s1: number): void {
  use(b, '#17191a', 0.9); b.grid(9, 9, (i, j) => { const s = mix(s0, s1, i / 8), u = (j / 8) * 2 - 1, x = u * (c.width(s) + 0.03); return [x, over(s, Math.abs(x)) - 0.03 - 0.05 * (1 - u * u), s]; });
}

/** Air-to-air missile along z, nose at s. */
export function missile(b: Builder, x: number, y: number, s: number, o: { l?: number; r?: number; roll?: number; body?: string; slim?: boolean } = {}): void {
  const L = o.l ?? 2.9, r = o.r ?? 0.064, roll = o.roll ?? Math.PI / 4;
  use(b, o.body ?? '#cfd1cf', 0.42); b.lathe(x, y, [[s + 0.16, r], [s + 0.3, r * 1.01], [s + 0.31, r], [s + L * 0.34, r], [s + L * 0.342, r * 1.02], [s + L * 0.352, r * 1.02], [s + L * 0.354, r], [s + L * 0.985, r], [s + L, r * 0.86]], 20);
  use(b, '#15171a', 0.08, 0.3); b.lathe(x, y, Array.from({ length: 9 }, (_, i): P2 => { const a = (i / 8) * Math.PI / 2; return [s + 0.09 - Math.cos(a) * 0.09, Math.max(0.0005, Math.sin(a) * r * 0.86)]; }), 20); use(b, '#8f9294', 0.35, 0.8); b.lathe(x, y, [[s + 0.09, r * 0.86], [s + 0.16, r]], 20);
  use(b, '#0c0c0c', 0.9); b.lathe(x, y, [[s + L, r * 0.86], [s + L - 0.12, r * 0.45], [s + L - 0.13, 0.001]], 16);
  use(b, '#7c6a3c', 0.5); b.lathe(x, y, [[s + L * 0.45, r * 1.012], [s + L * 0.458, r * 1.012]], 20); use(b, '#6b3a2c', 0.5); b.lathe(x, y, [[s + L * 0.62, r * 1.012], [s + L * 0.63, r * 1.012]], 20);
  for (let i = 0; i < 4; i++) {
    const a = roll + (i * Math.PI) / 2, d: V3 = [Math.sin(a), Math.cos(a), 0], n: V3 = [d[1], -d[0], 0], c: V3 = [x, y, 0], at = (k: number, z: number): V3 => [c[0] + d[0] * k, c[1] + d[1] * k, z];
    use(b, '#b9bbb9', 0.4, 0.3); b.plate([at(r * 0.9, s + 0.34), at(r + (o.slim ? 0.09 : 0.15), s + 0.47), at(r + (o.slim ? 0.09 : 0.15), s + 0.5), at(r * 0.9, s + 0.52)], n, 0.008);
    use(b, '#cfd1cf', 0.45); b.plate([at(r * 0.9, s + L - 0.52), at(r + 0.2, s + L - 0.2), at(r + 0.2, s + L - 0.03), at(r * 0.9, s + L - 0.03)], n, 0.01);
  }
}

/** Glow of the turbine from the hub (0) to the rim (1): a ring, not a disc. */
export const hot = (t: number): number => 0.5 + 0.42 * Math.sin(Math.PI * clamp(t * 1.15 - 0.08)) ** 1.3;

/** Convergent-divergent round nozzle: petals outside, liner, flame holders and the last turbine stage inside. `bone` opens it. */
export function nozzle(b: Builder, x: number, y: number, s0: number, s1: number, r0: number, r1: number, o: { petals?: number; bone: number; depth?: number; tone?: string }): void {
  const n = o.petals ?? 15, per = 8, seg = n * per, rnd = random(Math.round(s0 * 100) + n), tone = flat(o.tone ?? '#6f6a66'), shade = Array.from({ length: n }, () => 0.75 + rnd() * 0.5), L = s1 - s0, home = b.bone, depth = o.depth ?? 1.7;
  const wgt = (s: number): number => smooth(0, 1, (s - s0 - L * 0.12) / (L * 0.88)), form = (t: number): number => mix(r0, r1, t) + (r0 - r1) * 0.5 * Math.sin(t * Math.PI);
  b.bone = o.bone;
  const shell = (inner: boolean): void => {
    const rows = 13; b.data = inner ? [0.62, 0.75, 0.34] : [0.46, 0.85, 0];
    b.grid(rows, seg + 1, (i, j) => {
      const t = i / (rows - 1), u = ((j % per) / per) * 2 - 1, a = ((j - per / 2) / seg) * Math.PI * 2, edge = Math.max(0, Math.abs(u) - 0.72) / 0.28, tip = 1 - 0.055 * Math.abs(u) ** 3;
      const r = inner ? mix(r0 * 0.9, r1 * 0.955, t) - r0 * 0.12 * Math.sin(t * Math.PI) - 0.008 * edge : form(t) + 0.004 - 0.02 * edge * smooth(0, 0.15, t) + (t < 0.06 ? 0.012 : 0), z = s0 + L * t * (t > 0.9 ? mix(1, tip, (t - 0.9) * 10) : 1);
      return [x + Math.sin(a) * r, y + Math.cos(a) * r, z];
    }, { wrap: true, flip: inner, weight: (i) => wgt(s0 + (L * i) / (rows - 1)), color: (i, j) => { const k = shade[Math.floor((j % seg) / per)]! * (inner ? 0.55 : mix(1.15, 0.7, i / (rows - 1))) * (j % per === 0 ? 0.35 : 1), t = i / (rows - 1), w = inner ? 0.2 : smooth(0.1, 0.9, t); return [tone[0] * k * mix(1.05, 0.92, w), tone[1] * k * mix(1, 0.86, w), tone[2] * k * mix(0.95, 0.9, w)]; } });
  };
  shell(false); shell(true);
  use(b, '#4a4643', 0.5, 0.8, 0.3); b.weight = 1; b.lathe(x, y, [[s1 - 0.012, r1 * 1.0], [s1 + 0.0, r1 * 0.985], [s1 - 0.012, r1 * 0.955]], seg); b.bone = home;
  use(b, '#5a5653', 0.5, 0.85); b.lathe(x, y, [[s0 - 0.1, r0 * 1.02], [s0 - 0.03, r0 * 1.03], [s0 + 0.03, r0 * 1.018], [s0 + 0.035, r0 * 0.99]], 64);
  // inside
  use(b, '#4d4640', 0.7, 0.6, 0.55); b.lathe(x, y, [[s0 - depth, r0 * 0.8], [s0 - depth * 0.6, r0 * 0.84], [s0 + 0.02, r0 * 0.9]], 48, { flip: true });
  use(b, '#4a4541', 0.6, 0.6, 0.86); const e = s0 - depth, spokes = 36; b.grid(7, spokes * 2 + 1, (i, j) => { const r = mix(0.16, 0.8, i / 6) * r0, a = ((j + i * 0.35) / (spokes * 2)) * Math.PI * 2; return [x + Math.sin(a) * r, y + Math.cos(a) * r, e + (j % 2) * 0.05]; }, { wrap: true, flip: true, data: (i) => [0.6, 0.6, hot(i / 6)], color: (_, j) => (j % 2 ? [0.012, 0.011, 0.01] : [0.11, 0.1, 0.09]) });
  b.lathe(x, y, [[e, r0 * 0.3], [e + depth * 0.2, r0 * 0.24], [e + depth * 0.42, r0 * 0.02]], 24); use(b, '#2a2624', 0.6, 0.6, 0.95);
  for (const k of [0.34, 0.58]) b.lathe(x, y, Array.from({ length: 9 }, (_, i): P2 => { const a = (i / 8) * Math.PI * 2; return [s0 - depth * 0.62 - Math.cos(a) * 0.03, r0 * k + Math.sin(a) * 0.016]; }), 40);
  for (let i = 0; i < 10; i++) { const a = (i / 10) * Math.PI * 2; b.tube([[x + Math.sin(a) * r0 * 0.2, y + Math.cos(a) * r0 * 0.2, s0 - depth * 0.62], [x + Math.sin(a) * r0 * 0.83, y + Math.cos(a) * r0 * 0.83, s0 - depth * 0.6]], 0.012, 5, false); }
}

/** Jet pipe seen through a plain hole. */
export function pipe(b: Builder, x: number, y: number, s: number, r: number, depth: number, sx = 1, sy = 1): void {
  use(b, '#5b5048', 0.55, 0.8, 0.45); b.lathe(x, y, [[s - depth, r * 0.92], [s - depth * 0.5, r * 0.95], [s, r]], 48, { flip: true, sx, sy });
  use(b, '#2f2a27', 0.6, 0.6, 0.85); b.grid(6, 61, (i, j) => { const q = mix(0.25, 0.93, i / 5) * r, a = ((j + i * 0.4) / 60) * Math.PI * 2; return [x + Math.sin(a) * q * sx, y + Math.cos(a) * q * sy, s - depth + (j % 2) * 0.04]; }, { wrap: true, flip: true, data: (i) => [0.6, 0.6, hot(i / 5)], color: (_, j) => (j % 2 ? [0.012, 0.011, 0.01] : [0.11, 0.1, 0.09]) });
  b.lathe(x, y, [[s - depth, r * 0.42], [s - depth * 0.75, r * 0.38], [s - depth * 0.35, r * 0.03]], 32, { sx, sy });
}

/** Streamlined body such as a drop tank: `form` 0..1 gives how full the ends are. */
export function pod(b: Builder, x: number, y: number, s0: number, s1: number, r: number, seg = 28, p = 0.62): void {
  const n = 28; b.lathe(x, y, Array.from({ length: n + 1 }, (_, i): P2 => { const t = i / n, u = 0.5 - 0.5 * Math.cos(t * Math.PI); return [mix(s0, s1, u), Math.max(0.001, r * Math.min(1, (1 - Math.abs(clamp((u - 0.36) / (u < 0.36 ? 0.36 : 0.64), -1, 1)) ** 2.3) ** p))]; }), seg);
}

/** Swept strut between a wing and a store. */
export function pylon(b: Builder, x: number, y0: number, y1: number, a: P2, z: P2, w: number): void {
  const n = 12; b.grid(2, n * 2 + 1, (i, j) => { const e = 1 - j / n, c = e * e, s0 = i ? z[0] : a[0], s1 = i ? z[1] : a[1], h = w * 1.9 * c ** 0.55 * (1 - c) ** 0.9; return [x - Math.sign(e || 1) * h, i ? y1 : y0, mix(s0, s1, c)]; }, { flip: y1 < y0 });
}

export const blade = (b: Builder, at: V3, h: number, c: number, dir: V3 = [0, 1, 0], sweep = 0.4, t = 0.014): void => { const side = unit(cross(dir, [0, 0, 1])), p = (u: number, s: number): V3 => add(add(at, dir, u), [0, 0, 1], s); b.plate([p(-0.02, 0), p(h, h * sweep), p(h, h * sweep + c * 0.55), p(-0.02, c)], side, t); };
export { steps };
