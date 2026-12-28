import { CITY_LEVEL, FIELD_END, FIELD_SIDE, riverGap } from './_landfield';

/** Lays out the city once on the processor: a street grid, blocks, buildings, lamps, cars. Everything comes from one seed. */

export const GRID_X = 110, GRID_Z = 84, EDGE = 165;                 // metres; streets start at the edge of the flight corridor
export const TURN = { x: -1705, z: -9000, a: 0.29 };                 // west of this line the grid is turned
export const CITY = { x0: -5600, z0: -14600, z1: 1300 };             // built-up area; the coast closes it on the east
export const GROUND = CITY_LEVEL;
/** Bridges over the river: z of the middle and half width. The last one crosses the river's mouth, along z. */
export const BRIDGES = [-4880, -6310, -8260, -10700] as const, DECK = 11, MOUTH = 800;
/** Kinds of wall. */
export const GLASS = 0, STONE = 1, RIBBON = 2, BRICK = 3, SHED = 4, FRAME = 5, PLANT = 6, CROWN = 7;

/** Smaller centres in the low quarters: x, z, radius, strength. */
const HUBS = [[-3300, -5200, 420, 0.4], [-4300, -7600, 380, 0.3], [-2500, -2300, 340, 0.3], [-3900, -1900, 460, 0.22], [-4700, -10900, 420, 0.26], [-2300, -700, 260, 0.2]] as const;

export const roadX = (i: number): number => (((i % 4) + 4) % 4 === 0 ? 15 : 9), roadZ = (i: number): number => (((i % 5) + 5) % 5 === 0 ? 13 : 7);

export interface CityPlan { boxes: Float32Array; rounds: Float32Array; lamps: Float32Array; cars: Float32Array; beacons: Float32Array; cranes: Float32Array }

/** `coast(z)` gives the shoreline's x; `ground` the land height, used only for lights on the far hills. */
export function planCity(coast: (z: number) => number, ground: (x: number, z: number) => number): CityPlan {
  let s = 20261;
  const r = (): number => { s = (s + 0x6d2b79f5) | 0; let t = Math.imul(s ^ (s >>> 15), 1 | s); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const pick = <T>(a: readonly T[]): T => a[(r() * a.length) | 0]!, span = (a: number, b: number): number => a + (b - a) * r();
  const boxes: number[] = [], rounds: number[] = [], lamps: number[] = [], cars: number[] = [], beacons: number[] = [], cranes: number[] = [];
  const box = (x: number, y: number, z: number, w: number, h: number, d: number, yaw: number, taper: number, seed: number, style: number, lit: number, tint: number, list = boxes): void => { list.push(x, y, z, yaw, w, h, d, taper, seed, style, lit, tint); };

  const ss = (a: number, b: number, x: number): number => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  /** How tall the city wants to be here: towers line both banks from the end of the runway on, tallest near z = -5500, then a long tail. */
  const core = (x: number, z: number): number => {
    const along = ss(-1500, -2900, z) * (1 - ss(-8800, -12500, z)) * (0.6 + 0.4 * Math.exp(-(((z + 5500) / 1500) ** 2)) + 0.12 * Math.sin(z / 610)), across = Math.exp(-((Math.max(0, Math.abs(x) - 150) / 820) ** 2));
    return Math.min(1, along * across * (0.74 + 0.34 * Math.sin(z / 390 + 1.4 * Math.sin(x / 330)) + 0.12 * Math.sin(x / 170 + z / 230)) + 0.34 * Math.exp(-(((z + 9300) / 1500) ** 2) - (((x + 2500) / 700) ** 2)) + HUBS.reduce((s, [hx, hz, r, k]) => s + k * Math.exp(-((x - hx) ** 2 + (z - hz) ** 2) / (r * r)), 0));
  };
  /** Ground a road or a house may use: neither water nor airfield. */
  const free = (x: number, z: number, gap = 12): boolean => riverGap(x, z) > gap && !(Math.abs(x) < FIELD_SIDE + 8 && z > FIELD_END - 8);

  const roof = (x: number, y: number, z: number, w: number, d: number, yaw: number, tall: number): void => {
    const c = Math.cos(yaw), sn = Math.sin(yaw), at = (u: number, v: number): [number, number] => [x + u * c + v * sn, z - u * sn + v * c];
    const [px, pz] = at(span(-0.12, 0.12) * w, span(-0.12, 0.12) * d); box(px, y, pz, w * span(0.3, 0.55), span(3, 6.5), d * span(0.3, 0.55), yaw, 1, r(), PLANT, 0, r());
    for (let i = 0, n = 1 + ((r() * 4) | 0); i < n; i++) { const [qx, qz] = at(span(-0.4, 0.4) * w, span(-0.4, 0.4) * d); box(qx, y, qz, span(2, 5), span(1.4, 3.2), span(2, 5), yaw, 1, r(), PLANT, 0, r()); }
    if (tall > 95 && r() < 0.4) box(x, y, z, 1.7, span(14, 46), 1.7, yaw, 0.2, r(), PLANT, 0, 0.2);
    if (tall > 125 && r() < 0.4) for (const [i, j] of r() < 0.5 ? [[-1, -1], [1, 1]] : [[-1, 1], [1, -1], [1, 1]]) { const [bx, bz] = at(i! * w * 0.47, j! * d * 0.47); beacons.push(bx, y + 2, bz, r()); }
  };

  const tower = (x: number, z: number, w: number, d: number, h: number, yaw: number): void => {
    w = Math.max(w, Math.min(h / 7, 52)); d = Math.max(d, Math.min(h / 8, 46)); h = Math.min(h, 330); const seed = r(), tint = r(), y = GROUND, kind = r(), lit = span(0.1, 0.34);
    if (kind < 0.4) {                                                    // glass, sometimes notched or tapering, with a crown
      const t = r();
      if (t < 0.3) { box(x, y, z, w, h, d, yaw, span(0.68, 0.9), seed, GLASS, lit, tint); roof(x, y + h, z, w * 0.7, d * 0.7, yaw, h); }
      else if (t < 0.62) { const k = span(0.72, 0.9); box(x, y, z, w, h * k, d, yaw, 1, seed, GLASS, lit, tint); box(x + span(-0.1, 0.1) * w, y + h * k, z, w * span(0.6, 0.82), h * (1 - k), d * span(0.6, 0.85), yaw, 1, seed, GLASS, lit, tint); roof(x, y + h, z, w * 0.6, d * 0.6, yaw, h); }
      else { box(x, y, z, w, h, d, yaw, 1, seed, GLASS, lit, tint); if (r() < 0.45) box(x, y + h, z, w * 0.96, span(5, 11), d * 0.96, yaw, 1, seed, CROWN, r() < 0.35 ? 1 : 0, tint); roof(x, y + h, z, w * 0.8, d * 0.8, yaw, h); }
    } else if (kind < 0.62) {                                             // stone, stepping back as it rises
      const n = 3 + ((r() * 3) | 0); let yy = y, ww = w * 1.1, dd = d * 1.1, left = h;
      for (let i = 0; i < n; i++) { const hh = i === n - 1 ? left : left * span(0.34, 0.52); box(x, yy, z, ww, hh, dd, yaw, 1, seed, STONE, lit, tint); yy += hh; left -= hh; if (i < n - 1) { ww *= span(0.68, 0.86); dd *= span(0.68, 0.86); } }
      if (r() < 0.5) { box(x, yy, z, ww * 0.7, ww * span(0.5, 1.1), dd * 0.7, yaw, 0.12, seed, CROWN, r() < 0.3 ? 1 : 0, tint); beacons.push(x, yy + ww * 0.8 + 6, z, r()); box(x, yy + ww * 0.4, z, 1.3, ww * 1.1, 1.3, yaw, 0.2, seed, PLANT, 0, 0.3); } else roof(x, yy, z, ww, dd, yaw, h);
    } else if (kind < 0.86) {                                             // concrete slab
      const thin = r() < 0.6 ? 0.52 : 0.8; box(x, y, z, w * 1.12, h, d * thin, yaw, 1, seed, RIBBON, lit, tint); if (r() < 0.5) box(x + w * 0.2, y, z, w * 0.24, h + 6, d * thin * 1.12, yaw, 1, seed, PLANT, 0, tint); roof(x, y + h, z, w, d * thin, yaw, h);
    } else if (kind < 0.95) {                                             // round
      box(x, y, z, w * 1.02, h, w * 1.02, yaw, r() < 0.4 ? 0.82 : 1, seed, GLASS, lit, tint, rounds); box(x, y + h, z, w * 0.5, span(4, 8), w * 0.5, yaw, 1, r(), PLANT, 0, r(), rounds); beacons.push(x, y + h + 9, z, r());
    } else {                                                              // going up, with its crane
      const k = span(0.55, 0.85); box(x, y, z, w, h * k * 0.8, d, yaw, 1, seed, GLASS, 0.05, tint); box(x, y + h * k * 0.8, z, w, h * k * 0.2, d, yaw, 1, seed, FRAME, 0.3, tint); box(x, y, z, w * 0.34, h * k + 9, d * 0.34, yaw, 1, seed, FRAME, 0, tint);
      const cx = x + (w * 0.5 + 3) * Math.cos(yaw), cz = z - (w * 0.5 + 3) * Math.sin(yaw); cranes.push(cx, y, cz, r() * 6.28, h * k + span(24, 38), span(46, 62)); beacons.push(cx, y + h * k + 34, cz, r());
    }
  };

  const block = (cx: number, cz: number, w: number, d: number, yaw: number): void => {
    const heart = core(cx, cz), c = Math.cos(yaw), sn = Math.sin(yaw), at = (u: number, v: number): [number, number] => [cx + u * c + v * sn, cz - u * sn + v * c];
    // Where the river or the airfield cuts a block, only the parts on dry ground are built on.
    if (![-1, 1].every((i) => [-1, 1].every((j) => free(cx + (i * w) / 2, cz + (j * d) / 2, 10)))) {
      for (let j = 0; j < 3; j++) for (let i = 0; i < 4; i++) { const [x, z] = at(((i + 0.5) / 4 - 0.5) * w, ((j + 0.5) / 3 - 0.5) * d); if (!free(x, z, 26) || r() < 0.25) continue; const h = Math.abs(x) < 170 ? span(4, 11) : span(6, 16 + 70 * heart); box(x, GROUND, z, (w / 4) * span(0.6, 0.94), h, (d / 3) * span(0.6, 0.94), yaw, 1, r(), pick([BRICK, STONE, SHED, RIBBON]), span(0.1, 0.35), r()); }
      return;
    }
    const low = Math.abs(cx) < 175;                                      // nothing tall under the flight path
    if (r() < 0.05 + 0.03 * (1 - heart)) return;                         // a square or a park
    const want = 11 + 26 * Math.min(1, heart * 5) + 235 * heart ** 1.25;
    if (!low && heart > 0.16 && r() < 0.3 + 0.6 * heart) {
      const h = want * Math.exp((r() + r() - 1) * 0.72) * (r() < 0.07 ? 1.42 : 1), pod = r() < 0.7;
      if (pod) box(cx, GROUND, cz, w * 0.96, span(9, 24), d * 0.96, yaw, 1, r(), pick([STONE, RIBBON, GLASS]), span(0.15, 0.45), r());
      if (r() < 0.42 && w > 70) { for (const e of [-1, 1]) { const [x, z] = at(e * w * 0.27, span(-0.08, 0.08) * d); tower(x, z, span(26, 33), span(27, 37), h * span(0.62, 1.12), yaw); } } else { const [x, z] = at(span(-0.14, 0.14) * w, 0); tower(x, z, span(34, 47), span(31, 43), h, yaw); }
      return;
    }
    // Rows of smaller buildings along the kerb, each with its own height and age.
    const mid = low ? 0 : Math.min(1, heart * 4), yard = cz > -2000 && Math.abs(cx) < 900 && r() < 0.6, n = yard ? 2 : Math.max(2, Math.round(w / span(mid > 0.4 ? 26 : 17, mid > 0.4 ? 40 : 30))), rows = yard ? 1 : mid > 0.6 ? 2 : r() < 0.75 ? 2 : 3;
    for (let j = 0; j < rows; j++) for (let i = 0, u = -w / 2; i < n; i++) {
      const ww = (w / n) * span(0.86, 1), dd = (d / rows) * span(0.66, 0.94), h = low ? span(5, 12) : yard ? span(6, 13) : Math.max(5, want * span(0.38, 1.15) * (r() < 0.12 ? 1.6 : 1)), v = (j + 0.5) * (d / rows) - d / 2, [x, z] = at(u + ww / 2, v + (j === 0 ? -1 : 1) * ((d / rows - dd) / 2) * (rows === 2 ? 1 : 0)); u += w / n;
      if (r() < 0.06) continue;
      const style = yard ? SHED : mid < 0.18 ? pick([BRICK, SHED, BRICK, STONE]) : pick([BRICK, STONE, RIBBON, BRICK, GLASS]); box(x, GROUND, z, ww, h, dd, yaw, 1, r(), style, span(0.08, 0.3), r());
      if (Math.abs(x) < 1600) for (let k = 0, m = yard ? 5 : r() < 0.6 ? 1 : 0; k < m; k++) box(x + span(-0.36, 0.36) * ww, GROUND + h, z + span(-0.36, 0.36) * dd, yard ? span(2, 6) : ww * span(0.15, 0.4), span(1.4, 3.2), yard ? span(2, 5) : dd * span(0.15, 0.4), yaw, 1, r(), PLANT, 0, r());
    }
  };

  const east = (z: number): number => Math.min(coast(z), coast(z - GRID_Z / 2), coast(z + GRID_Z / 2)) - 34;
  for (let j = Math.floor(CITY.z0 / GRID_Z); j < Math.ceil(CITY.z1 / GRID_Z); j++) {
    const z0 = j * GRID_Z + roadZ(j) + 4, z1 = (j + 1) * GRID_Z - roadZ(j + 1) - 4, cz = (z0 + z1) / 2;
    for (let i = -16; i < 12; i++) {
      const x0 = EDGE + i * GRID_X + roadX(i) + 4, x1 = EDGE + (i + 1) * GRID_X - roadX(i + 1) - 4;
      if (x0 < TURN.x + 45 || x1 > east(cz)) continue; block((x0 + x1) / 2, cz, x1 - x0, z1 - z0, 0);
    }
  }
  const ca = Math.cos(TURN.a), sa = Math.sin(TURN.a), turned = (u: number, v: number): [number, number] => [TURN.x + u * ca + v * sa, TURN.z - u * sa + v * ca];
  for (let j = -160; j < 160; j++) for (let i = -70; i < 40; i++) {
    const u0 = EDGE + i * GRID_X + roadX(i) + 4, u1 = EDGE + (i + 1) * GRID_X - roadX(i + 1) - 4, v0 = j * GRID_Z + roadZ(j) + 4, v1 = (j + 1) * GRID_Z - roadZ(j + 1) - 4;
    const ends = [turned(u0, v0), turned(u1, v0), turned(u0, v1), turned(u1, v1)]; if (ends.some(([x, z]) => x > TURN.x - 28 || x < CITY.x0 - 500 * Math.sin(z / 900) || z < CITY.z0 || z > CITY.z1)) continue;
    const [x, z] = turned((u0 + u1) / 2, (v0 + v1) / 2); block(x, z, u1 - u0, v1 - v0, TURN.a);
  }

  /** Cuts a straight road into the stretches that lie on free ground. */
  const stretches = (from: number, to: number, ok: (t: number) => boolean): [number, number][] => { const out: [number, number][] = []; let a = NaN; for (let t = from; t <= to + 30; t += 30) { const on = t <= to && ok(t); if (on && Number.isNaN(a)) a = t; if (!on && !Number.isNaN(a)) { if (t - 30 - a > 150) out.push([a, t - 30 - a]); a = NaN; } } return out; };
  const dry = (x: number, z: number): boolean => free(x, z, 14) && x < coast(z) - 18;

  // Street lamps: x, height, z, kind (0 warm, 1 white, 2 faint and far away).
  for (let i = -16; i < 9; i++) { const x = EDGE + i * GRID_X; if (x < TURN.x + 30) continue; const wide = roadX(i) + 1; for (let z = CITY.z1; z > CITY.z0; z -= 36) for (const e of [-1, 1]) if (dry(x + e * wide, z)) lamps.push(x + e * wide, GROUND + 9, z + (e > 0 ? 18 : 0), r() < 0.8 ? 0 : 1); }
  for (let z = -4500; z > -11300; z -= 27) for (const e of [-1, 1]) lamps.push(e * 154, GROUND + 5, z, r() < 0.85 ? 0 : 1);
  for (const z of BRIDGES) for (let x = -150; x <= 150; x += 30) for (const e of [-1, 1]) lamps.push(x, DECK + 8, z + e * 11, 1);
  for (let z = -3330; z <= -2780; z += 32) lamps.push(MOUTH - 11, DECK + 8, z, 1, MOUTH + 11, DECK + 8, z, 1);
  for (let z = CITY.z1 + 400; z > CITY.z0 - 300; z -= 27) if (riverGap(coast(z) - 7, z) > 6) lamps.push(coast(z) - 7, GROUND + 5.5, z, r() < 0.9 ? 0 : 1);
  for (let j = Math.floor(CITY.z0 / GRID_Z); j < CITY.z1 / GRID_Z; j++) for (let x = TURN.x + 50; x < 860; x += 40) if (dry(x, j * GRID_Z)) lamps.push(x, GROUND + 8, j * GRID_Z + roadZ(j) + 1, 0);
  for (let i = 0; i < 5200; i++) { const x = TURN.x - 20 - r() ** 1.2 * 4300, z = span(CITY.z0 - 1200, CITY.z1 + 500); lamps.push(x, GROUND + 8, z, r() < 0.8 ? 0 : 1); }
  for (let i = 0; i < 2600; i++) { const far = r() < 0.6, x = far ? 11200 + r() ** 2 * 3400 : span(-9000, 9000), z = far ? span(-24000, 3000) : -19400 - r() ** 2 * 4200, y = ground(x, z); if (y > 3) lamps.push(x, y + 8, z, 2); }

  // Cars: x or z of the lane, start, length, direction with axis (1, -1 along z; 2, -2 along x), random values for place and speed, height.
  const lane = (at: number, a: number, len: number, dir: number, gap: number, y = GROUND): void => { for (let i = 0, n = Math.floor(len / gap); i < n; i++) cars.push(at, a, len, dir, (i + r() * 0.8) / n, r(), y); };
  for (let i = -16; i < 7; i++) { const x = EDGE + i * GRID_X; if (x < TURN.x + 30) continue; const big = roadX(i) > 10, bank = i === 0 || i === -3; for (const [a, len] of stretches(CITY.z0, CITY.z1, (z) => dry(x, z))) for (const o of big ? [2.5, 6, 9.5] : [3]) for (const e of [-1, 1]) lane(x + e * o, a, len, -e, bank ? 90 : big ? 125 : 230); }
  for (let j = Math.floor(CITY.z0 / GRID_Z); j < CITY.z1 / GRID_Z; j++) { const big = roadZ(j) > 10; if (!big && r() < 0.45) continue; const z = j * GRID_Z; for (const [a, len] of stretches(TURN.x + 20, 900, (x) => dry(x, z))) for (const e of [-1, 1]) lane(z + e * 3, a, len, 2 * e, big ? 110 : 240); }
  for (const z of BRIDGES) for (const o of [2.5, 6]) { lane(z + o, -165, 330, 2, 36, DECK); lane(z - o, -165, 330, -2, 36, DECK); }
  for (const o of [2.5, 6]) { lane(MOUTH + o, -3390, 640, -1, 40, DECK); lane(MOUTH - o, -3390, 640, 1, 40, DECK); }
  return { boxes: new Float32Array(boxes), rounds: new Float32Array(rounds), lamps: new Float32Array(lamps), cars: new Float32Array(cars), beacons: new Float32Array(beacons), cranes: new Float32Array(cranes) };
}
