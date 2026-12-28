import * as THREE from 'three';
import type { Engine } from '../engine/engine';
import { Builder, clamp, mix, random, smooth, type P2 } from './geo';
import { clothMaterial, floorMaterial, occlusion, partsMaterial, rig, LAMP } from './materials';
import { leg, use } from './parts';

/** Right half of the outline seen from above: x, z. A tailless delta that nobody has seen. */
const EDGE: P2[] = [[0, -8.3], [0.75, -6.9], [1.35, -5.5], [6.85, 2.5], [7, 3.25], [3.7, 5.35], [2.35, 4.45], [0, 6.5]];

/** Distance to the outline (negative inside) and the way out of it. */
function outline(x: number, z: number, out: Float64Array): void {
  const ax = Math.abs(x), s = x < 0 ? -1 : 1; let best = 1e9, inside = false;
  for (let i = 0; i < EDGE.length - 1; i++) {
    const [px, pz] = EDGE[i]!, [qx, qz] = EDGE[i + 1]!, ex = qx - px, ez = qz - pz, t = clamp(((ax - px) * ex + (z - pz) * ez) / (ex * ex + ez * ez)), dx = ax - px - ex * t, dz = z - pz - ez * t, d = dx * dx + dz * dz;
    if (d < best) { best = d; out[1] = dx * s; out[2] = dz; }
    if (pz > z !== qz > z && ax < px + ((z - pz) / ez) * ex) inside = !inside;
  }
  const d = Math.sqrt(best), k = (inside ? -1 : 1) / Math.max(d, 1e-6); out[0] = inside ? -d : d; out[1]! *= k; out[2]! *= k;
}
/** Height of the hidden shape's upper side. */
function top(x: number, z: number, d: number): number {
  const ax = Math.abs(x), wing = 1.76 + 0.2 * smooth(0, 1.4, -d), g = (u: number, w: number): number => Math.exp(-(u * u) / (w * w));
  const along = smooth(-8.3, -3.6, z) * mix(1, 0.22, smooth(-0.5, 6.4, z)), body = 1.0 * along * (1 - smooth(0.2, 1.75, ax)), canopy = 0.42 * g(z + 4.3, 1.35) * g(ax, 0.5), intakes = 0.26 * g(ax - 1.3, 0.42) * smooth(-2.6, -1.9, z) * (1 - smooth(0, 4, z));
  return wing + body + canopy + intakes;
}

interface Sheet { nx: number; nz: number; p: Float32Array; q: Float32Array; rest: Float32Array }
/** Half width of the shape, and how far the cloth reaches past it: in places down to the floor, in places not. */
const lead = (z: number): number => clamp(1.35 + (z + 5.5) * 0.6875, 0.45, 6.9);
const spare = (z: number, side: number): number => { const g = (a: number, w: number): number => Math.exp(-(((z - a) / w) ** 2)); return 0.92 + 0.16 * Math.sin(z * 1.1 + (side > 0 ? 0.9 : 2.6)) + (side > 0 ? 1.15 * g(3.4, 1.7) + 0.25 * g(-5.5, 1.2) : 1.1 * g(-3.8, 1.5) + 0.5 * g(4.4, 1.4)); };
/** The flat pattern the cloth is cut to: x, z. */
const flat = (nx: number, nz: number): Float32Array => { const r = new Float32Array(nx * nz * 2); for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) { const u = (i / (nx - 1)) * 2 - 1, z = mix(-9.45 + 0.35 * u * u, 7.7 - 2.6 * Math.abs(u) ** 1.2, j / (nz - 1)), k = (j * nx + i) * 2; r[k] = u * (lead(z) + spare(z, u)); r[k + 1] = z; } return r; };

/** Drops the cloth for `steps` moments. Works in short slices so that the page keeps moving. */
async function drop(c: Sheet, steps: number, rounds: number, bend: number): Promise<void> {
  const { nx, nz, p, q, rest } = c, n = nx * nz, o = new Float64Array(3), pairs: number[] = [], L: number[] = [], K: number[] = [];
  // More cloth than needed along the hem: that is where folds come from.
  const slack = (a: number): number => { const u = Math.abs(((a % nx) / (nx - 1)) * 2 - 1), v = Math.abs((Math.floor(a / nx) / (nz - 1)) * 2 - 1); return 1.02 + 0.13 * smooth(0.7, 1, Math.max(u, v)); };
  const tie = (a: number, b: number, k: number): void => { pairs.push(a, b); L.push(Math.hypot(rest[a * 2]! - rest[b * 2]!, rest[a * 2 + 1]! - rest[b * 2 + 1]!) * slack(a)); K.push(k); };
  for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) { const a = j * nx + i; if (i + 1 < nx) tie(a, a + 1, 0.5); if (j + 1 < nz) tie(a, a + nx, 0.5); if (i + 1 < nx && j + 1 < nz) { tie(a, a + nx + 1, 0.1); tie(a + 1, a + nx, 0.1); } if (bend && i + 2 < nx) tie(a, a + 2, -bend); if (bend && j + 2 < nz) tie(a, a + 2 * nx, -bend); }
  const A = Int32Array.from(pairs), R = Float32Array.from(L), S = Float32Array.from(K), m = R.length; let clock = performance.now();
  for (let s = 0; s < steps; s++) {
    for (let i = 0; i < n * 3; i++) { const v = (p[i]! - q[i]!) * 0.972; q[i] = p[i]!; p[i]! += v - (i % 3 === 1 ? 0.0062 : 0); }
    for (let r = 0; r < rounds; r++) for (let e = 0; e < m; e++) {
      const k = r & 1 ? m - 1 - e : e, a = A[k * 2]! * 3, b = A[k * 2 + 1]! * 3, x = p[b]! - p[a]!, y = p[b + 1]! - p[a + 1]!, z = p[b + 2]! - p[a + 2]!, d = Math.sqrt(x * x + y * y + z * z) + 1e-9; let w = S[k]!, l = R[k]!;
      // Bending only pushes back once the cloth is folded.
      if (w < 0) { l *= 0.86; if (d > l) continue; w = -w; } const f = (w * (d - l)) / d; p[a]! += x * f; p[a + 1]! += y * f; p[a + 2]! += z * f; p[b]! -= x * f; p[b + 1]! -= y * f; p[b + 2]! -= z * f;
    }
    for (let i = 0; i < n; i++) {
      const a = i * 3, x = p[a]!, y = p[a + 1]!, z = p[a + 2]!; let grip = 0;
      if (y < 3.4) { outline(x, z, o); if (o[0]! < 0.03) { const h = top(x, z, Math.min(0, o[0]!)) + 0.02, up = h - y, side = 0.03 - o[0]!; if (up > 0) { if (up < side * 1.3) { p[a + 1] = h; grip = 0.5; } else { p[a]! += o[1]! * side; p[a + 2]! += o[2]! * side; grip = 0.1; } } } }
      if (p[a + 1]! < 0.012) { p[a + 1] = 0.012; grip = 0.8; }
      if (grip) { q[a]! += (p[a]! - q[a]!) * grip; q[a + 2]! += (p[a + 2]! - q[a + 2]!) * grip; q[a + 1] = mix(q[a + 1]!, p[a + 1]!, 0.7); }
    }
    if (performance.now() - clock > 9) { await new Promise((ok) => setTimeout(ok)); clock = performance.now(); }
  }
}

/** Twice as many points, on a smooth curve through the old ones. */
function finer(c: Sheet): Sheet {
  const nx = c.nx * 2 - 1, nz = c.nz * 2 - 1, wave = (get: (i: number) => number, n: number, i: number): number => { if (i % 2 === 0) return get(i / 2); const a = (i - 1) / 2; return (9 * (get(a) + get(a + 1)) - get(Math.max(0, a - 1)) - get(Math.min(n - 1, a + 2))) / 16; };
  const up = (src: Float32Array): Float32Array => { const h = new Float32Array(nx * c.nz * 3), r = new Float32Array(nx * nz * 3); for (let j = 0; j < c.nz; j++) for (let i = 0; i < nx; i++) for (let k = 0; k < 3; k++) h[(j * nx + i) * 3 + k] = wave((a) => src[(j * c.nx + a) * 3 + k]!, c.nx, i); for (let j = 0; j < nz; j++) for (let i = 0; i < nx; i++) for (let k = 0; k < 3; k++) r[(j * nx + i) * 3 + k] = wave((a) => h[(a * nx + i) * 3 + k]!, c.nz, j); return r; };
  const p = up(c.p); return { nx, nz, p, q: p.slice(), rest: flat(nx, nz) };
}

/** What can be seen below the hem: wheels, legs and a dark belly. */
function below(): THREE.BufferGeometry {
  const b = new Builder(0), m = b.mark();
  leg(b, [2.35, 1.75, 1.5], [2.45, 0.42, 1.55], { R: 0.42, w: 0.28, r: 0.075, side: 0.24, brace: [1.6, 1.7, 1.5] });
  use(b, '#0d0e0f', 0.95); b.grid(24, 2, (i, j) => { const z = mix(-7.2, 5.6, i / 23), x = j ? 0 : clamp(Math.min(lead(z), 7 - Math.max(0, z - 3.2) * 2.4) - 0.3, 0.02, 6.6); return [x, 1.62 - 0.12 * (j ? 1 : 0), z]; });
  b.mirror(m); leg(b, [0, 1.6, -5.2], [0, 0.31, -5.35], { R: 0.31, w: 0.17, r: 0.06, twin: 0.17, brace: [0, 1.6, -4.4] }); return b.build();
}

/** Lamp light on the floor with the soft shadow of the wing in it, worked out once. */
function pool(): THREE.DataTexture {
  const n = 128, d = new Uint8Array(n * n * 4), o = new Float64Array(3);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    const x = ((i + 0.5) / n - 0.5) * 40, z = ((j + 0.5) / n - 0.5) * 40, a = (j * n + i) * 4;
    for (const [k, l] of LAMP.entries()) { let shade = 0; for (const h of [0.9, 1.4, 1.9, 2.5]) { const t = h / l.y, w = 0.35 + h * 0.5; outline(mix(x, l.x, t), mix(z, l.z, t), o); shade = Math.max(shade, 1 - smooth(-w, w, o[0]! + (h > 2 ? 1.6 : 0))); } d[a + k] = 255 * (1 - 0.97 * shade); }
    outline(x, z, o); d[a + 2] = 255 * mix(0.12, 1, smooth(-1.4, 2.6, o[0]!)); d[a + 3] = 255;
  }
  const t = new THREE.DataTexture(d, n, n); t.minFilter = t.magFilter = THREE.LinearFilter; t.needsUpdate = true; return t;
}

/** The sixth aircraft: something tailless under a cloth. The cloth is really dropped onto the shape, so its folds are honest. Children: cloth, gear, floor. */
export async function covered(engine: Engine): Promise<THREE.Group> {
  const t0 = performance.now(), small = engine.frame.quality.tier === 0, nx = 45, nz = 45, rnd = random(77), rest = flat(nx, nz), p = new Float32Array(nx * nz * 3), pause = (): Promise<void> => new Promise((ok) => setTimeout(ok));
  for (let i = 0; i < nx * nz; i++) { const x = rest[i * 2]!, z = rest[i * 2 + 1]!; p[i * 3] = x + 0.08 + 0.012 * z; p[i * 3 + 1] = 3.5 + 0.12 * Math.sin(x * 1.3 + z * 0.7) + (rnd() - 0.5) * 0.09; p[i * 3 + 2] = z - 0.012 * x; }
  let c: Sheet = { nx, nz, p, q: p.slice(), rest }; await drop(c, 120, 9, 0.03); c = finer(c); for (let i = 0; i < c.p.length; i++) c.p[i]! += (rnd() - 0.5) * 0.02; await drop(c, 90, 8, 0.05);
  // Take out the jitter that is left between neighbours, then smooth the surface once more.
  { const s = c.p.slice(); for (let j = 1; j < c.nz - 1; j++) for (let i = 1; i < c.nx - 1; i++) for (let k = 0; k < 3; k++) { const a = (j * c.nx + i) * 3 + k; c.p[a] = s[a]! * 0.6 + (s[a - 3]! + s[a + 3]! + s[a - c.nx * 3]! + s[a + c.nx * 3]!) * 0.1; } }
  if (!small) c = finer(c); await pause();
  const n = c.nx * c.nz, idx = new Uint32Array((c.nx - 1) * (c.nz - 1) * 6); let e = 0; for (let j = 0; j < c.nz - 1; j++) for (let i = 0; i < c.nx - 1; i++) { const a = j * c.nx + i, b = a + 1, d = a + c.nx, f = d + 1; idx.set((i + j) % 2 ? [a, d, b, b, d, f] : [a, d, f, a, f, b], e); e += 6; }
  for (let i = 0; i < n; i++) c.p[i * 3 + 1] = Math.max(0.006, c.p[i * 3 + 1]!);
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(c.p, 3)); g.setAttribute('uv', new THREE.BufferAttribute(c.rest, 2)); g.setAttribute('aBone', new THREE.BufferAttribute(new Float32Array(n * 2), 2)); g.setIndex(new THREE.BufferAttribute(idx, 1)); g.computeVertexNormals(); g.computeBoundingSphere(); await pause();
  const low = below(), r = rig(0), views = small ? 24 : 64; for (const b of r.uBones.value) b.identity(); occlusion(engine, [g, low], r, views, 0); await pause(); occlusion(engine, [g, low], r, views, 1);
  const group = new THREE.Group(), put = (o: THREE.BufferGeometry, m: THREE.Material, name: string): void => { const q = new THREE.Mesh(o, m); q.name = name; q.castShadow = name !== 'floor'; q.receiveShadow = true; group.add(q); };
  put(g, clothMaterial(engine), 'cloth'); put(low, partsMaterial(engine, r, true), 'gear'); put(new THREE.PlaneGeometry(600, 600).rotateX(-Math.PI / 2), floorMaterial(engine, pool()), 'floor');
  console.debug(`covered: ${Math.round(performance.now() - t0)} ms in slices, ${idx.length / 3 + (low.index?.count ?? 0) / 3} triangles`); return group;
}
