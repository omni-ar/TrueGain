import * as THREE from 'three';

const seeded = (seed: number): (() => number) => { let a = seed * 7919 + 13; return () => { a = (a * 48271) % 2147483647; return a / 2147483647; }; };

/** Triangles with a flat normal each. Torn sheet metal has no smooth sides. */
class Shell {
  private readonly p: number[] = [];
  tri(...v: THREE.Vector3[]): void { for (const q of v) this.p.push(q.x, q.y, q.z); }
  quad(a: THREE.Vector3, b: THREE.Vector3, c: THREE.Vector3, d: THREE.Vector3): void { this.tri(a, b, c); this.tri(a, c, d); }
  build(): THREE.BufferGeometry { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(this.p), 3)); g.computeVertexNormals(); return g; }
}
const V = (x: number, y: number, z: number): THREE.Vector3 => new THREE.Vector3(x, y, z);

/** Outer half of a wing, broken off along a ragged line, with spars sticking out. About two metres each way from the middle. */
export function wing(): THREE.BufferGeometry {
  const s = new Shell(), r = seeded(3), n = 11, up: THREE.Vector3[][] = [], low: THREE.Vector3[][] = [];
  for (let i = 0; i <= n; i++) {
    const c = i / n, h = 0.13 * Math.sqrt(c) * (1 - c) * 2.3 + 0.008, tear = -1.5 + 0.75 * r() + 0.3 * Math.sin(i * 1.9), a: THREE.Vector3[] = [], b: THREE.Vector3[] = [];
    for (let j = 0; j <= 5; j++) { const t = j / 5, x = tear * (1 - t) + 1.9 * t, sweep = (x + 1.6) * 0.5, chord = 2.5 - (x + 1.6) * 0.42, z = -1.4 + sweep + c * chord, bend = 0.05 * (x + 1.6) ** 2 + (j === 0 ? (r() - 0.5) * 0.26 : 0), k = h * (1.15 - 0.18 * (x + 1.6)); a.push(V(x, bend + k, z)); b.push(V(x, bend - k * 0.8, z)); }
    up.push(a); low.push(b);
  }
  for (let i = 0; i < n; i++) for (let j = 0; j < 5; j++) { if (j === 0 && i % 4 === 1) continue; s.quad(up[i]![j]!, up[i + 1]![j]!, up[i + 1]![j + 1]!, up[i]![j + 1]!); s.quad(low[i]![j]!, low[i]![j + 1]!, low[i + 1]![j + 1]!, low[i + 1]![j]!); }
  for (let i = 0; i < n; i++) s.quad(up[i]![5]!, up[i + 1]![5]!, low[i + 1]![5]!, low[i]![5]!);
  for (const [z, l] of [[-0.55, 0.7], [0.1, 0.95], [0.6, 0.5]] as const) for (const w of [0.035, -0.035]) s.quad(V(-1.2 - l, 0.07, z + w), V(-0.6, 0.09, z + w), V(-0.6, -0.07, z + w), V(-1.3 - l * 0.8, -0.05, z + w));
  return s.build();
}

/** Piece of fuselage: part of a barrel with frames inside and torn ends. */
export function barrel(): THREE.BufferGeometry {
  const s = new Shell(), r = seeded(9), n = 16, m = 5, at: THREE.Vector3[][] = [];
  for (let i = 0; i <= n; i++) { const a = -0.4 + (i / n) * 4.5, row: THREE.Vector3[] = [], e0 = -1.5 + r() * 0.8, e1 = 1.0 + r() * 0.9; for (let j = 0; j <= m; j++) { const t = j / m, z = e0 + (e1 - e0) * t, dent = 1 - 0.16 * r() * (i % 3 === 0 ? 1 : 0.3) - (j === 0 || j === m ? 0.12 * (r() - 0.3) : 0), R = (0.82 - 0.07 * z) * dent; row.push(V(Math.sin(a) * R * 0.92, Math.cos(a) * R * 1.05, z)); } at.push(row); }
  for (let i = 0; i < n; i++) for (let j = 0; j < m; j++) { if ((i * 7 + j * 3) % 17 === 4) continue; s.quad(at[i]![j]!, at[i]![j + 1]!, at[i + 1]![j + 1]!, at[i + 1]![j]!); }
  for (const j of [1, 3]) for (let i = 0; i < n; i++) { const a = at[i]![j]!, b = at[i + 1]![j]!, k = (q: THREE.Vector3): THREE.Vector3 => V(q.x * 0.84, q.y * 0.84, q.z + 0.02); s.quad(a, b, k(b), k(a)); }
  return s.build();
}

/** Small torn plate, bent once. */
export function scrap(): THREE.BufferGeometry {
  const s = new Shell(), r = seeded(21), k = 9, rim = Array.from({ length: k }, (_, i) => { const a = (i / k) * Math.PI * 2, d = 0.5 + r() * 0.75, x = Math.cos(a) * d, z = Math.sin(a) * d * 0.75; return V(x, 0.45 * Math.abs(x) + 0.12 * (r() - 0.5), z); }), c = V(0, 0.02, 0);
  for (let i = 0; i < k; i++) s.tri(c, rim[(i + 1) % k]!, rim[i]!); return s.build();
}
