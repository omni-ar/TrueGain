import * as THREE from 'three';

/** Modelling tools. Aircraft are written in stations: `s` metres behind the nose tip, +x to the right, +y up. Only the right half is modelled, then mirrored. */
export type V3 = [number, number, number];
export type P2 = [number, number];
export type Fn = (s: number) => number;

export const clamp = (x: number, a = 0, b = 1): number => Math.min(b, Math.max(a, x));
export const mix = (a: number, b: number, t: number): number => a + (b - a) * t;
export const smooth = (a: number, b: number, x: number): number => { const t = clamp((x - a) / (b - a)); return t * t * (3 - 2 * t); };
export const add = (a: V3, b: V3, k = 1): V3 => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
export const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
export const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const len = (a: V3): number => Math.hypot(a[0], a[1], a[2]);
export const unit = (a: V3): V3 => { const l = len(a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
export const lerp3 = (a: V3, b: V3, t: number): V3 => [mix(a[0], b[0], t), mix(a[1], b[1], t), mix(a[2], b[2], t)];
export const random = (seed: number): (() => number) => { let a = seed * 7919 + 13; return () => { a = (a * 16807) % 2147483647; return a / 2147483647; }; };

/** Numbers from a to b. `ease` > 0 packs them towards the start, < 0 towards the end. */
export function steps(a: number, b: number, n: number, ease = 0): number[] {
  return Array.from({ length: n + 1 }, (_, i) => { const t = i / n; return mix(a, b, ease > 0 ? mix(t, t * t, ease) : ease < 0 ? mix(t, 1 - (1 - t) * (1 - t), -ease) : t); });
}

/** Monotone cubic through the keys, then blurred over `soft` metres, so that reflections run along the body without kinks. */
export function curve(keys: readonly P2[], soft = 0): Fn {
  const n = keys.length, x = keys.map((k) => k[0]), y = keys.map((k) => k[1]);
  if (n === 1) return () => y[0]!;
  const d: number[] = [], m: number[] = [];
  for (let i = 0; i < n - 1; i++) d.push((y[i + 1]! - y[i]!) / (x[i + 1]! - x[i]!));
  for (let i = 0; i < n; i++) {
    if (i === 0) m.push(d[0]!); else if (i === n - 1) m.push(d[n - 2]!);
    else if (d[i - 1]! * d[i]! <= 0) m.push(0);
    else { const a = x[i]! - x[i - 1]!, b = x[i + 1]! - x[i]!, w1 = 2 * b + a, w2 = b + 2 * a; m.push((w1 + w2) / (w1 / d[i - 1]! + w2 / d[i]!)); }
  }
  const raw = (s: number): number => {
    if (s <= x[0]!) return y[0]! + m[0]! * (s - x[0]!); if (s >= x[n - 1]!) return y[n - 1]! + m[n - 1]! * (s - x[n - 1]!);
    let i = 0; while (s > x[i + 1]!) i++;
    const h = x[i + 1]! - x[i]!, t = (s - x[i]!) / h, u = t * t, v = u * t;
    return y[i]! * (2 * v - 3 * u + 1) + m[i]! * h * (v - 2 * u + t) + y[i + 1]! * (3 * u - 2 * v) + m[i + 1]! * h * (v - u);
  };
  if (!soft) return (s) => { const c = clamp(s, x[0], x[n - 1]); return raw(c); };
  const N = 400, x0 = x[0]!, x1 = x[n - 1]!, dx = (x1 - x0) / N, r = Math.max(1, Math.round(soft / dx / 2)); let t = Array.from({ length: N + 1 }, (_, i) => raw(x0 + i * dx));
  // Odd reflection at the ends keeps the end values where they were drawn.
  const at = (a: number[], i: number): number => (i < 0 ? 2 * a[0]! - a[-i]! : i > N ? 2 * a[N]! - a[2 * N - i]! : a[i]!);
  for (let pass = 0; pass < 3; pass++) {
    const o = new Array<number>(N + 1); let sum = 0; for (let i = -r; i <= r; i++) sum += at(t, i);
    for (let i = 0; i <= N; i++) { o[i] = sum / (2 * r + 1); sum += at(t, i + r + 1) - at(t, i - r); } t = o;
  }
  return (s) => { const f = clamp((s - x0) / dx, 0, N), i = Math.min(N - 1, f | 0); return mix(t[i]!, t[i + 1]!, f - i); };
}

/** Like curve, but leaves the nose tip as s^p, which gives a properly rounded or ogival tip. */
export function nosed(keys: readonly P2[], p: number, soft = 0.25): Fn {
  const k = keys.map(([s, v]): P2 => [s, v / s ** p]); const f = curve([[0, k[0]![1]], ...k], soft); return (s) => f(s) * Math.max(0, s) ** p;
}

/** Half a cross-section, from the top centre round to the bottom centre. `nt`, `nb` above 2 make it boxier. */
export function oval(w: number, top: number, mid: number, bottom: number, nt: number, nb: number, n: number): P2[] {
  return Array.from({ length: n + 1 }, (_, i): P2 => {
    const a = (i / n) * Math.PI, c = Math.cos(a), k = 2 / (c >= 0 ? nt : nb);
    return [i === 0 || i === n ? 0 : w * Math.abs(Math.sin(a)) ** k, mid + (c >= 0 ? top - mid : bottom - mid) * Math.abs(c) ** k];
  });
}

/** A section drawn as a polygon with rounded corners: [x, y, roundness]. 0 is a hard edge, 1 rounds half of both neighbouring edges. */
export type Corner = [number, number, number];
export function facet(pts: readonly Corner[], flat = 3, round = 6): P2[] {
  const out: P2[] = [[pts[0]![0], pts[0]![1]]], n = pts.length; let from: P2 = out[0]!;
  const line = (a: P2, b: P2): void => { for (let i = 1; i <= flat; i++) out.push([mix(a[0], b[0], i / flat), mix(a[1], b[1], i / flat)]); };
  for (let i = 1; i < n - 1; i++) {
    const a = pts[i - 1]!, c = pts[i]!, b = pts[i + 1]!, r = Math.max(c[2], 1e-4) * 0.5;
    const p: P2 = [mix(c[0], a[0], r), mix(c[1], a[1], r)], q: P2 = [mix(c[0], b[0], r), mix(c[1], b[1], r)];
    line(from, p);
    for (let k = 1; k <= round; k++) { const t = k / round, u = 1 - t; out.push([u * u * p[0] + 2 * u * t * c[0] + t * t * q[0], u * u * p[1] + 2 * u * t * c[1] + t * t * q[1]]); }
    from = q;
  }
  line(from, [pts[n - 1]![0], pts[n - 1]![1]]); return out;
}
/** Moves a section outline inwards by d. Half sections keep their ends on the mirror plane. */
export function inset(p: readonly P2[], d: number, closed = false): P2[] {
  const n = p.length; return p.map((q, i): P2 => {
    const a = p[i ? i - 1 : closed ? n - 2 : 0]!, b = p[i < n - 1 ? i + 1 : closed ? 1 : n - 1]!; if (!closed && i === 0) return [0, q[1] - d]; if (!closed && i === n - 1) return [0, q[1] + d];
    const l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1; return [q[0] + ((b[1] - a[1]) / l) * d, q[1] - ((b[0] - a[0]) / l) * d];
  });
}
/** Height of a half section at |x|, on its upper or lower side. */
export function heightAt(p: readonly P2[], x: number, upper: boolean): number {
  let best = upper ? -1e9 : 1e9; for (let i = 0; i < p.length - 1; i++) { const a = p[i]!, b = p[i + 1]!; if ((a[0] - x) * (b[0] - x) > 0 || a[0] === b[0]) continue; const y = mix(a[1], b[1], (x - a[0]) / (b[0] - a[0])); best = upper ? Math.max(best, y) : Math.min(best, y); }
  return Math.abs(best) > 1e8 ? (upper ? p[0]![1] : p[p.length - 1]![1]) : best;
}
/** Index in `facet` output of corner i (the middle of its rounding). */
export const facetIndex = (i: number, flat = 3, round = 6): number => i * flat + (i - 1) * round + (round >> 1);

/** Sections keyed along the body: every corner glides smoothly between the rows. */
export function cage(rows: readonly { s: number; p: readonly Corner[] }[], soft = 0.3): (s: number) => Corner[] {
  const n = rows[0]!.p.length, f = Array.from({ length: n }, (_, j) => [0, 1, 2].map((k) => curve(rows.map((r): P2 => [r.s, r.p[j]![k]!]), soft)));
  return (s) => f.map((c): Corner => [c[0]!(s), c[1]!(s), clamp(c[2]!(s))]);
}

interface GridOptions {
  /** Column seam joins up. */ wrap?: boolean;
  /** Turn the faces round. */ flip?: boolean;
  /** Edges that lie on the mirror plane x = 0: 1 first column, 2 last column, 3 both. */ sym?: number;
  /** Bone weight per vertex. */ weight?: (i: number, j: number) => number;
  /** Extra data per vertex. */ data?: (i: number, j: number) => V3;
  color?: (i: number, j: number) => V3;
}

/** Collects vertices for one material. `bone` moves them, `data` means (chart, u, v) on the painted skin and (roughness, metalness, glow) elsewhere. */
export class Builder {
  bone = 0; weight = 1; data: V3 = [0, 0, 0]; color: V3 = [1, 1, 1];
  readonly pos: number[] = []; readonly nor: number[] = []; readonly bon: number[] = []; readonly dat: number[] = []; readonly col: number[] = []; readonly idx: number[] = [];
  constructor(readonly cg: number) {}
  get count(): number { return this.pos.length / 3; }

  vertex(p: V3, n: V3, w = this.weight, d = this.data, c = this.color): number {
    this.pos.push(p[0], p[1], p[2] - this.cg); this.nor.push(n[0], n[1], n[2]); this.bon.push(this.bone, w); this.dat.push(d[0], d[1], d[2]); this.col.push(c[0], c[1], c[2]);
    return this.count - 1;
  }
  tri(a: number, b: number, c: number): void { this.idx.push(a, b, c); }

  /** A sheet of rows x cols points. Seen from outside, columns turn left of the row direction (row x column = outward). */
  grid(rows: number, cols: number, f: (i: number, j: number) => V3, o: GridOptions = {}): void {
    const p: V3[] = new Array(rows * cols), n: V3[] = new Array(rows * cols);
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) { p[i * cols + j] = f(i, j); n[i * cols + j] = [0, 0, 0]; }
    for (let i = 0; i < rows - 1; i++) for (let j = 0; j < cols - 1; j++) {
      const a = p[i * cols + j]!, b = p[(i + 1) * cols + j]!, c = p[i * cols + j + 1]!, d = p[(i + 1) * cols + j + 1]!;
      const m = cross(sub(d, a), sub(c, b)); if (o.flip) { m[0] = -m[0]; m[1] = -m[1]; m[2] = -m[2]; }
      for (const k of [i * cols + j, (i + 1) * cols + j, i * cols + j + 1, (i + 1) * cols + j + 1]) { const q = n[k]!; q[0] += m[0]; q[1] += m[1]; q[2] += m[2]; }
    }
    if (o.wrap) for (let i = 0; i < rows; i++) { const a = n[i * cols]!, b = n[i * cols + cols - 1]!; for (let k = 0; k < 3; k++) a[k] = b[k] = a[k]! + b[k]!; }
    if (o.sym) for (let i = 0; i < rows; i++) { if (o.sym & 1) n[i * cols]![0] = 0; if (o.sym & 2) n[i * cols + cols - 1]![0] = 0; }
    const base = this.count;
    for (let i = 0; i < rows; i++) for (let j = 0; j < cols; j++) this.vertex(p[i * cols + j]!, unit(n[i * cols + j]!), o.weight?.(i, j), o.data?.(i, j), o.color?.(i, j));
    for (let i = 0; i < rows - 1; i++) for (let j = 0; j < cols - 1; j++) {
      const a = base + i * cols + j, b = a + cols, c = a + 1, d = b + 1;
      if (o.flip) this.idx.push(a, c, b, b, c, d); else this.idx.push(a, b, c, b, d, c);
    }
  }

  /** Skins half sections along the stations. `hard` lists columns with a sharp edge. `closed` sections are whole loops instead of halves. */
  loft(ss: readonly number[], section: (s: number) => readonly P2[], o: { hard?: readonly number[]; flip?: boolean; closed?: boolean; shift?: (s: number) => number; weight?: (s: number) => number; data?: (s: number, x: number, y: number) => V3 } = {}): void {
    const rows = ss.map(section), n = rows[0]!.length, cut = [0, ...(o.hard ?? []), n - 1];
    for (let k = 0; k < cut.length - 1; k++) {
      const a = cut[k]!, m = cut[k + 1]! - a + 1;
      this.grid(ss.length, m, (i, j) => { const q = rows[i]![a + j]!; return [q[0], q[1], ss[i]! + (o.shift?.(ss[i]!) ?? 0)]; }, {
        flip: o.flip, wrap: o.closed && cut.length === 2, sym: o.closed ? 0 : (k === 0 ? 1 : 0) | (k === cut.length - 2 ? 2 : 0),
        weight: o.weight && ((i) => o.weight!(ss[i]!)), data: o.data && ((i, j) => { const q = rows[i]![a + j]!; return o.data!(ss[i]!, q[0], q[1]); }),
      });
    }
  }

  /** Turned shape about an axis parallel to z. Profile points are [s, r]; `hard` repeats a point for a sharp edge. Outward when s grows. */
  lathe(x: number, y: number, profile: readonly P2[], seg = 24, o: { flip?: boolean; sx?: number; sy?: number; from?: number; to?: number; weight?: (s: number) => number; hard?: readonly number[] } = {}): void {
    const a0 = o.from ?? 0, a1 = o.to ?? Math.PI * 2, whole = Math.abs(a1 - a0 - Math.PI * 2) < 1e-6, cut = [0, ...(o.hard ?? []), profile.length - 1];
    for (let k = 0; k < cut.length - 1; k++) {
      const a = cut[k]!;
      this.grid(cut[k + 1]! - a + 1, seg + 1, (i, j) => { const q = profile[a + i]!, t = mix(a0, a1, j / seg); return [x + Math.sin(t) * q[1] * (o.sx ?? 1), y + Math.cos(t) * q[1] * (o.sy ?? 1), q[0]]; }, { wrap: whole, flip: o.flip, weight: o.weight && ((i) => o.weight!(profile[a + i]![0])) });
    }
  }

  /** Round bar along a path, with flat ends. */
  tube(path: readonly V3[], r: number | ((t: number) => number), seg = 10, cap = true): void {
    const n = path.length, rad = (i: number): number => (typeof r === 'number' ? r : r(i / (n - 1)));
    const dir = path.map((_, i) => unit(sub(path[Math.min(n - 1, i + 1)]!, path[Math.max(0, i - 1)]!))), up: V3 = Math.abs(dir[0]![1]) > 0.9 ? [1, 0, 0] : [0, 1, 0];
    const frame = dir.map((d) => { const u = unit(cross(up, d)); return [u, cross(d, u)] as const; });
    this.grid(n, seg + 1, (i, j) => { const a = (j / seg) * Math.PI * 2, [u, v] = frame[i]!, c = Math.cos(a) * rad(i), s = Math.sin(a) * rad(i), p = path[i]!; return [p[0] + u[0] * c + v[0] * s, p[1] + u[1] * c + v[1] * s, p[2] + u[2] * c + v[2] * s]; }, { wrap: true, flip: true });
    if (cap) for (const e of [0, n - 1]) {
      const d = dir[e]!, nn: V3 = e ? d : [-d[0], -d[1], -d[2]], c = this.vertex(path[e]!, nn), [u, v] = frame[e]!, R = rad(e);
      const ring = Array.from({ length: seg + 1 }, (_, j) => { const a = (j / seg) * Math.PI * 2; return this.vertex(add(add(path[e]!, u, Math.cos(a) * R), v, Math.sin(a) * R), nn); });
      for (let j = 0; j < seg; j++) if (e) this.tri(c, ring[j]!, ring[j + 1]!); else this.tri(c, ring[j + 1]!, ring[j]!);
    }
  }

  /** Box between two corners, or any six-sided block given by eight points (bottom four, top four, each going round). */
  box(a: V3, b: V3): void { this.block([[a[0], a[1], a[2]], [b[0], a[1], a[2]], [b[0], a[1], b[2]], [a[0], a[1], b[2]], [a[0], b[1], a[2]], [b[0], b[1], a[2]], [b[0], b[1], b[2]], [a[0], b[1], b[2]]]); }
  block(q: readonly V3[]): void {
    const c = q.reduce<V3>((s, p) => add(s, p, 1 / 8), [0, 0, 0]);
    for (const f of [[0, 1, 2, 3], [4, 7, 6, 5], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]) this.quad(q[f[0]!]!, q[f[1]!]!, q[f[2]!]!, q[f[3]!]!, c);
  }
  /** Flat four-sided face that looks away from `inside`. */
  quad(a: V3, b: V3, c: V3, d: V3, inside?: V3): void {
    let n = unit(cross(sub(c, a), sub(d, b))); const turn = inside !== undefined && (n[0] * (a[0] + c[0] - 2 * inside[0]) + n[1] * (a[1] + c[1] - 2 * inside[1]) + n[2] * (a[2] + c[2] - 2 * inside[2])) < 0;
    if (turn) n = [-n[0], -n[1], -n[2]];
    const i = this.vertex(a, n); this.vertex(b, n); this.vertex(c, n); this.vertex(d, n);
    if (turn) this.idx.push(i, i + 2, i + 1, i, i + 3, i + 2); else this.idx.push(i, i + 1, i + 2, i, i + 2, i + 3);
  }

  /** A plate cut from a polygon, extruded by `t` along the thickness direction. The outline must be convex. */
  plate(outline: readonly V3[], dir: V3, t: number): void {
    const n = unit(dir), top = outline.map((p) => add(p, n, t / 2)), bot = outline.map((p) => add(p, n, -t / 2)), c = outline.reduce<V3>((s, p) => add(s, p, 1 / outline.length), [0, 0, 0]);
    for (const [ring, m] of [[top, n], [bot, [-n[0], -n[1], -n[2]] as V3]] as const) {
      const k = ring.map((p) => this.vertex(p, m)); const w = cross(sub(ring[1]!, ring[0]!), sub(ring[2]!, ring[0]!)), same = w[0] * m[0] + w[1] * m[1] + w[2] * m[2] > 0;
      for (let i = 1; i < k.length - 1; i++) if (same) this.tri(k[0]!, k[i]!, k[i + 1]!); else this.tri(k[0]!, k[i + 1]!, k[i]!);
    }
    for (let i = 0; i < outline.length; i++) { const j = (i + 1) % outline.length; this.quad(top[i]!, top[j]!, bot[j]!, bot[i]!, c); }
  }

  ball(c: V3, r: V3, seg = 16, from = 0, to = 1): void {
    this.grid(seg + 1, seg + 1, (i, j) => { const a = mix(from, to, i / seg) * Math.PI, t = (j / seg) * Math.PI * 2; return [c[0] + r[0] * Math.sin(a) * Math.cos(t), c[1] + r[1] * Math.cos(a), c[2] + r[2] * Math.sin(a) * Math.sin(t)]; }, { wrap: true, flip: true });
  }

  /** Copies everything since `mark` to the left side. Bones in `pairs` get the next bone number. */
  mark(): [number, number] { return [this.count, this.idx.length]; }
  mirror(mark: [number, number], pairs: ReadonlySet<number> = new Set()): void {
    const [v0, i0] = mark, v1 = this.count, i1 = this.idx.length, shift = v1 - v0;
    for (let v = v0; v < v1; v++) {
      this.pos.push(-this.pos[v * 3]!, this.pos[v * 3 + 1]!, this.pos[v * 3 + 2]!); this.nor.push(-this.nor[v * 3]!, this.nor[v * 3 + 1]!, this.nor[v * 3 + 2]!);
      const b = this.bon[v * 2]!; this.bon.push(pairs.has(b) ? b + 1 : b, this.bon[v * 2 + 1]!);
      for (let k = 0; k < 3; k++) { this.dat.push(this.dat[v * 3 + k]!); this.col.push(this.col[v * 3 + k]!); }
      // The green lamp on the right wingtip is red on the left.
      const n = this.col.length; if (this.dat[v * 3]! < 0 && this.col[n - 2]! > this.col[n - 3]! * 4) { this.col[n - 3] = this.col[n - 2]! * 1.15; this.col[n - 2] = 0.012; this.col[n - 1] = 0.008; }
    }
    for (let i = i0; i < i1; i += 3) this.idx.push(this.idx[i]! + shift, this.idx[i + 2]! + shift, this.idx[i + 1]! + shift);
  }

  build(): THREE.BufferGeometry {
    const g = new THREE.BufferGeometry(), f = (a: number[], n: number): THREE.BufferAttribute => new THREE.BufferAttribute(new Float32Array(a), n);
    g.setAttribute('position', f(this.pos, 3)); g.setAttribute('normal', f(this.nor, 3)); g.setAttribute('aBone', f(this.bon, 2)); g.setAttribute('aData', f(this.dat, 3)); g.setAttribute('color', f(this.col, 3));
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(this.idx), 1)); g.computeBoundingSphere(); return g;
  }
}

/** One rib of a wing or fin: leading edge (x, y, s), chord, thickness as a share of the chord. */
export interface Rib { x: number; y: number; s: number; c: number; t: number; twist?: number }
/** A moving part of the trailing edge between spans a and b (metres along the span), hinged at chord share h. */
export interface Flap { a: number; b: number; h: number; bone: number; h1?: number }
export type Foil = 'round' | 'thin' | 'wedge';

const FOIL: Record<Foil, (c: number) => number> = {
  round: (c) => 5 * (0.2969 * Math.sqrt(c) - 0.126 * c - 0.3516 * c * c + 0.2843 * c ** 3 - 0.1036 * c ** 4),
  thin: (c) => 0.5 * 2.03 * c ** 0.6 * (1 - c) ** 0.92,
  // Nearly flat facets with softened ridges.
  wedge: (c) => { const a = c / 0.34, b = (1 - c) / 0.42, k = 0.12, f = (p: number, q: number): number => { const h = clamp(0.5 + (0.5 * (q - p)) / k); return mix(q, p, h) - k * h * (1 - h); }; return 0.5 * Math.max(0, f(f(a, 1), b)) + 0.012 * Math.sqrt(c) * (1 - c); },
};

export class Wing {
  readonly d: number[] = [0];
  constructor(readonly ribs: readonly Rib[], readonly foil: Foil, readonly o: { fillet?: number; /** share of the fillet on the underside */ under?: number; camber?: number; edge?: number } = {}) {
    for (let i = 1; i < ribs.length; i++) this.d.push(this.d[i - 1]! + Math.hypot(ribs[i]!.x - ribs[i - 1]!.x, ribs[i]!.y - ribs[i - 1]!.y));
  }
  get span(): number { return this.d[this.d.length - 1]!; }
  private seg(d: number): number { let i = 0; while (i < this.d.length - 2 && d > this.d[i + 1]!) i++; return i; }
  private dir(i: number): P2 { const a = this.ribs[i]!, b = this.ribs[i + 1]!, l = Math.hypot(b.x - a.x, b.y - a.y) || 1; return [(b.x - a.x) / l, (b.y - a.y) / l]; }
  rib(d: number): Rib & { nx: number; ny: number } {
    const i = this.seg(d), a = this.ribs[i]!, b = this.ribs[i + 1]!, t = clamp((d - this.d[i]!) / ((this.d[i + 1]! - this.d[i]!) || 1));
    let [ex, ey] = this.dir(i); const near = 0.25;
    // Bend smoothly where the dihedral changes.
    for (const [j, at] of [[i - 1, i], [i + 1, i + 1]] as const) if (j >= 0 && j < this.ribs.length - 1) { const k = 0.5 * clamp(1 - Math.abs(d - this.d[at]!) / near), [px, py] = this.dir(j); ex = mix(ex, px, k); ey = mix(ey, py, k); }
    const l = Math.hypot(ex, ey) || 1;
    return { x: mix(a.x, b.x, t), y: mix(a.y, b.y, t), s: mix(a.s, b.s, t), c: mix(a.c, b.c, t), t: mix(a.t, b.t, t), twist: mix(a.twist ?? 0, b.twist ?? 0, t), nx: -ey / l, ny: ex / l };
  }
  /** Surface point. e runs from 1 (trailing edge, upper) over 0 (leading edge) to -1 (trailing edge, lower), with chord share e squared. */
  at(d: number, e: number): V3 {
    const r = this.rib(d), c = e * e, side = e >= 0 ? 1 : -1; let h = FOIL[this.foil](c) * r.t * r.c + (this.o.edge ?? 0.004) * c;
    const R = this.o.fillet ?? 0; if (R > 0 && d < R) { const q = R - d; h += (R - Math.sqrt(Math.max(0, R * R - q * q))) * smooth(-0.02, 0.3, c) * smooth(1.04, 0.72, c) * (side < 0 ? this.o.under ?? 1 : 1); }
    const cam = (this.o.camber ?? 0) * r.c * 4 * c * (1 - c), tw = (c - 0.4) * r.c * (r.twist ?? 0), y = side * h + cam - tw;
    return [r.x + r.nx * y, r.y + r.ny * y, r.s + c * r.c];
  }
  normal(d: number, e: number): V3 {
    const u = 0.004, w = 0.006, d0 = Math.max(0, d - u), d1 = Math.min(this.span, d + u), side = e >= 0 ? 1 : -1, near = Math.abs(e) < w;
    const e0 = near ? e - w : side > 0 ? Math.max(e - w, 0) : Math.max(e - w, -1), e1 = near ? e + w : side > 0 ? Math.min(e + w, 1) : Math.min(e + w, 0);
    return unit(cross(sub(this.at(d1, e), this.at(d0, e)), sub(this.at(d, e0), this.at(d, e1))));
  }
  hinge(d: number, h: number): V3 { const a = this.at(d, Math.sqrt(h)), b = this.at(d, -Math.sqrt(h)); return lerp3(a, b, 0.5); }

  /** Builds the fixed part and the flaps. `chart` 1 reads the painted sheet from above or below, 2 from the side by span distance. */
  build(b: Builder, chart: 1 | 2, flaps: readonly Flap[] = [], o: { span?: number; chord?: number; cap?: boolean } = {}): void {
    const N = o.chord ?? 18, gap = 0.012, home = b.bone, put = (d: number, e: number, p = this.at(d, e), n = this.normal(d, e)): number => b.vertex(p, n, 1, [chart, d, 0]);
    const strip = (d0: number, d1: number, c0: number, c1: number, nose: boolean): void => {
      const m = Math.max(2, Math.ceil(((d1 - d0) / this.span) * (o.span ?? 26))), ds = steps(d0, d1, m), e0 = Math.sqrt(c0), e1 = Math.sqrt(c1);
      // Leading edge parts wrap round the front in one piece; flaps have a round nose of their own.
      const loops: number[][] = nose ? [steps(e1, -e1, N * 2)] : [steps(e1, e0, Math.max(5, N >> 1)), steps(-e0, -e1, Math.max(5, N >> 1))];
      for (const es of loops) {
        const base = b.count, k = es.length; for (const d of ds) for (const e of es) put(d, e);
        for (let i = 0; i < m; i++) for (let j = 0; j < k - 1; j++) { const a = base + i * k + j; b.idx.push(a, a + k, a + 1, a + k, a + k + 1, a + 1); }
      }
      // Close the back (blunt trailing edge, or the wall in front of a flap) and the front of a flap.
      const wall = (e: number, front: boolean): void => {
        const rows = ds.map((d) => { const p = this.at(d, e), q = this.at(d, -e), c = lerp3(p, q, 0.5), r = len(sub(p, q)) / 2; return { p, q, c, r }; });
        b.data = [chart, 0, 0];
        if (front) b.grid(ds.length, 9, (i, j) => { const { p, c, r } = rows[i]!, a = (j / 8) * Math.PI, up = unit(sub(p, c)); return [c[0] + up[0] * r * Math.cos(a), c[1] + up[1] * r * Math.cos(a), c[2] - r * 0.92 * Math.sin(a)]; }, { data: (i) => [chart, ds[i]!, 0] });
        else { const deep = c1 < 0.999; b.grid(ds.length, 5, (i, j) => { const { p, q, r } = rows[i]!, t = j / 4, w = lerp3(q, p, t); return [w[0], w[1], w[2] - (deep ? Math.sin(t * Math.PI) ** 0.5 * (r * 0.95 + 0.01) : 0)]; }, { data: (i) => [chart, ds[i]!, deep ? 1 : 0] }); }
      };
      wall(e1, false); if (!nose) wall(e0, true);
    };
    // Cut ends beside a flap lie in the gap and stay dark.
    const cap = (d: number, c0: number, c1: number, out: boolean, gap01 = 1): void => {
      const cs = steps(Math.sqrt(c0), Math.sqrt(c1), 10), r = this.rib(d), n: V3 = out ? [r.ny, -r.nx, 0] : [-r.ny, r.nx, 0], base = b.count;
      for (const e of cs) { b.vertex(this.at(d, e), n, 1, [chart, d, gap01]); b.vertex(this.at(d, -e), n, 1, [chart, d, gap01]); }
      for (let i = 0; i < cs.length - 1; i++) { const a = base + i * 2; if (out) b.idx.push(a, a + 2, a + 1, a + 1, a + 2, a + 3); else b.idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
    };
    const cuts = [...new Set([0, this.span, ...this.d, ...flaps.flatMap((f) => [f.a, f.b])])].sort((x, y) => x - y);
    for (let i = 0; i < cuts.length - 1; i++) { const a = cuts[i]!, z = cuts[i + 1]!, m = (a + z) / 2, f = flaps.find((q) => m > q.a && m < q.b); if (z - a > 1e-5) strip(a, z, 0, f ? f.h - gap / this.rib(m).c : 1, true); }
    for (const f of flaps) {
      if (f.a > 0.001) cap(f.a, f.h - 0.03, 1, true); if (f.b < this.span - 0.001) cap(f.b, f.h - 0.03, 1, false);
      b.bone = f.bone; const inner = [f.a + gap * 0.7, ...this.d.filter((d) => d > f.a + 0.02 && d < f.b - 0.02), f.b - gap * 0.7];
      for (let i = 0; i < inner.length - 1; i++) strip(inner[i]!, inner[i + 1]!, f.h, 1, false);
      cap(f.a + gap * 0.7, f.h, 1, false); cap(f.b - gap * 0.7, f.h, 1, true); b.bone = home;
      // A dark tongue in the slot at each end, or daylight shows through it.
      for (const [p, q] of [[f.a - 0.002, f.a + gap * 0.7 + 0.004], [f.b - gap * 0.7 - 0.004, f.b + 0.002]] as const) if (p > 0 && q < this.span) for (const side of [1, -1]) {
        const es = steps(Math.sqrt(f.h) - 0.01, 0.994, 8), base = b.count; for (const d of [p, q]) for (const e of es) { const n = this.normal(d, e); put(d, e, lerp3(this.at(d, e), this.at(d, -e), 0.5), side > 0 ? n : [-n[0], -n[1], -n[2]]); b.dat[b.dat.length - 1] = 1; }
        for (let j = 0; j < es.length - 1; j++) { const a = base + j, c = a + es.length; if (side > 0) b.idx.push(a, a + 1, c, c, a + 1, c + 1); else b.idx.push(a, c, a + 1, c, c + 1, a + 1); }
      }
    }
    if (o.cap !== false) cap(this.span, 0, 1, true, 0);
  }

  /** Rounds the outline towards the tip by adding shorter ribs. */
  static tip(a: Rib, b: Rib, r: number, n = 6, front = 0.75): Rib[] {
    const L = Math.hypot(b.x - a.x, b.y - a.y), out: Rib[] = [];
    for (let i = 0; i <= n; i++) {
      const q = Math.sin((i / n) * Math.PI * 0.5), t = 1 - (r * (1 - q)) / L, cut = r * (1 - Math.sqrt(Math.max(0, 1 - q * q * 0.985))), c = mix(a.c, b.c, t), k = Math.min(cut * 1.4, c * 0.72);
      out.push({ x: mix(a.x, b.x, t), y: mix(a.y, b.y, t), s: mix(a.s, b.s, t) + k * front, c: c - k, t: mix(a.t, b.t, t) * mix(1, 0.75, q) });
    }
    return out;
  }
}
