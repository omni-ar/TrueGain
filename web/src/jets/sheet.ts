import * as THREE from 'three';
import { clamp, mix, random, type P2 } from './geo';

export type Chart = 'top' | 'bottom' | 'side' | 'fin';
/** How far the distance field around panel lines reaches, in pixels. */
export const REACH = 6;

/**
 * The paint shop. Four drawings of the aircraft in metres (from above, from below, from the side, and the fin), packed in one square sheet.
 * Points are [s, t]: s metres behind the nose; t is |x| for top and bottom, y for side, span distance for fin.
 */
export class Sheet {
  readonly k: number;
  readonly rows: [number, number, number, number];
  readonly rnd: () => number;
  private readonly at: Record<Chart, { y0: number; h: number }>;
  private readonly lines = new Path2D(); private readonly thin = new Path2D(); private readonly dots = new Map<number, Path2D>();
  private readonly tints: { p: Path2D; v: number }[] = [];
  /** Colours. */ private readonly c: CanvasRenderingContext2D;
  /** r: streaks and stains, g: share of paint (0 metal, 0.5 fixed paint, 1 paint that takes the camouflage). */ private readonly g: CanvasRenderingContext2D;

  constructor(readonly size: number, readonly length: number, half: number, private readonly sideTop: number, sideHeight: number, fin: number, seed: number, base: string, cover: number) {
    const gap = 0.12, all = half * 2 + sideHeight + fin + gap * 5;
    this.k = size / Math.max(length + gap * 2, all); this.rnd = random(seed);
    this.at = { top: { y0: gap, h: half }, bottom: { y0: gap * 2 + half, h: half }, side: { y0: gap * 3 + half * 2, h: sideHeight }, fin: { y0: gap * 4 + half * 2 + sideHeight, h: fin } };
    this.rows = [this.at.top.y0, this.at.bottom.y0, this.at.side.y0 + sideTop, this.at.fin.y0];
    const make = (fill: string): CanvasRenderingContext2D => { const e = document.createElement('canvas'); e.width = e.height = size; const x = e.getContext('2d', { alpha: false, willReadFrequently: true })!; x.fillStyle = fill; x.fillRect(0, 0, size, size); return x; };
    this.c = make(base); this.g = make(`rgb(0,${Math.round(cover * 255)},0)`);
  }
  private px(c: Chart, p: P2): P2 { const a = this.at[c]; return [(p[0] + 0.12) * this.k, (a.y0 + (c === 'side' ? this.sideTop - p[1] : p[1])) * this.k]; }
  private path(c: Chart, pts: readonly P2[], close: boolean, to = new Path2D()): Path2D { pts.forEach((p, i) => { const [x, y] = this.px(c, p); if (i) to.lineTo(x, y); else to.moveTo(x, y); }); if (close) to.closePath(); return to; }

  /** Panel joint. `rivets` adds rows of fasteners on both sides, `d` metres away. */
  line(c: Chart, pts: readonly P2[], o: { close?: boolean; rivets?: number; d?: number; thin?: boolean } = {}): void {
    this.path(c, pts, o.close ?? false, o.thin ? this.thin : this.lines);
    if (o.rivets) for (const side of [-1, 1]) this.rivets(c, this.offset(pts, side * (o.d ?? 0.022), o.close ?? false), o.rivets);
  }
  private offset(pts: readonly P2[], d: number, close: boolean): P2[] {
    const n = pts.length, out = pts.map((p, i): P2 => {
      const a = pts[i > 0 ? i - 1 : close ? n - 1 : 0]!, b = pts[i < n - 1 ? i + 1 : close ? 0 : n - 1]!, l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1; return [p[0] - ((b[1] - a[1]) / l) * d, p[1] + ((b[0] - a[0]) / l) * d];
    });
    if (close) out.push(out[0]!); return out;
  }
  /** A row of fasteners `every` metres. */
  rivets(c: Chart, pts: readonly P2[], every = 0.04): void { const key = Math.round(every * 1000); let p = this.dots.get(key); if (!p) this.dots.set(key, p = new Path2D()); this.path(c, pts, false, p); }
  /** Gives an area its own shade of metal or paint. */
  tint(c: Chart, pts: readonly P2[], v = this.rnd()): void { this.tints.push({ p: this.path(c, pts, true), v }); }
  /** Access hatch: outline, fasteners and its own shade. */
  hatch(c: Chart, s: number, t: number, w: number, h: number, o: { round?: number; rivets?: number; tint?: number; skew?: number } = {}): void {
    const r = Math.min(o.round ?? 0.03, w / 2, h / 2), pts: P2[] = [], q = o.skew ?? 0;
    for (const [cx, cy, a0] of [[w / 2 - r, h / 2 - r, 0], [-w / 2 + r, h / 2 - r, 1], [-w / 2 + r, -h / 2 + r, 2], [w / 2 - r, -h / 2 + r, 3]] as const) for (let i = 0; i <= 3; i++) { const a = (a0 + i / 3) * Math.PI / 2, y = cy + Math.sin(a) * r; pts.push([s + cx + Math.cos(a) * r + y * q, t + y]); }
    this.tint(c, pts, o.tint); this.line(c, pts, { close: true }); if (o.rivets !== 0) this.rivets(c, this.offset(pts, 0.018, true), o.rivets ?? 0.045);
  }
  paint(c: Chart, pts: readonly P2[], color: string, cover = 0.5): void {
    const p = this.path(c, pts, true); this.c.fillStyle = color; this.c.fill(p); this.g.globalCompositeOperation = 'source-over'; this.g.fillStyle = `rgb(0,${Math.round(cover * 255)},0)`; this.g.fill(p);
  }
  stroke(c: Chart, pts: readonly P2[], color: string, w: number, cover = 0.5, dash?: number[]): void {
    const p = this.path(c, pts, false); for (const [x, s] of [[this.c, color], [this.g, `rgb(0,${Math.round(cover * 255)},0)`]] as const) { x.setLineDash(dash?.map((d) => d * this.k) ?? []); x.lineWidth = w * this.k; x.strokeStyle = s; x.stroke(p); x.setLineDash([]); }
  }
  /** Dirt carried aft by the air from a seam, vent or gun. */
  streak(c: Chart, s: number, t: number, l: number, w: number, a: number): void {
    const [x, y] = this.px(c, [s, t]), L = l * this.k, W = Math.max(1, w * this.k), f = this.g.createLinearGradient(x, 0, x + L, 0), v = Math.round(clamp(a) * 255);
    f.addColorStop(0, `rgb(${v},0,0)`); f.addColorStop(0.25, `rgb(${Math.round(v * 0.6)},0,0)`); f.addColorStop(1, 'rgb(0,0,0)');
    this.g.globalCompositeOperation = 'lighter'; this.g.fillStyle = f; this.g.beginPath(); this.g.moveTo(x, y - W * 0.25); this.g.lineTo(x + L, y - W * 0.5); this.g.lineTo(x + L, y + W * 0.5); this.g.lineTo(x, y + W * 0.25); this.g.fill(); this.g.globalCompositeOperation = 'source-over';
  }
  streaks(c: Chart, n: number, s: P2, t: P2, l: P2, a: P2, w: P2 = [0.01, 0.06]): void { const r = this.rnd; for (let i = 0; i < n; i++) this.streak(c, mix(s[0], s[1], r()), mix(t[0], t[1], r()), mix(l[0], l[1], r() ** 2), mix(w[0], w[1], r()), mix(a[0], a[1], r())); }
  /** Rows of tiny bars that read as stencilled servicing notes from a distance, and as nothing up close. */
  mark(c: Chart, s: number, t: number, w: number, rows: number, color: string, h = 0.012): void {
    const r = this.rnd; this.c.fillStyle = color; const up = c === 'side' ? -1 : 1;
    for (let i = 0; i < rows; i++) for (let x = 0; x < w * (i === rows - 1 ? 0.6 : 1);) { const l = h * (0.5 + r() * 0.9), [a, b] = this.px(c, [s + x, t + up * i * h * 2]); if (r() > 0.17) this.c.fillRect(a, b, l * this.k, h * this.k); x += l + h * 0.45; }
  }
  /** Louvres or a grille. */
  vent(c: Chart, s: number, t: number, w: number, h: number, n: number, color = '#0b0c0d'): void {
    this.hatch(c, s, t, w, h, { round: 0.015 }); for (let i = 0; i < n; i++) { const x = s - w / 2 + (w * (i + 0.6)) / (n + 0.2); this.stroke(c, [[x, t - h * 0.4], [x, t + h * 0.4]], color, (w / n) * 0.45); } this.streak(c, s, t, w * 6, h, 0.5);
  }

  /** Two textures. data: r distance to the nearest joint, g fasteners, b shade of the panel, a streaks. paint: colour, a share of paint. */
  finish(aniso: number): { data: THREE.DataTexture; paint: THREE.DataTexture } {
    const n = this.size, e = document.createElement('canvas'); e.width = e.height = n; const x = e.getContext('2d', { alpha: false, willReadFrequently: true })!;
    x.fillStyle = '#000'; x.fillRect(0, 0, n, n); x.lineJoin = 'miter'; x.lineCap = 'butt';
    const cone = (p: Path2D, top: number): void => { for (let i = 0; i < REACH * 2; i++) { const v = (i + 0.5) / (REACH * 2); if (v > top) break; x.lineWidth = 2 * REACH * (1 - i / (REACH * 2)); x.strokeStyle = `rgb(${Math.round(v * 255)},0,0)`; x.stroke(p); } };
    cone(this.lines, 1); x.globalCompositeOperation = 'lighten'; cone(this.thin, 0.86);
    x.lineCap = 'round'; x.strokeStyle = 'rgb(0,255,0)';
    for (const [every, p] of this.dots) { x.lineWidth = Math.max(1.15, 0.0075 * this.k); x.setLineDash([0.01, Math.max(2.6, (every / 1000) * this.k)]); x.stroke(p); } x.setLineDash([]);
    for (const { p, v } of this.tints) { x.fillStyle = `rgb(0,0,${Math.round(30 + v * 225)})`; x.fill(p); }
    const a = new Uint32Array(x.getImageData(0, 0, n, n).data.buffer), c = new Uint32Array(this.c.getImageData(0, 0, n, n).data.buffer), g = new Uint32Array(this.g.getImageData(0, 0, n, n).data.buffer);
    for (let i = 0; i < a.length; i++) { const m = g[i]!; a[i] = (a[i]! & 0xffffff) | ((m & 0xff) << 24); c[i] = (c[i]! & 0xffffff) | ((m & 0xff00) << 16); }
    const tex = (d: Uint32Array, srgb: boolean): THREE.DataTexture => {
      const t = new THREE.DataTexture(new Uint8Array(d.buffer), n, n, THREE.RGBAFormat); t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace; t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter; t.magFilter = THREE.LinearFilter; t.anisotropy = aniso; t.needsUpdate = true;
      // The pixels are on the graphics card after the first upload; do not keep 16 MB per sheet in memory.
      t.onUpdate = () => { t.image = { data: null as unknown as Uint8Array<ArrayBuffer>, width: n, height: n }; t.onUpdate = null; }; return t;
    };
    return { data: tex(a, false), paint: tex(c, true) };
  }
}
