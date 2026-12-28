import * as THREE from 'three';
import type { Engine } from '../engine/engine';
import { hazed } from '../engine/engine';
import { Builder } from '../jets/geo';
import { missile } from '../jets/parts';
import { Burners, Cones, Ribbons } from './air';
import { Glows, Sparks, type Spark } from './light';
import { noise3, puffAtlas } from './noise';
import { Puffs, WIND, type Puff } from './puffs';
import { barrel, scrap, wing } from './wreck';

/** World position at chapter time t. */
export type PathFn = (t: number, out: THREE.Vector3) => THREE.Vector3;
export type TurnFn = (t: number, out: THREE.Quaternion) => THREE.Quaternion;
export interface Script {
  flares?: { from: PathFn; start: number; count: number; every: number; spread?: number }[];
  missiles?: { path: PathFn; start: number; end: number }[];
  /** `drift` is the speed the wreck still has. `size` 1 is one fighter with fuel on board. */
  blasts?: { at: THREE.Vector3; drift: THREE.Vector3; time: number; size: number }[];
  trails?: { path: PathFn; turn: TurnFn; offsets: THREE.Vector3[]; start: number; end: number; life: number }[];
  burners?: { path: PathFn; turn: TurnFn; nozzles: THREE.Vector3[]; power: (t: number) => number; flat?: boolean; radius: number }[];
  vapour?: { path: PathFn; turn: TurnFn; start: number; end: number; radius: number }[];
}

const random = (seed: number): (() => number) => { let a = (Math.abs(Math.round(seed * 7919)) % 2147483646) + 1; return () => { a = (a * 48271) % 2147483647; return a / 2147483647; }; };
const V = (x = 0, y = 0, z = 0): THREE.Vector3 => new THREE.Vector3(x, y, z);
const ball = (r: () => number, out = V()): THREE.Vector3 => { const z = r() * 2 - 1, a = r() * Math.PI * 2, s = Math.sqrt(1 - z * z); return out.set(Math.cos(a) * s, z, Math.sin(a) * s); };

/** Something thrown into the air: linear drag and gravity, solved exactly. */
interface Thrown { p: THREE.Vector3; v: THREE.Vector3; t0: number; drag: number; g: number }
const where = (o: Thrown, t: number, out: THREE.Vector3): THREE.Vector3 => { const a = Math.max(0, t - o.t0), m = (1 - Math.exp(-o.drag * a)) / o.drag, fall = -o.g / o.drag; return out.copy(o.p).addScaledVector(o.v, m).addScaledVector(WIND, a * 0.5).add(tmp.set(0, fall * (a - m), 0)); };
const speed = (o: Thrown, t: number, out: THREE.Vector3): THREE.Vector3 => { const k = Math.exp(-o.drag * Math.max(0, t - o.t0)); return out.copy(o.v).multiplyScalar(k).add(tmp.set(0, (-o.g / o.drag) * (1 - k), 0)); };
const tmp = V();

interface Flare extends Thrown { burn: number; seed: number }
interface Piece extends Thrown { kind: 0 | 1 | 2; axis: THREE.Vector3; spin: number; scale: THREE.Vector3; hot: number }
interface Blast { at: THREE.Vector3; time: number; size: number; core: Thrown; pieces: Piece[] }

/** Everything that burns, smokes or condenses. `update` gives the same picture for the same time, whatever came before. */
export class Effects {
  private puffs!: Puffs; private glows!: Glows; private sparks!: Sparks; private ribbons!: Ribbons; private burners!: Burners; private cones!: Cones;
  private flares: Flare[] = []; private missiles: { path: PathFn; start: number; end: number; body: THREE.Mesh }[] = []; private blasts: Blast[] = [];
  private round!: THREE.BufferGeometry; private paint!: THREE.MeshStandardMaterial; /** Wings, pieces of body, scrap. */ private wreck!: THREE.InstancedMesh[]; private ready = false;
  private readonly solid = new THREE.Group(); private readonly soft = new THREE.Group();
  constructor(private readonly engine: Engine) {}

  async init(): Promise<void> {
    if (this.ready) return; const e = this.engine, noise = noise3(e), atlas = puffAtlas(e, noise); await new Promise((ok) => setTimeout(ok));
    this.puffs = new Puffs(e, noise, atlas); this.glows = new Glows(e, noise); this.sparks = new Sparks(e); this.ribbons = new Ribbons(e, noise); this.burners = new Burners(e, noise); this.cones = new Cones(e, noise);
    this.soft.add(this.puffs.mesh, this.glows.mesh, this.sparks.mesh, this.ribbons.mesh, this.burners.group, this.cones.group);
    const b = new Builder(1.45); missile(b, 0, 0, 0, { l: 2.9 }); this.round = b.build(); this.paint = hazed(new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.42, metalness: 0.15 }), e.shared, 'round');
    const metal = hazed(new THREE.MeshStandardMaterial({ color: 0x35332f, roughness: 0.62, metalness: 0.55, side: THREE.DoubleSide }), e.shared, 'scrap');
    this.wreck = ([[wing(), 8], [barrel(), 8], [scrap(), 128]] as const).map(([g, n]) => { const w = new THREE.InstancedMesh(g, metal, n); w.count = 0; w.frustumCulled = false; w.castShadow = true; this.solid.add(w); return w; });
    e.place(this.solid, 'opaque'); e.place(this.soft, 'blend'); this.ready = true; this.clear();
  }

  clear(): void { if (this.ready) this.script({}); }

  script(s: Script): void {
    if (!this.ready) return; const puffs: Puff[] = [], sparks: Spark[] = [], /** Fewer puffs on slow devices: they are drawn out by the same share, so trails stay closed. */ q = this.engine.frame.quality.particles, v0 = V(), v1 = V();
    const vel = (f: PathFn, t: number): THREE.Vector3 => f(t + 0.02, v1).sub(f(t - 0.02, v0)).multiplyScalar(25).clone();

    this.flares = [];
    for (const [k, f] of (s.flares ?? []).entries()) for (let i = 0; i < f.count; i++) {
      // Thrown out of both sides of the belly in turn, down and back.
      const r = random(k * 101 + i * 7 + f.start), t0 = f.start + i * f.every + (r() - 0.5) * f.every * 0.3, w = f.spread ?? 1, side = i % 2 ? 1 : -1, v = vel(f.from, t0), u = v.clone().normalize(), x = V().crossVectors(u, V(0, 1, 0)).normalize(), o: Flare = { p: f.from(t0, V()).addScaledVector(x, side * 0.8).addScaledVector(u, -2.5), v: v.multiplyScalar(0.9).addScaledVector(x, side * (9 + r() * 15) * w).add(V((r() - 0.5) * 5 * w, (-11 - r() * 10) * w, (r() - 0.5) * 5 * w)), t0, drag: 0.95 + r() * 0.35, g: 9.8, burn: 3.6 + r() * 1.3, seed: r() * 100 };
      o.p.y -= 0.7; this.flares.push(o); const p = V(), z = V(), gap = 0.5 / q;
      for (let a = 0.03, n = 0; a < o.burn; n++) {
        const at = t0 + a; where(o, at, p); speed(o, at, z); const now = z.length(), old = a / o.burn, big = 0.6 + 0.5 * r();
        puffs.push({ p: p.clone(), born: at, life: (4.2 + r() * 3.2) * (1 - 0.3 * old), v: z.clone().multiplyScalar(0.3).addScaledVector(ball(r), 1.6), drag: 2.4, r0: 0.26 * big, r1: (1.7 + 1.9 * r()) * big * (1.1 - 0.35 * old), grow: 0.62, white: 0.9 + r() * 0.1, opacity: 0.62 * (1 - 0.45 * old), heat: 1.15, cool: 9, metal: 1, rise: 0.7, curl: 0.75, billow: n % 3 === 0, stretch: Math.min(0.9, now * 0.012) / q });
        // Close together while it is slow, further apart but drawn out while it is fast.
        a += (gap * (0.55 + Math.min(1, now / 90))) / Math.max(now, 5); }
      for (let a = 0; a < o.burn * 0.95; a += 0.013 / q) { const at = t0 + a + r() * 0.01; where(o, at, p); speed(o, at, z); sparks.push({ p: p.clone(), v: z.clone().multiplyScalar(0.75).addScaledVector(ball(r), 3 + 15 * r() ** 2), born: at, life: 0.16 + 0.6 * r() ** 2, heat: 0.7 + 0.5 * r(), size: 0.014 + 0.016 * r() }); }
    }

    for (const m of this.missiles) this.solid.remove(m.body); this.missiles = (s.missiles ?? []).map((m) => { const body = new THREE.Mesh(this.round, this.paint); body.castShadow = true; body.visible = false; this.solid.add(body); return { ...m, body }; });
    for (const [k, m] of this.missiles.entries()) {
      const r = random(k * 37 + 3), p = V(), u = V(); for (let t = m.start + 0.12; t < m.end;) {
        const v = vel(m.path, t), n = Math.max(1, v.length()), old = (t - m.start) / (m.end - m.start), thick = old < 0.85 ? 1 : 1 - (old - 0.85) * 4; u.copy(v).divideScalar(n); m.path(t, p).addScaledVector(u, -1.7);
        puffs.push({ p: p.clone().addScaledVector(ball(r), 0.08), born: t, life: 9 + r() * 7, v: v.multiplyScalar(-0.06).addScaledVector(ball(r), 1.1), drag: 2.2, r0: 0.3 + 0.12 * r(), r1: 2.6 + 2.2 * r(), grow: 0.42, white: 0.96, opacity: 0.8 * thick, heat: 0.95, cool: 26, metal: 0, rise: 0.25, curl: 1.25, billow: r() > 0.4, stretch: 0.55 / q });
        t += (0.8 / q) / n; }
    }

    this.blasts = (s.blasts ?? []).map((b, k): Blast => {
      const r = random(k * 53 + 11), S = b.size, core: Thrown = { p: b.at.clone(), v: b.drift.clone(), t0: b.time, drag: 1.5, g: -2.4 }, p = V(), d = V(), n = (x: number): number => Math.round(x * q);
      const cloud = (at: THREE.Vector3, late: number, count: number, reach: number, kind: 0 | 1 | 2): void => { for (let i = 0; i < count; i++) {
        ball(r, d); d.y = d.y * 0.85 + 0.12; const far = r() ** 0.45, push = reach * far, drag = 2 + r() * 0.9, born = b.time + late + r() * (kind === 2 ? 0.5 : 0.045), own = d.clone().multiplyScalar(push * drag);
        // Every puff starts with the speed the burning cloud has at that moment.
        const start = where(core, born, V()).add(at).addScaledVector(d, 0.6 * S), v = own.add(speed(core, born, V()).multiplyScalar(drag / 1.75)); const heat = kind === 2 ? 1.05 * r() : 1.35 + 0.5 * r() - 0.25 * far;
        puffs.push({ p: start, born, life: kind === 0 ? 2.4 + r() * 2 : 12 + r() * 10, v, drag, r0: (kind === 0 ? 1.3 : 1.6) * S * (0.6 + r() * 0.8), r1: (kind === 0 ? 5 : kind === 1 ? 8.5 : 11) * S * (0.5 + 0.9 * r()), grow: kind === 0 ? 2.8 : kind === 1 ? 0.75 : 0.4, white: kind === 0 ? 0.02 : 0.04 + 0.02 * r(), opacity: kind === 0 ? 1.1 : 1.25, heat, cool: kind === 0 ? 0.85 + r() * 0.7 : 1.3 + r() * 1.4, metal: 0, rise: 2.2 + 2.6 * r(), curl: 1.7 * S, billow: true, core: b.at.clone().addScaledVector(b.drift, 0.62), coreR: 9 * S }); } };
      cloud(V(), 0, n(100), 11 * S, 0); cloud(V(), 0.05, n(230), 17 * S, 1); cloud(V(0, 1, 0), 0.35, n(130), 13 * S, 2);
      // A second tank goes up a moment later, off to one side.
      const second = ball(r).multiplyScalar(4.5 * S); cloud(second, 0.17, n(46), 8 * S, 0); cloud(second, 0.2, n(80), 12 * S, 1);
      const pieces = Array.from({ length: 34 }, (_, i): Piece => { ball(r, d); const big = i < 4, f = big ? 14 + r() * 16 : 26 + r() * 62; return { p: b.at.clone().addScaledVector(d, S), v: b.drift.clone().multiplyScalar(big ? 1.5 : 1.15).addScaledVector(d, f * S).add(V(0, 9 * r(), 0)), t0: b.time, drag: big ? 0.28 : 0.5 + r() * 0.6, g: 9.8, kind: i < 2 ? 0 : i < 4 ? 1 : 2, axis: ball(r), spin: (r() - 0.5) * (big ? 7 : 26), scale: big ? V(1, 1, 1).multiplyScalar(S * (0.85 + r() * 0.3)) : V(0.14 + r() * 0.42, 0.25, 0.12 + r() * 0.36).multiplyScalar(S), hot: big ? 1 : r() }; });
      for (const [i, o] of pieces.entries()) if (i < 15) {
        const big = i < 4, long = big ? 6.5 : 1.1 + r() * 1.6, z = V(); for (let a = 0.05; a < long;) { const t = b.time + a; where(o, t, p); speed(o, t, z); const e = 1 - a / long; puffs.push({ p: p.clone(), born: t, life: big ? 5 + 4 * r() : 2 + 2.4 * r(), v: z.clone().multiplyScalar(0.25).addScaledVector(ball(r), big ? 2 : 1), drag: 2.2, r0: (big ? 0.6 : 0.2) * S, r1: (big ? 3.6 : 1.3) * S * (0.45 + 1.1 * r()), grow: 0.7, white: big ? 0.015 : 0.05, opacity: (big ? 1.0 : 0.75) * (0.3 + 0.7 * e), heat: (big ? 1.25 : 1.05) * (0.45 + 0.55 * e), cool: big ? 3.2 : 5.5, metal: 0, rise: 1, curl: big ? 1.5 : 0.9, billow: r() > 0.25, stretch: (big ? 0.5 : 0.4) / q }); a += ((big ? 0.85 : 0.6) / q) / Math.max(8, z.length()); }
      }
      for (let i = 0; i < 420 * q; i++) { ball(r, d); sparks.push({ p: b.at.clone(), v: b.drift.clone().multiplyScalar(0.9).addScaledVector(d, (20 + 95 * r() ** 1.5) * S), born: b.time + r() * 0.06, life: 0.4 + 1.6 * r() ** 2, heat: 0.75 + 0.5 * r(), size: 0.02 + 0.035 * r() }); }
      return { at: b.at, time: b.time, size: S, core, pieces };
    });
    this.puffs.load(puffs); this.sparks.load(sparks); this.ribbons.load(s.trails ?? []); this.burners.load(s.burners ?? []); this.cones.load(s.vapour ?? []);
  }

  update(tau: number): void {
    if (!this.ready) return; const g = this.glows, p = V(), z = V(), a = V(), b = V(), m = new THREE.Matrix4(), q = new THREE.Quaternion();
    // Fire is judged against the exposure: in the dark city it would otherwise burn the whole picture white.
    const gain = 0.5 / Math.max(0.05, this.engine.frame.light.exposure); g.begin(tau, gain);
    this.puffs.update(tau, gain); this.sparks.update(tau, gain); this.ribbons.update(tau); this.burners.update(tau, gain); this.cones.update(tau);
    for (const f of this.flares) {
      const t = tau - f.t0; if (t < 0 || t > f.burn) continue; where(f, tau, p); speed(f, tau, z);
      // Magnesium never burns evenly: fast random flicker on top of a slower surge.
      const n = (k: number, s: number): number => { const x = tau * k + f.seed * s, i = Math.floor(x), u = x - i, h = (j: number): number => { const y = Math.sin(j * 12.9898 + f.seed * 78.233 + s) * 43758.5453; return y - Math.floor(y); }; return h(i) + (h(i + 1) - h(i)) * u * u * (3 - 2 * u); };
      const flick = 0.45 + 0.75 * n(47, 1) * n(23, 3) + 0.4 * n(9, 7), live = Math.min(1, t / 0.05) * (1 + 1.6 * Math.exp(-t * 7)) * Math.min(1, (f.burn - t) / 0.7) ** 1.5, I = flick * live;
      g.flame(p, 0.34 + 0.1 * flick, z.multiplyScalar(-0.022 - 0.012 * n(31, 5)), [1, 0.93, 0.84], 1500 * I, f.seed); g.flame(p, 0.62, z.multiplyScalar(1.9), [1, 0.62, 0.34], 70 * I, f.seed + 3); g.halo(p, 5 + 2 * flick, [1, 0.72, 0.46], 9 * I); g.halo(p, 0.95, [1, 0.94, 0.88], 260 * I);
    }
    for (const o of this.missiles) {
      const on = tau >= o.start && tau < o.end; o.body.visible = on; if (!on) continue; o.path(tau, p); o.path(tau + 0.015, a); o.path(tau - 0.015, b); z.subVectors(a, b).normalize(); o.body.position.copy(p); m.lookAt(b.set(0, 0, 0), z, a.set(0, 1, 0)); o.body.quaternion.setFromRotationMatrix(m);
      const f = 0.85 + 0.15 * Math.sin(tau * 171) * Math.sin(tau * 97), t = Math.min(1, (tau - o.start) / 0.06); p.addScaledVector(z, -1.55); g.flame(p, 0.15, a.copy(z).multiplyScalar(-2.4 * f), [1, 0.82, 0.58], 900 * f * t, 1.3); g.flame(p, 0.3, a.copy(z).multiplyScalar(-3.8 * f), [1, 0.5, 0.2], 60 * f * t, 4.1); g.halo(p.addScaledVector(z, -0.5), 2.6, [1, 0.6, 0.32], 9 * f * t); g.halo(p, 0.6, [1, 0.88, 0.7], 170 * f * t);
    }
    const n = [0, 0, 0]; for (const o of this.blasts) {
      const t = tau - o.time, S = o.size; if (t < 0) continue; where(o.core, tau, p); const flash = Math.min(1, t / 0.012) * Math.exp(-t / 0.032); if (flash > 0.002) { g.halo(p, 46 * S, [1, 0.8, 0.56], 240 * flash); g.halo(p, 11 * S, [1, 0.95, 0.86], 3000 * flash); }
      const glow = Math.min(1, t / 0.05) * Math.exp(-t / 0.26); if (glow > 0.004) g.halo(p, 34 * S, [1, 0.42, 0.13], 9 * glow);
      for (const [i, d] of o.pieces.entries()) { const w = this.wreck[d.kind]!; if (n[d.kind]! >= w.instanceMatrix.count || t > 14) continue; where(d, tau, a); q.setFromAxisAngle(d.axis, d.spin * (1 - Math.exp(-t * 0.35)) / 0.35 + i); m.compose(a, q, d.scale); w.setMatrixAt(n[d.kind]!++, m); const h = d.hot * Math.exp(-t * (i < 4 ? 0.35 : 1.4)); if (h > 0.03 && i < 22) g.halo(a, i < 4 ? 3.5 : 1.2, [1, 0.5, 0.2], (i < 4 ? 40 : 55) * h * (0.7 + 0.3 * Math.sin(tau * 60 + i * 9))); }
    }
    for (const [i, w] of this.wreck.entries()) { w.count = n[i]!; w.visible = n[i]! > 0; w.instanceMatrix.needsUpdate = true; } g.end();
  }
}

/** Lab bench: show = flares, missile, blast, trails, burner, vapour, duel. Extra: gen (jet to draw), hide=1 (no jet), power, h (height), view numbers through cam=. */
export async function bench(engine: Engine, q: URLSearchParams): Promise<(t: number) => void> {
  const show = q.get('show') ?? 'flares', gen = Number(q.get('gen') ?? 4) as 1 | 2 | 3 | 4 | 5, h = Number(q.get('h') ?? 400), t0 = performance.now(), fx = new Effects(engine); await fx.init(); console.info(`THREE effects ready in ${Math.round(performance.now() - t0)} ms`);
  const { createJet } = await import('../jets'), { flying, chase } = await import('../film/flight'), jet = q.has('hide') ? null : await createJet(gen, engine); if (jet) { engine.place(jet.object); jet.setGear(0); }
  const S = 190, level = show === 'burner' || show === 'vapour', path: PathFn = (t, o) => (level ? o.set(0, h, -S * t) : o.set(66 * Math.sin(t * 0.62), h + 16 * Math.sin(t * 0.8), -S * t)), turn = flying(path), hunter: PathFn = (t, o) => o.set(50 * Math.sin((t - 1.1) * 0.62), h - 6, 250 - S * t), m = chase(hunter, path, 1.5, 4.7), power = Number(q.get('power') ?? 1.9), hit = 1;
  const s: Script = show === 'flares' ? { flares: [{ from: path, start: 0, count: 16, every: 0.11, spread: 1.4 }, { from: path, start: 3, count: 12, every: 0.13, spread: 1 }] } : show === 'missile' ? { missiles: [{ path: m, start: 1.5, end: 4.7 }], flares: [{ from: path, start: 1.9, count: 16, every: 0.11, spread: 1.4 }] } : show === 'blast' ? { blasts: [{ at: path(hit, V()), drift: path(hit + 0.05, V()).sub(path(hit, V())).multiplyScalar(20 * 0.42), time: hit, size: 1 }] }
    : show === 'trails' ? { trails: [{ path, turn, offsets: jet ? [...jet.wingtips] : [V(5, 0, 0), V(-5, 0, 0)], start: -5, end: 1e3, life: 1.2 }] } : show === 'vapour' ? { vapour: [{ path, turn, start: -1, end: 1e3, radius: 7.5 }], burners: jet ? [{ path, turn, nozzles: jet.nozzles, power: () => power, flat: gen === 5, radius: gen === 1 ? 0.33 : 0.45 }] : [] } : { burners: [{ path, turn, nozzles: jet ? jet.nozzles : [V(0, 0, 0)], power: () => power, flat: gen === 5, radius: gen === 5 ? 0.5 : gen === 1 ? 0.33 : 0.42 }] };
  const t1 = performance.now(); fx.script(s); console.info(`THREE script ${Math.round(performance.now() - t1)} ms`); engine.shadowRange = 20; const cam = engine.camera, at = V(), off = V(...((q.get('off') ?? { flares: '-34,9,-46', missile: '-30,8,60', blast: '-46,8,-52', trails: '16,7,34', burner: '9,2.6,22', vapour: '22,5,-14' }[show] ?? '0,5,40').split(',').map(Number) as [number, number, number])), look = V(...((q.get('look') ?? '0,0,0').split(',').map(Number) as [number, number, number]));
  return (t) => {
    if (jet) { path(t, jet.object.position); turn(t, jet.object.quaternion); jet.setThrottle(level ? power : 1); jet.object.visible = !(show === 'blast' && t >= hit + 0.03); }
    fx.update(t); const c = show === 'blast' ? Math.min(t, hit) + 0.42 * Math.max(0, 1 - Math.exp(-0.42 * (t - hit))) / 0.42 * (t > hit ? 1 : 0) : show === 'missile' && q.has('ride') ? t : t; if (show === 'missile' && q.has('ride')) { m(t, at); m(t + 0.04, off).sub(at).normalize(); cam.position.copy(at).addScaledVector(off, -7.5).add(V(2.1, 1.5, 0)); path(t, at); cam.lookAt(at); engine.focus.copy(cam.position); return; }
    path(c, at); engine.focus.copy(at); if (q.has('cam')) return; cam.position.copy(at).add(off); cam.lookAt(at.add(look));
  };
}
