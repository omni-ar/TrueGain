import * as THREE from 'three';
import type { Engine } from '../engine/engine';
import { add, Builder, clamp, cross, inset, lerp3, mix, smooth, steps, sub, unit, type Flap, type P2, type V3, type Wing } from './geo';
import { depthMaterial, flat, glassMaterial, occlusion, partsMaterial, rig, skinMaterial, type Rig, type Style } from './materials';
import { use, well } from './parts';
import type { Sheet } from './sheet';

export interface Jet {
  gen: 1 | 2 | 3 | 4 | 5;
  /** Nose along -Z, up +Y, metres, origin at the centre of mass. */
  object: THREE.Group;
  length: number;
  nozzles: THREE.Vector3[];
  rails: THREE.Vector3[];
  wingtips: [THREE.Vector3, THREE.Vector3];
  /** Height of the origin above the ground when standing on its wheels. */
  belly: number;
  /** 0 idle, 1 full dry power, 1..2 afterburner. */
  setThrottle(x: number): void;
  /** -1..1 each, in the sense of a positive turn about z, x and y: left wing down, nose up, nose left. */
  setControls(roll: number, pitch: number, yaw: number): void;
  /** 0 up, 1 down. */
  setGear(x: number): void;
}

interface Pose { roll: number; pitch: number; yaw: number; gear: number; power: number }
interface Bone { at: V3; axis: V3; /** side is 1 on the right, -1 on the left */ turn?: (p: Pose, side: number) => number; /** scales across the axis */ grow?: (p: Pose) => number; hide?: (p: Pose) => boolean }

/** Where the parts of one aircraft are collected. Everything here is in stations: s metres behind the nose. */
export class Kit {
  readonly skin: Builder; readonly parts: Builder; readonly glass: Builder; readonly rig: Rig;
  readonly pairs = new Set<number>();
  readonly bones: (Bone & { side: number })[] = [{ at: [0, 0, 0], axis: [1, 0, 0], side: 1 }];
  private wells = 0;
  constructor(readonly engine: Engine, readonly gen: 1 | 2 | 3 | 4 | 5, readonly cg: number) { this.skin = new Builder(cg); this.parts = new Builder(cg); this.glass = new Builder(cg); this.rig = rig(cg); }

  bone(b: Bone, pair = false): number {
    const i = this.bones.length; this.bones.push({ ...b, side: 1 });
    // A mirrored rotation keeps the x part of its axis and turns the other two round.
    if (pair) { this.pairs.add(i); this.bones.push({ ...b, at: [-b.at[0], b.at[1], b.at[2]], axis: [b.axis[0], -b.axis[1], -b.axis[2]], side: -1 }); }
    return i;
  }
  /** Flap hinged on a wing. Positive angles push the trailing edge down (right, for a fin). */
  flap(w: Wing, a: number, b: number, h: number, turn: Bone['turn'], pair = true): Flap { const p = w.hinge(a, h), q = w.hinge(b, h); return { a, b, h, bone: this.bone({ at: p, axis: unit(sub(q, p)), turn }, pair) }; }
  /** Right half of everything built by `f`, copied to the left. */
  both(f: () => void): void { const m = [this.skin, this.parts, this.glass].map((b) => [b, b.mark()] as const); f(); for (const [b, k] of m) b.mirror(k, this.pairs); }

  /** Body with an open front: outer skin, rounded lip and a duct running in. Sections are half outlines, or whole loops when `closed`. */
  intake(section: (s: number) => readonly P2[], s0: number, outer: readonly number[], o: { t: number; depth: number; rake?: (x: number, y: number) => number; reach?: number; closed?: boolean; hard?: readonly number[]; end?: (p: P2, t: number) => P2; tone?: string; /** colour of the first stretch, as on the outside */ front?: string }): void {
    const first = section(s0), n = first.length, arc = 7, reach = o.reach ?? 1.5, rake = o.rake ?? ((): number => 0), rows: { p: readonly P2[]; s: number }[] = [];
    for (let i = 0; i < arc; i++) { const a = Math.PI * (1 - i / arc); rows.push({ p: inset(first, o.t * (1 - Math.cos(a)), o.closed), s: s0 + o.t * 1.4 * (1 - Math.sin(a)) }); }
    for (const s of outer) if (s > s0 + o.t * 1.5) rows.push({ p: section(s), s });
    const put = (r: { p: readonly P2[]; s: number }, j: number, k: number): V3 => { const q = r.p[j]!; return [q[0], q[1], r.s + rake(first[j]![0], first[j]![1]) * clamp(1 - (r.s - s0) / k) ** 1.5]; };
    const cut = [0, ...(o.hard ?? []), n - 1];
    for (let k = 0; k < cut.length - 1; k++) { const a = cut[k]!; this.skin.grid(rows.length, cut[k + 1]! - a + 1, (i, j) => put(rows[i]!, a + j, reach), { wrap: o.closed && cut.length === 2, sym: o.closed ? 0 : (k ? 0 : 1) | (k === cut.length - 2 ? 2 : 0) }); }
    const b = this.parts, inner = inset(first, o.t * 2, o.closed), c = inner.reduce<P2>((m, p) => [m[0] + p[0] / n, m[1] + p[1] / n], [0, 0]), end = o.end ?? ((p: P2, t: number): P2 => (o.closed ? [mix(p[0], c[0], t * 0.18), mix(p[1], c[1], t * 0.18)] : [p[0] * (1 - t * 0.12), p[1] * (1 - t * 0.12)]));
    use(b, o.tone ?? '#b9bab6', 0.55, 0.05); const m = 14;
    b.grid(m + 1, n, (i, j) => { const t = i / m, q = end(inner[j]!, t); return put({ p: inner.map(() => q), s: s0 + o.t * 1.4 + t * o.depth }, j, o.depth * 0.7); }, { flip: true, wrap: o.closed, sym: o.closed ? 0 : 3, color: (i) => lerp3(flat(o.front ?? o.tone ?? '#b9bab6'), flat(o.tone ?? '#b9bab6'), smooth(0.12, 0.3, i / m)) });
    // The compressor face closes the duct.
    use(b, '#3a3c3e', 0.4, 0.8); const e = inner.map((p) => end(p, 1)), z = s0 + o.t * 1.4 + o.depth, k: V3 = [o.closed ? c[0] : 0, c[1], z], hub = b.vertex(k, [0, 0, -1]), ring = e.map((p) => b.vertex([p[0], p[1], z], [0, 0, -1])); for (let j = 0; j < n - 1; j++) b.tri(hub, ring[j]!, ring[j + 1]!);
  }

  /** Wheel well with its opening in the skin and a door hinged at the inner (-1) or outer (1) edge. `under(s, x)` is the height of the belly. */
  bay(x0: number, x1: number, s0: number, s1: number, under: (s: number, x: number) => number, depth: number, doors: readonly { x0: number; x1: number; s0?: number; s1?: number; edge: -1 | 1; open: number; stay?: boolean }[]): void {
    const low = Math.max(under(s0, x1), under(s1, x1), under(s0, Math.max(0, x0)), under(s1, Math.max(0, x0))); const i = this.wells++; this.rig.uWells.value[i]!.set(x0 <= 0 ? -1 : x0, x1, s0, s1); this.rig.uWellY.value[i] = low + 0.1;
    const b = this.parts; b.bone = this.bone({ at: [0, 0, 0], axis: [1, 0, 0], hide: (p) => p.gear < 0.01 }); well(b, Math.max(0, x0), x1, s0, s1, Math.max(low, under((s0 + s1) / 2, x1)) + 0.02, low + depth); b.bone = 0;
    for (const d of doors) {
      const a = d.s0 ?? s0, z = d.s1 ?? s1, hx = d.edge < 0 ? d.x0 : d.x1, p: V3 = [hx, under(a, hx), a], q: V3 = [hx, under(z, hx), z];
      const k = this.bone({ at: p, axis: unit(sub(q, p)), turn: (v) => d.edge * d.open * (d.stay ? smooth(0, 0.35, v.gear) : smooth(0, 0.35, v.gear)) }, true), at = (r: number, c: number, up: number): V3 => { const s = mix(a, z, r / 10), x = mix(d.x0, d.x1, c / 6); return [x, under(s, x) + up, s]; };
      this.skin.bone = k; this.skin.data = [1, 0, 0]; this.skin.grid(11, 7, (r, c) => at(r, 6 - c, -0.002), {}); this.skin.bone = 0;
      b.bone = k; use(b, '#b4b8ac', 0.6); b.grid(11, 7, (r, c) => at(r, c, 0.022), {}); for (let r = 1; r < 10; r += 2) b.tube(Array.from({ length: 5 }, (_, c) => { const w = at(r, 0.5 + c * 1.25, 0.03); return w; }), 0.012, 5);
      const rim: V3[] = [...Array.from({ length: 11 }, (_, r) => at(r, 0, 0)), ...Array.from({ length: 7 }, (_, c) => at(10, c, 0)), ...Array.from({ length: 11 }, (_, r) => at(10 - r, 6, 0)), ...Array.from({ length: 7 }, (_, c) => at(0, 6 - c, 0))]; b.grid(2, rim.length, (r, c) => add(rim[c]!, [0, r * 0.024 - 0.002, 0]), {}); b.bone = 0;
    }
  }
  /** Bone for a leg that swings up by `angle` about an axis. */
  swing(at: V3, axis: V3, angle: number, pair: boolean): number { return this.bone({ at, axis: unit(axis), turn: (p) => angle * (1 - smooth(0.25, 1, p.gear)), hide: (p) => p.gear < 0.02 }, pair); }

  async finish(o: { sheet: Sheet; style: Style; length: number; nozzles: V3[]; rails: V3[]; tip: V3; ground: number; glass: { tint: string; amount: number; f0: string }; pit?: [number, number, number, number]; cook?: (x: number) => number }): Promise<Jet> {
    const { engine, rig: r, cg } = this, root = new THREE.Group(), pose: Pose = { roll: 0, pitch: 0, yaw: 0, gear: 1, power: 0 };
    if (o.pit) r.uPit.value.set(...o.pit);
    const v = new THREE.Vector3(), w = new THREE.Vector3(), q = new THREE.Quaternion(), m = new THREE.Matrix4();
    const apply = (): void => {
      this.bones.forEach((b, i) => {
        const out = r.uBones.value[i]!; v.set(b.at[0], b.at[1], b.at[2] - cg); if (b.hide?.(pose)) { out.makeScale(0, 0, 0).setPosition(v); return; }
        q.setFromAxisAngle(w.set(...b.axis), b.turn?.(pose, b.side) ?? 0); const g = b.grow?.(pose) ?? 1;
        out.compose(v, q, w.set(g, g, 1)).multiply(m.makeTranslation(-v.x, -v.y, -v.z));
      }); r.uGear.value = pose.gear;
    };
    // Pauses let the page draw a frame between the heavy steps.
    const rest = (): Promise<void> => new Promise((ok) => setTimeout(ok)); await rest(); const skin = this.skin.build(), parts = this.parts.build(), geos = [skin, parts], group = (g: THREE.BufferGeometry, mat: THREE.Material, name: string): THREE.Mesh => { const e = new THREE.Mesh(g, mat); e.name = name; root.add(e); return e; }; await rest();
    // The skin is measured with the gear up and doors shut, the rest with everything hanging out.
    const half = engine.frame.quality.tier === 0 ? 24 : 56, t1 = performance.now(); apply(); occlusion(engine, geos, r, half, 1); pose.gear = 0; apply(); occlusion(engine, geos, r, half, 0); const t2 = performance.now(); await rest();
    const a = group(skin, skinMaterial(engine, o.style, o.sheet, cg, r), 'skin'), b = group(parts, partsMaterial(engine, r), 'parts'); a.customDepthMaterial = depthMaterial(r, true); b.customDepthMaterial = depthMaterial(r, false); (a.material as THREE.Material).shadowSide = THREE.DoubleSide; a.castShadow = b.castShadow = a.receiveShadow = b.receiveShadow = true;
    if (this.glass.count) { const g = group(this.glass.build(), glassMaterial(engine, o.glass.tint, o.glass.amount, o.glass.f0), 'glass'); g.renderOrder = 2; }
    console.debug(`jet ${this.gen}: occlusion ${Math.round(t2 - t1)} ms, meshes and sheet ${Math.round(performance.now() - t2)} ms`);
    const at = (p: V3): THREE.Vector3 => new THREE.Vector3(p[0], p[1], p[2] - cg);
    return {
      gen: this.gen, object: root, length: o.length, nozzles: o.nozzles.map(at), rails: o.rails.map(at), wingtips: [at([-o.tip[0], o.tip[1], o.tip[2]]), at(o.tip)], belly: -o.ground,
      setThrottle: (x) => { pose.power = clamp(x, 0, 2); r.uGlow.value = o.cook?.(pose.power) ?? pose.power; r.uHot.value = 0.5 / Math.max(0.05, engine.frame.light.exposure); apply(); },
      setControls: (roll, pitch, yaw) => { pose.roll = clamp(-roll, -1, 1); pose.pitch = clamp(pitch, -1, 1); pose.yaw = clamp(-yaw, -1, 1); apply(); },
      setGear: (x) => { pose.gear = clamp(x); apply(); },
    };
  }
}

/** Canopy: a smooth bubble over the cockpit opening. Halves run from the crown (u = 0) to the sill (u = 1). */
export class Canopy {
  constructor(readonly s0: number, readonly s1: number, readonly top: (s: number) => number, readonly width: (s: number) => number, readonly sill: (s: number, x: number) => number, readonly full = 2.2) {}
  at(s: number, u: number): V3 { const a = u * Math.PI / 2, w = this.width(s), y = this.sill(s, w) - 0.012, k = 2 / this.full; return [w * Math.sin(a) ** k, y + (Math.max(this.top(s), y) - y) * Math.cos(a) ** k, s]; }
  normal(s: number, u: number): V3 { const e = 1e-3, a = this.at(s + 0.01, u), b = this.at(s - 0.01, u), n = unit(cross(sub(a, b), sub(this.at(s, Math.min(1, u + e)), this.at(s, Math.max(0, u - e))))); return u < 1e-3 ? unit([0, n[1], n[2]]) : n; }
  glass(k: Kit, rows = 44, cols = 20): void { k.both(() => { const ss = steps(this.s0, this.s1, rows); k.glass.grid(rows + 1, cols + 1, (i, j) => this.at(ss[i]!, j / cols), { sym: 1 }); }); }
  /** Metal strip laid on the glass along points [s, u]. */
  strap(b: Builder, path: readonly P2[], w: number, lift = 0.01): void {
    const fine: P2[] = []; for (let i = 0; i < path.length - 1; i++) for (let j = 0; j < 8; j++) fine.push([mix(path[i]![0], path[i + 1]![0], j / 8), mix(path[i]![1], path[i + 1]![1], j / 8)]); fine.push(path[path.length - 1]! as P2);
    const p = fine.map((q) => this.at(q[0], q[1])), n = fine.map((q) => this.normal(q[0], q[1]));
    b.grid(p.length, 6, (i, j) => { const t = unit(sub(p[Math.min(p.length - 1, i + 1)]!, p[Math.max(0, i - 1)]!)), side = unit(cross(n[i]!, t)), [x, h] = ([[-0.5, -0.02], [-0.5, lift * 0.7], [-0.4, lift], [0.4, lift], [0.5, lift * 0.7], [0.5, -0.02]] as P2[])[j]!; return add(add(p[i]!, side, x * w), n[i]!, h); }, {});
  }
}
export { lerp3 };
