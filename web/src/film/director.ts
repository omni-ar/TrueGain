import * as THREE from 'three';
import type { Engine } from '../engine/engine';
import { Effects } from '../fx';
import { createCovered, createJet, type Jet } from '../jets';
import { prepareLand } from '../world/_landready';
import { type ChapterId, type Gen, NEEDS, type Play, PLAYS, type Shot } from './chapters';

const FADE = 0.55;
/** The places with ground in them, in the order the film reaches them. */
const LAND = ['ridge', 'valley', 'city', 'high'] as const;

/** Plays the chapter the reader has scrolled to. Each chapter runs in real time; a change of chapter hides behind cloud. */
export class Director {
  private readonly jets = new Map<Gen, Jet>();
  private readonly building = new Map<Gen, Promise<Jet>>();
  private readonly effects: Effects;
  private covered: THREE.Group | null = null;
  private play: Play | null = null;
  private current: ChapterId | null = null;
  private wanted: ChapterId = 'open';
  private queued: { play: Play; done: () => void } | null = null; private showing: (() => void) | null = null;
  private started = 0;
  private fade = 1;
  /** Places whose ground still has to be built. */
  private readonly ahead = [...LAND];
  private built = false;
  private readonly pos = new THREE.Vector3(); private readonly look = new THREE.Vector3(); private readonly right = new THREE.Vector3(); private readonly q = new THREE.Quaternion();
  /** Chapter time to hold on, for stills and for readers who prefer no motion. */
  frozen: number | null = null;

  constructor(private readonly engine: Engine) { this.effects = new Effects(engine); }

  async init(first: ChapterId = 'open'): Promise<void> {
    await this.effects.init();
    this.wanted = first;
    await this.prepare(first);
  }

  private jet(gen: Gen): Promise<Jet> {
    let p = this.building.get(gen);
    if (!p) {
      p = createJet(gen, this.engine).then((j) => { j.object.visible = false; this.engine.place(j.object); this.jets.set(gen, j); return j; });
      this.building.set(gen, p);
    }
    return p;
  }

  private async prepare(id: ChapterId): Promise<void> {
    for (const g of NEEDS[id]) await this.jet(g);
    if (id === 'gen6' && !this.covered) { this.covered = await createCovered(this.engine); this.covered.visible = false; this.engine.place(this.covered); }
  }

  /** Builds the remaining aircraft while the reader is still on the first page. */
  async prepareRest(): Promise<void> {
    for (const id of Object.keys(NEEDS) as ChapterId[]) { await this.prepare(id); await new Promise((ok) => setTimeout(ok, 250)); }
    this.built = true;
  }

  go(id: ChapterId): void { if (id !== this.wanted) { this.wanted = id; this.queued?.done(); this.queued = null; void this.prepare(id); } }
  /** Flies something made for this moment, in the chapter that is on screen. Resolves when its outcome can be seen, or when something else takes its place. */
  stage(make: (jets: Map<Gen, Jet>) => Play): Promise<void> {
    this.queued?.done(); if (!this.ready(this.wanted)) return Promise.resolve();
    return new Promise((done) => { this.queued = { play: make(this.jets), done }; });
  }
  /** Plays the current chapter from its beginning. */
  again(): void { this.current = null; }
  /** True while a change of chapter is still hiding behind cloud. */
  get moving(): boolean { return this.wanted !== this.current || this.fade > 0; }
  get chapter(): ChapterId | null { return this.current; }
  time(now: number): number { return this.frozen ?? now - this.started; }

  private ready(id: ChapterId): boolean { return NEEDS[id].every((g) => this.jets.has(g)) && (id !== 'gen6' || this.covered !== null); }

  private open(id: ChapterId, now: number): void {
    this.showing?.(); this.play = this.queued?.play ?? PLAYS[id](this.jets); this.showing = this.queued?.done ?? null; this.queued = null; this.current = id; this.started = now;
    for (const j of this.jets.values()) j.object.visible = false;
    if (this.covered) this.covered.visible = Boolean(this.play.covered);
    this.effects.clear(); this.effects.script(this.play.script);
    this.engine.setZone(this.play.zone);
    this.engine.shadowRange = this.play.shadow;
  }

  update(now: number, dt: number): void {
    const away = this.wanted !== this.current || this.queued !== null;
    if (away && (this.fade >= 1 || this.play === null) && this.ready(this.wanted)) this.open(this.wanted, now);
    if (!this.play) { this.engine.post.whiteout = 1; return; }
    const target = away && this.current !== this.wanted || this.queued ? 1 : 0;
    let t = this.time(now);
    if (this.showing && t >= (this.play.moment ?? 0)) { this.showing(); this.showing = null; }
    // Left alone for long enough, the flight passes through cloud and starts its steady part again.
    const end = this.play.settle + this.play.loopAfter;
    if (this.frozen === null && t > end) { this.started = now - this.play.settle - 0.01; t = this.play.settle; }
    const near = this.frozen === null && Number.isFinite(end) ? Math.max(THREE.MathUtils.smoothstep(t, end - 0.7, end - 0.05), this.play.settle > 0 || t > 5 ? THREE.MathUtils.smoothstep(this.play.settle + 0.7 - t, 0, 0.6) * (this.looped ? 1 : 0) : 0) : 0;
    this.looped = t > end - 1 || (this.looped && t < this.play.settle + 1 && t >= this.play.settle);
    this.fade = this.frozen !== null ? target : THREE.MathUtils.clamp(this.fade + (target > this.fade ? dt : -dt) / (this.showing || this.queued ? FADE / 2.5 : FADE), 0, 1);
    this.engine.post.whiteout = Math.max(THREE.MathUtils.smootherstep(this.fade, 0, 1), near);

    for (const a of this.play.actors) {
      const j = this.jets.get(a.gen)!; j.object.visible = t >= a.from && t < a.to;
      if (!j.object.visible) continue;
      a.path(t, j.object.position); a.turn(t, j.object.quaternion);
      const e = new THREE.Euler().setFromQuaternion(this.q.copy(j.object.quaternion).invert().multiply(a.turn(t + 0.25, new THREE.Quaternion())));
      j.setControls(THREE.MathUtils.clamp(e.z * 3, -1, 1), THREE.MathUtils.clamp(e.x * 5, -1, 1), THREE.MathUtils.clamp(e.y * 3, -1, 1));
      j.setThrottle(a.throttle(t)); j.setGear(a.gear?.(t) ?? 0);
    }
    this.effects.update(t);
    this.play.subject(t, this.engine.focus);
    this.frameShot(this.play.shots.find((s) => t < s.until)!, t);
    // A little of the ground ahead is built with every frame, so that no change of chapter has to wait for it.
    if (this.built && this.fade === 0 && this.ahead[0] && prepareLand(this.ahead[0])) this.ahead.shift();
  }
  private looped = false;

  private frameShot(shot: Shot, t: number): void {
    const cam = this.engine.camera; shot.place(t, this.pos, this.look);
    const tall = cam.aspect < 1;
    cam.fov = shot.fov * (tall ? 1.45 : cam.aspect < 1.4 ? 1.15 : 1);
    cam.position.copy(this.pos); cam.up.set(0, 1, 0); cam.lookAt(this.look);
    // The text sits on the left, so the aircraft is moved to the right third. On a phone it moves up instead.
    const reach = this.pos.distanceTo(this.look) * Math.tan(THREE.MathUtils.degToRad(cam.fov / 2));
    this.right.set(1, 0, 0).applyQuaternion(cam.quaternion);
    if (tall) this.look.y -= reach * Math.max(0.42, shot.aside); else { this.look.addScaledVector(this.right, -reach * cam.aspect * shot.aside); this.look.y -= reach * (shot.lift ?? 0); }
    cam.lookAt(this.look);
  }
}
