import * as THREE from 'three';
import type { Zone } from '../engine/types';
import type { PathFn, Script, TurnFn } from '../fx';
import type { Jet } from '../jets';
import { type AfterId, empty, homeward, overCity, parked, patrol } from './after';
import { chase, flying, sway } from './flight';

export type Gen = Jet['gen'];
export type ChapterId = 'open' | 'gen1' | 'gen2' | 'gen3' | 'gen4' | 'gen5' | 'gen6' | AfterId;

export interface Actor { gen: Gen; path: PathFn; turn: TurnFn; from: number; to: number; throttle: (t: number) => number; gear?: (t: number) => number }
/** `aside` moves the subject from the middle towards the right edge, and `lift` towards the top, to leave room for the text. */
export interface Shot { until: number; fov: number; aside: number; lift?: number; place(t: number, camera: THREE.Vector3, look: THREE.Vector3): void }
export interface Play { zone: Zone; actors: Actor[]; script: Script; shots: Shot[]; covered?: boolean; /** When the outcome shows, for flights that a visitor starts. */ moment?: number; settle: number; loopAfter: number; subject: PathFn; shadow: number }

const SPEED = 190, v = (x = 0, y = 0, z = 0): THREE.Vector3 => new THREE.Vector3(x, y, z);
const smooth = THREE.MathUtils.smoothstep;

/** A camera that stands off from a moving subject, in world axes, so banking does not swing it around. */
function beside(path: PathFn, offset: (t: number, out: THREE.Vector3) => THREE.Vector3, lead = 0, shake = 0.05): Shot['place'] {
  const o = v(), s = v();
  return (t, camera, look) => { path(t, look); camera.copy(look).add(offset(t, o)).add(sway(t, shake, s)); path(t + lead, look); };
}

function orbit(radius: number, height: number, start: number, rate: number): (t: number, out: THREE.Vector3) => THREE.Vector3 {
  return (t, out) => { const a = start + rate * t; return out.set(Math.sin(a) * radius, height + Math.sin(t * 0.11) * 2.5, Math.cos(a) * radius); };
}

/** The opening, and the first generation: one old jet alone over the sea at sunrise. */
export function alone(jets: Map<Gen, Jet>, flares: boolean): Play {
  const path: PathFn = (t, out) => out.set(34 * Math.sin(t * 0.21), (flares ? 62 : 34) + 5 * Math.sin(t * 0.37), -SPEED * 0.72 * t), turn = flying(path), jet = jets.get(1)!;
  const burst = Array.from({ length: 9 }, (_, i) => ({ from: path, start: -3 + i * 6.2, count: 14, every: 0.16, spread: 1 }));
  return {
    zone: 'sea', settle: 0, loopAfter: 52, subject: path, shadow: 26,
    actors: [{ gen: 1, path, turn, from: -10, to: 1e6, throttle: () => 0.9 }],
    script: { flares: flares ? burst : [], trails: [{ path, turn, offsets: [...jet.wingtips], start: -4, end: 70, life: flares ? 1.2 : 0.5 }] },
    shots: [flares
      ? { until: 1e6, fov: 34, aside: 0.42, place: beside(path, orbit(40, 5.5, 2.5, 0.022), 0) }
      : { until: 1e6, fov: 30, aside: 0.3, lift: 0.5, place: beside(path, orbit(35, 2.2, 2.15, 0.018), 0) }],
  };
}

interface Duel { zone: Zone; gen: Gen; prey: Gen; height: number; runway: boolean; orbit: [radius: number, height: number, start: number, rate: number] }

const CUT = 4.3, FIRE = 7.4, HIT = 10.6, SETTLE = 13.6;

/** The new generation takes off, finds the old one, and shoots it down through its own flares. */
export function duel(jets: Map<Gen, Jet>, d: Duel): Play {
  const jet = jets.get(d.gen)!, old = jets.get(d.prey)!, h = d.height, z0 = -2600;
  const takeoff: PathFn = d.runway
    ? (t, out) => out.set(0, jet.belly + 6.5 * Math.max(0, t - 2.5) ** 2, 70 - 72 * t - 9 * t * t)
    : (t, out) => out.set(18 * Math.sin(t * 0.5), h - 620 + 170 * t + 6 * t * t, -1500 - 95 * t - 14 * t * t);
  const prey: PathFn = (t, out) => { const u = t - CUT; return out.set(66 * Math.sin(u * 0.62 + 0.4), h + 16 * Math.sin(u * 0.8) + 10, z0 - 250 - SPEED * u); };
  const hunter: PathFn = (t, out) => {
    const u = t - CUT, calm = smooth(t, HIT, HIT + 6), lift = 34 * smooth(t, HIT - 1, HIT + 1.6) * (1 - 0.6 * calm);
    return out.set((1 - calm) * 50 * Math.sin((u - 1.1) * 0.62 + 0.4) + calm * 42 * Math.sin(u * 0.19), h - 6 + lift + 6 * Math.sin(u * 0.33), z0 - SPEED * u - 24 * smooth(u, 0, 6));
  };
  const flight: PathFn = (t, out) => (t < CUT ? takeoff(t, out) : hunter(t, out)), rise = flying(takeoff), fly = flying(hunter), turn: TurnFn = (t, out) => (t < CUT ? rise(t, out) : fly(t, out));
  const rail = jet.rails[0] ?? v(0, -1, 0), q = new THREE.Quaternion();
  const muzzle: PathFn = (t, out) => { const p = hunter(t, v()); return out.copy(rail).applyQuaternion(fly(t, q)).add(p); };
  const missile = chase(muzzle, prey, FIRE, HIT), hitAt = prey(HIT, v()), drift = prey(HIT + 0.05, v()).sub(hitAt).multiplyScalar(20 * 0.42);
  const power = (t: number): number => (t < CUT ? 1.25 + 0.6 * smooth(t, 0, 0.8) : t < FIRE + 1 ? 1.7 : 1 - 0.25 * smooth(t, SETTLE, SETTLE + 3));
  const throttle = (t: number): number => Math.min(2, power(t)), nozzle = (j: Jet): number => (j.nozzles.length > 1 ? 0.5 : 0.62);
  const shots: Shot[] = [];
  if (d.runway) {
    shots.push({ until: CUT, fov: 25, aside: 0.26, place: (t, camera, look) => { camera.set(-13.5, 1.5, -186).add(sway(t, 0.012 + 0.05 * smooth(Math.abs(t - 2.45), 0.7, 0), look)); takeoff(t, look); look.y += 0.8; } });
  } else {
    const pass = takeoff(2.75, v()).add(v(-15, 9, -26)); // it bursts out of the cloud and goes by, close
    shots.push({ until: CUT, fov: 34, aside: 0.26, place: (t, camera, look) => { takeoff(t, look); camera.copy(pass).add(sway(t, 0.05 + 0.5 * smooth(Math.abs(t - 2.8), 0.6, 0), v())); } });
  }
  const s = v(), p = v(), dir = v();
  shots.push(
    { until: FIRE + 0.8, fov: 32, aside: 0.3, place: (t, camera, look) => { hunter(t - 0.12, camera).add(s.set(-10.5, 4.6, 33)).add(sway(t, 0.12, p)); hunter(t, p); prey(t, look).lerp(p, 0.42); } },
    { until: HIT - 0.55, fov: 46, aside: 0.3, place: (t, camera, look) => { missile(t, camera); missile(t + 0.04, dir).sub(camera).normalize(); camera.addScaledVector(dir, -7.5).add(s.set(-2.3, 1.5, 0)).add(sway(t * 3, 0.06, p)); prey(t, look); } },
    { until: SETTLE, fov: 38, aside: 0.3, place: (t, camera, look) => { const u = Math.min(t, HIT) + 0.62 * Math.max(0, t - HIT); prey(u, camera).add(s.set(-31, 7, -74)).add(sway(t, 0.1 + 0.9 * smooth(t, HIT + 0.25, HIT) * smooth(t, HIT - 0.01, HIT), p)); prey(u, look); look.lerp(hunter(t, p), smooth(t, HIT + 0.9, HIT + 2.2)); } },
    { until: 1e6, fov: 31, aside: 0.42, place: beside(hunter, orbit(...d.orbit), 0) },
  );
  return {
    zone: d.zone, settle: SETTLE, loopAfter: 44, subject: flight, shadow: 34, shots,
    actors: [
      { gen: d.gen, path: flight, turn, from: -10, to: 1e6, throttle, gear: (t) => (d.runway ? 1 - smooth(t, 3.4, CUT) : 0) },
      { gen: d.prey, path: prey, turn: flying(prey), from: CUT - 0.1, to: HIT + 0.03, throttle: () => 1.8 },
    ],
    script: {
      flares: [{ from: prey, start: CUT + 0.7, count: 10, every: 0.13, spread: 1 }, { from: prey, start: FIRE + 0.5, count: 16, every: 0.11, spread: 1.4 }],
      missiles: [{ path: missile, start: FIRE, end: HIT }],
      blasts: [{ at: hitAt, drift, time: HIT, size: 1 }],
      trails: [{ path: hunter, turn: fly, offsets: [...jet.wingtips], start: CUT, end: 80, life: 0.7 }, { path: prey, turn: flying(prey), offsets: [...old.wingtips], start: CUT, end: HIT, life: 0.9 }],
      burners: [{ path: flight, turn, nozzles: jet.nozzles, power, flat: d.gen === 5, radius: nozzle(jet) }, { path: prey, turn: flying(prey), nozzles: old.nozzles, power: (t) => (t < HIT ? 1.6 : 0), radius: nozzle(old) }],
      vapour: d.gen === 5 ? [{ path: flight, turn, start: 0.8, end: CUT, radius: 7 }, { path: hunter, turn: fly, start: SETTLE + 3, end: SETTLE + 9, radius: 7.5 }] : [],
    },
  };
}

/** The sixth aircraft has not flown. It stands under its cloth. */
export function waiting(): Play {
  const still: PathFn = (_t, out) => out.set(0, 1.6, 0);
  return { zone: 'hangar', covered: true, settle: 0, loopAfter: Infinity, subject: still, shadow: 20, actors: [], script: {},
    shots: [{ until: 1e6, fov: 30, aside: 0.4, place: (t, camera, look) => { const a = 0.62 + 0.18 * Math.sin(t * 0.07); camera.set(Math.sin(a) * 34, 2.8 + 0.5 * Math.sin(t * 0.05), Math.cos(a) * -34); look.set(0, 2.1, 0); } }] };
}

export const PLAYS: Record<ChapterId, (jets: Map<Gen, Jet>) => Play> = {
  open: (j) => alone(j, false),
  gen1: (j) => alone(j, true),
  gen2: (j) => duel(j, { zone: 'ridge', gen: 2, prey: 1, height: 620, runway: true, orbit: [40, 5, 2.35, 0.02] }),
  gen3: (j) => duel(j, { zone: 'valley', gen: 3, prey: 2, height: 250, runway: true, orbit: [44, 7, 2.6, -0.02] }),
  gen4: (j) => duel(j, { zone: 'city', gen: 4, prey: 3, height: 330, runway: true, orbit: [48, 7, 2.2, 0.02] }),
  gen5: (j) => duel(j, { zone: 'high', gen: 5, prey: 4, height: 3380, runway: false, orbit: [46, 5.5, 2.45, 0.018] }),
  gen6: () => waiting(),
  scope: () => empty(), range: (j) => patrol(j, 4), training: (j) => parked(j), contest: () => overCity(), end: (j) => homeward(j),
};
export const NEEDS: Record<ChapterId, Gen[]> = { open: [1], gen1: [1], gen2: [1, 2], gen3: [2, 3], gen4: [3, 4], gen5: [4, 5], gen6: [], scope: [], range: [1, 2, 4, 5], training: [5], contest: [], end: [5] };
