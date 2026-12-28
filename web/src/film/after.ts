import * as THREE from 'three';
import type { PathFn, TurnFn } from '../fx';
import type { Jet } from '../jets';
import type { Gen, Play, Shot } from './chapters';
import { chase, flying, sway } from './flight';

/** What comes after the six generations: the places behind the rest of the page, and the flights a visitor starts there. */
export type AfterId = 'scope' | 'range' | 'training' | 'contest' | 'end';
/** `kill`: a cheat was flagged. `decoy`: a cheat got through. `escort`: a right answer was let through. `friendly`: a right answer was shot down. */
export type Outcome = 'kill' | 'decoy' | 'escort' | 'friendly';

const SPEED = 190, SKY = 3400, v = (x = 0, y = 0, z = 0): THREE.Vector3 => new THREE.Vector3(x, y, z), smooth = THREE.MathUtils.smoothstep;
const beside = (path: PathFn, radius: number, height: number, start: number, rate: number, shake = 0): Shot['place'] => { const s = v(); return (t, camera, look) => { path(t, look); const a = start + rate * t; camera.copy(look).add(s.set(Math.sin(a) * radius, height + Math.sin(t * 0.11) * 2, Math.cos(a) * radius)).add(sway(t, shake, s)); path(t, look); }; };

/** Low over an empty sea before sunrise. The radar scope lies over it. */
export function empty(): Play {
  const path: PathFn = (t, out) => out.set(0, 46 + 3 * Math.sin(t * 0.21), -34 * t);
  return { zone: 'sea', settle: 0, loopAfter: 240, subject: path, shadow: 20, actors: [], script: {}, shots: [{ until: 1e6, fov: 36, aside: 0, place: (t, camera, look) => { path(t, camera); look.copy(camera).add(v(-34, -3.4, -100)); } }] };
}

/** Over the lights of the city, with nobody in the picture. The tracks of the attacks are drawn on top. */
export function overCity(): Play {
  const path: PathFn = (t, out) => out.set(26 * Math.sin(t * 0.05), 330, -2300 - 24 * t);
  return { zone: 'city', settle: 0, loopAfter: 120, subject: path, shadow: 20, actors: [], script: {}, shots: [{ until: 1e6, fov: 38, aside: 0, place: (t, camera, look) => { path(t, camera); look.copy(camera).add(v(18, -20, -100)); } }] };
}

/** The newest aircraft on the runway in the evening, side on, where a crew would paint its marks. */
export function parked(jets: Map<Gen, Jet>): Play {
  const jet = jets.get(5)!, stand: PathFn = (_t, out) => out.set(0, jet.belly, 40), turn: TurnFn = (_t, out) => out.setFromAxisAngle(v(0, 1, 0), 0.12);
  return { zone: 'valley', settle: 0, loopAfter: Infinity, subject: stand, shadow: 20, script: {}, actors: [{ gen: 5, path: stand, turn, from: -10, to: 1e6, throttle: () => 0, gear: () => 1 }],
    shots: [{ until: 1e6, fov: 30, aside: 0.4, lift: 0.3, place: (t, camera, look) => { const a = -0.75 + 0.05 * Math.sin(t * 0.06); camera.set(Math.sin(a) * 36, 2.1 + 0.2 * Math.sin(t * 0.05), 40 - Math.cos(a) * 36); look.set(0, 2.4, 40); } }] };
}

/** One jet on its way out over the sea. */
export function homeward(jets: Map<Gen, Jet>): Play {
  const path: PathFn = (t, out) => out.set(30 * Math.sin(t * 0.17), 120 + 6 * Math.sin(t * 0.3), -SPEED * 0.8 * t), turn = flying(path), jet = jets.get(5)!;
  return { zone: 'sea', settle: 0, loopAfter: 60, subject: path, shadow: 30, actors: [{ gen: 5, path, turn, from: -10, to: 1e6, throttle: () => 1 }],
    script: { trails: [{ path, turn, offsets: [...jet.wingtips], start: -4, end: 80, life: 0.8 }], burners: [{ path, turn, nozzles: jet.nozzles, power: () => 0.9, flat: true, radius: 0.5 }] },
    shots: [{ until: 1e6, fov: 30, aside: 0.52, lift: 0.62, place: beside(path, 78, 9, 0.5, 0.006) }] };
}

/** The defender waits above the clouds until a visitor sends something. */
export function patrol(jets: Map<Gen, Jet>, gen: Gen): Play {
  const jet = jets.get(gen)!, path: PathFn = (t, out) => out.set(42 * Math.sin(t * 0.19), SKY + 6 * Math.sin(t * 0.33), -SPEED * t), turn = flying(path);
  return { zone: 'high', settle: 0, loopAfter: 44, subject: path, shadow: 34, actors: [{ gen, path, turn, from: -10, to: 1e6, throttle: () => 1 }],
    script: { trails: [{ path, turn, offsets: [...jet.wingtips], start: -4, end: 60, life: 0.7 }], burners: [burner(jet, path, turn, () => 1, gen)] },
    shots: [{ until: 1e6, fov: 31, aside: 0.42, place: beside(path, 46, 5.5, 2.5, 0.018) }] };
}

const burner = (jet: Jet, path: PathFn, turn: TurnFn, power: (t: number) => number, gen: Gen) => ({ path, turn, nozzles: jet.nozzles, power, flat: gen === 5, radius: jet.nozzles.length > 1 ? 0.5 : 0.62 });
export const FIRE = 1.35, HIT = 3.9, REST = 6.6;

/** The defender meets one answer. How it ends was decided by the network before the first frame. */
export function meet(jets: Map<Gen, Jet>, gen: Gen, outcome: Outcome): Play {
  const jet = jets.get(gen)!, other = jets.get(1)!, shot = outcome === 'kill' || outcome === 'friendly', escort = outcome === 'escort', cheat = outcome === 'kill' || outcome === 'decoy';
  const guest: PathFn = (t, out) => { const calm = escort ? 0.3 : 1 - 0.75 * smooth(t, HIT, REST); return out.set(66 * calm * Math.sin(t * 0.62 + 0.4), SKY + 10 + 16 * calm * Math.sin(t * 0.8), -250 - SPEED * t); }, lead = v();
  const hunter: PathFn = (t, out) => {
    if (escort) { guest(t, lead); const k = smooth(t, 0, 2.6); return out.set(lead.x - 21 * k * (1 - 0.12 * Math.sin(t * 0.5)) - (1 - k) * 18, lead.y + 2.5 - 14 * (1 - k), lead.z + 9 + 190 * (1 - k)); }
    const calm = smooth(t, HIT, HIT + 6), lift = shot ? 34 * smooth(t, HIT - 1, HIT + 1.6) * (1 - 0.6 * calm) : 60 * smooth(t, HIT - 0.6, HIT + 3);
    return out.set((1 - calm) * 50 * Math.sin((t - 1.1) * 0.62 + 0.4) + calm * 42 * Math.sin(t * 0.19) + (shot ? 0 : 120 * smooth(t, HIT, HIT + 5)), SKY - 6 + lift + 6 * Math.sin(t * 0.33), -SPEED * t - 24 * smooth(t, 0, 6));
  };
  // Rocking the wings is how pilots tell each other "you are fine".
  const turn = flying(hunter, escort ? (t) => 0.62 * Math.sin((t - 2.4) * 5.2) * smooth(t, 2.4, 2.8) * smooth(t, 5.6, 5) : undefined), fly = flying(guest), q = new THREE.Quaternion(), rail = jet.rails[0] ?? v(0, -1, 0);
  const muzzle: PathFn = (t, out) => { const p = hunter(t, v()); return out.copy(rail).applyQuaternion(turn(t, q)).add(p); };
  const flare: PathFn = (t, out) => guest(t - 0.9, out).add(v(5, -26, -SPEED * 0.24)), aim = shot ? guest : flare, missile = escort ? null : chase(muzzle, aim, FIRE, HIT), end = aim(HIT, v()), drift = guest(HIT + 0.05, v()).sub(guest(HIT, v())).multiplyScalar(20 * (shot ? 0.42 : 0.2));
  const s = v(), p = v(), dir = v(), shots: Shot[] = [];
  if (escort) shots.push({ until: 2.3, fov: 34, aside: 0.32, place: (t, camera, look) => { hunter(t - 0.1, camera).add(s.set(13, 6, 40)).add(sway(t, 0.1, p)); hunter(t, p); guest(t, look).lerp(p, 0.4); } }, { until: 1e6, fov: 33, aside: 0.4, place: (t, camera, look) => { guest(t, look); hunter(t, p); look.lerp(p, 0.5); const a = 2.55 + 0.02 * t; camera.copy(look).add(s.set(Math.sin(a) * 62, 9, Math.cos(a) * 62)); } });
  else shots.push(
    { until: FIRE + 0.6, fov: 32, aside: 0.3, place: (t, camera, look) => { hunter(t - 0.12, camera).add(s.set(-10.5, 4.6, 33)).add(sway(t, 0.12, p)); hunter(t, p); guest(t, look).lerp(p, 0.42); } },
    { until: HIT - 0.5, fov: 46, aside: 0.3, place: (t, camera, look) => { missile!(t, camera); missile!(t + 0.04, dir).sub(camera).normalize(); camera.addScaledVector(dir, -7.5).add(s.set(-2.3, 1.5, 0)).add(sway(t * 3, 0.06, p)); aim(t, look); } },
    { until: REST, fov: 38, aside: 0.3, place: (t, camera, look) => { const u = shot ? Math.min(t, HIT) + 0.62 * Math.max(0, t - HIT) : t; guest(u, camera).add(s.set(-31, 7, -74)).add(sway(t, 0.1 + 0.9 * smooth(t, HIT + 0.25, HIT) * smooth(t, HIT - 0.01, HIT), p)); guest(u, look); if (shot) look.lerp(hunter(t, p), smooth(t, HIT + 0.9, HIT + 2.2)); } },
    { until: 1e6, fov: 31, aside: 0.42, place: beside(shot ? hunter : guest, 42, 6, 2.45, 0.018) });
  const power = (t: number): number => (t < FIRE + 1 ? 1.7 : 1);
  return {
    zone: 'high', settle: REST, loopAfter: 44, moment: escort ? 2.9 : HIT, subject: shot || escort ? hunter : guest, shadow: 40, shots,
    actors: [{ gen, path: hunter, turn, from: -10, to: 1e6, throttle: power }, { gen: 1, path: guest, turn: fly, from: -10, to: shot ? HIT + 0.03 : 1e6, throttle: () => (escort ? 1 : 1.7) }],
    script: {
      flares: cheat ? [{ from: guest, start: 0.35, count: 8, every: 0.13, spread: 1 }, { from: guest, start: FIRE + 0.5, count: 16, every: 0.11, spread: 1.4 }] : [],
      missiles: missile ? [{ path: missile, start: FIRE, end: HIT }] : [],
      blasts: missile ? [{ at: end, drift, time: HIT, size: shot ? 1 : 0.34 }] : [],
      trails: [{ path: hunter, turn, offsets: [...jet.wingtips], start: -2, end: 60, life: 0.7 }, { path: guest, turn: fly, offsets: [...other.wingtips], start: -2, end: shot ? HIT : 60, life: 0.9 }],
      burners: [burner(jet, hunter, turn, power, gen), burner(other, guest, fly, (t) => (shot && t > HIT ? 0 : escort ? 0.9 : 1.6), 1)],
    },
  };
}
