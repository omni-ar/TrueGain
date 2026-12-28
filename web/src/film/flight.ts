import * as THREE from 'three';
import type { PathFn, TurnFn } from '../fx';

const G = 9.81, UP = new THREE.Vector3(0, 1, 0);

/** Nose along the direction of travel, wings banked into the turn the way a real aircraft has to. */
export function flying(path: PathFn, roll?: (t: number) => number): TurnFn {
  const a = new THREE.Vector3(), b = new THREE.Vector3(), c = new THREE.Vector3(), v = new THREE.Vector3(), side = new THREE.Vector3(), up = new THREE.Vector3(), m = new THREE.Matrix4(), h = 0.12;
  return (t, out) => {
    path(t - h, a); path(t, b); path(t + h, c);
    v.copy(c).sub(a).divideScalar(2 * h);
    const speed = Math.max(1, v.length()); v.divideScalar(speed);
    side.crossVectors(v, UP).normalize();
    c.add(a).addScaledVector(b, -2).divideScalar(h * h);
    const bank = THREE.MathUtils.clamp(Math.atan2(c.dot(side), G + c.y), -1.35, 1.35) + (roll?.(t) ?? 0);
    up.copy(UP).applyAxisAngle(v, bank);
    m.lookAt(b.set(0, 0, 0), v, up); // the object's -Z ends up along v
    return out.setFromRotationMatrix(m);
  };
}

/** From one moving thing to another: leaves with the first one's velocity, arrives where the second one will be. */
export function chase(from: PathFn, to: PathFn, start: number, end: number, bend = 26): PathFn {
  const p0 = from(start, new THREE.Vector3()), p1 = to(end, new THREE.Vector3()), d = end - start, h = 0.05;
  const m0 = from(start + h, new THREE.Vector3()).sub(p0).multiplyScalar((d / h) * 0.75), m1 = to(end + h, new THREE.Vector3()).sub(p1).multiplyScalar((d / h) * 1.7);
  const side = new THREE.Vector3().subVectors(p1, p0).cross(UP).normalize();
  return (t, out) => {
    const s = THREE.MathUtils.clamp((t - start) / d, 0, 1), s2 = s * s, s3 = s2 * s, wave = Math.sin(s * Math.PI) * bend * (1 - s);
    return out.set(0, 0, 0).addScaledVector(p0, 2 * s3 - 3 * s2 + 1).addScaledVector(m0, s3 - 2 * s2 + s).addScaledVector(p1, -2 * s3 + 3 * s2).addScaledVector(m1, s3 - s2)
      .addScaledVector(side, wave * Math.sin(s * 7)).addScaledVector(UP, wave * 0.5 * Math.cos(s * 5) * Math.sin(s * Math.PI));
  };
}

/** Small, never-repeating hand-held movement. */
export function sway(t: number, amount: number, out: THREE.Vector3): THREE.Vector3 {
  return out.set(Math.sin(t * 1.7) + Math.sin(t * 3.1 + 1) * 0.5, Math.sin(t * 2.3 + 2) + Math.sin(t * 4.7) * 0.4, Math.sin(t * 1.3 + 4)).multiplyScalar(amount);
}
