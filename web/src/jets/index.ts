import * as THREE from 'three';
import type { Engine } from '../engine/engine';
import { hazed } from '../engine/engine';
import type { Jet } from './kit';

export type { Jet } from './kit';

/** Builds one generation. Takes a few hundred milliseconds, so call it while loading. */
export async function createJet(gen: 1 | 2 | 3 | 4 | 5, engine: Engine): Promise<Jet> {
  switch (gen) {
    case 1: return (await import('./gen1')).gen1(engine);
    case 2: return (await import('./gen2')).gen2(engine);
    case 3: return (await import('./gen3')).gen3(engine);
    case 4: return (await import('./gen4')).gen4(engine);
    case 5: return (await import('./gen5')).gen5(engine);
  }
}

/** The sixth aircraft: an unknown tailless shape under a cloth. Stands on y = 0, nose along -Z, and brings its own floor and lamplight (the child named floor can be hidden). */
export async function createCovered(engine: Engine): Promise<THREE.Group> { return (await import('./covered')).covered(engine); }

/** Lab bench: gen (6 = the covered one), view, dist, throttle, gear, ctrl=roll,pitch,yaw, y (height), ground=0, att=pitch,bank,heading in degrees. */
export async function bench(engine: Engine, q: URLSearchParams): Promise<(t: number) => void> {
  const gen = Number(q.get('gen') ?? 5) as 1 | 2 | 3 | 4 | 5, t0 = performance.now(), num = (k: string, d: number): number => Number(q.get(k) ?? d);
  if (gen as number === 6) return cloth(engine, q);
  const log = console.debug; console.debug = (m: string): void => console.info(`THREE ${m}`);
  const jet = await createJet(gen, engine), ms = performance.now() - t0; let tris = 0, calls = 0; jet.object.traverse((o) => { const m = o as THREE.Mesh; if (m.isMesh) { tris += (m.geometry.index?.count ?? 0) / 3; calls++; } });
  console.info(`THREE bench: gen ${gen}: ${Math.round(ms)} ms, ${Math.round(tris)} triangles, ${calls} draw calls`); console.debug = log; document.title = `JET ${gen} ${Math.round(ms)}ms ${Math.round(tris)}tris ${calls}calls`;
  const gear = num('gear', q.get('ground') === '0' ? 0 : 1), y = q.has('y') ? num('y', 0) : jet.belly; jet.setGear(gear); jet.setThrottle(num('throttle', 0)); const c = q.get('ctrl')?.split(',').map(Number); if (c) jet.setControls(c[0] ?? 0, c[1] ?? 0, c[2] ?? 0);
  jet.object.position.y = y; const a = (q.get('att') ?? '0,0,0').split(',').map((v) => THREE.MathUtils.degToRad(Number(v))); jet.object.rotation.set(a[0] ?? 0, -(a[2] ?? 0), -(a[1] ?? 0), 'YXZ'); engine.place(jet.object);
  if (q.get('ground') !== '0') { const g = new THREE.Mesh(new THREE.PlaneGeometry(4000, 4000).rotateX(-Math.PI / 2), hazed(new THREE.MeshStandardMaterial({ color: 0x5b5b58, roughness: 0.9 }), engine.shared)); g.receiveShadow = true; engine.place(g); }
  const R = jet.length, view = q.get('view') ?? 'spin', d = num('dist', 1), cam = engine.camera, look = new THREE.Vector3(num('lx', 0), y + num('ly', 0), num('lz', 0)); engine.shadowRange = 13; engine.focus.copy(jet.object.position); cam.near = 0.3;
  const at: Record<string, [number, number, number]> = { front: [0.62, 0.16, -0.95], head: [0, 0.03, -1.25], rear: [0.5, 0.18, 0.98], tail: [0, 0.06, 1.2], side: [1.3, 0.03, 0], top: [0.001, 1.5, 0.05], under: [0.5, -0.62, -0.75], high: [-0.6, 0.62, -0.72], left: [-1.05, 0.12, -0.55], aft: [-0.75, 0.42, 0.9], belly: [0.001, -1.5, 0.05] };
  return (t) => {
    if (q.has('cam')) return; const p = at[view]; const s = t * 0.35; if (p) cam.position.set(p[0], p[1], p[2]).multiplyScalar(R * 1.18 * d).add(look); else cam.position.set(Math.sin(s) * R * 1.4 * d, y + R * 0.2 * d, -Math.cos(s) * R * 1.4 * d); cam.up.set(0, 1, 0); if (view === 'top' || view === 'belly') cam.up.set(0, 0, -1); cam.lookAt(look);
  };
}

async function cloth(engine: Engine, q: URLSearchParams): Promise<(t: number) => void> {
  const log = console.debug; console.debug = (m: string): void => console.info(`THREE ${m}`); const o = await createCovered(engine); console.debug = log; engine.place(o); engine.shadowRange = 20;
  const a0 = Number(q.get('a') ?? 0.62), d = Number(q.get('dist') ?? 25), h = Number(q.get('y') ?? 2.5); engine.focus.set(0, 1.6, 0); engine.camera.fov = 30;
  return () => { engine.camera.position.set(Math.sin(a0) * d, h, -Math.cos(a0) * d); engine.camera.up.set(0, 1, 0); engine.camera.lookAt(0, 1.5, 0); };
}
