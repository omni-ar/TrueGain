/**
 * A bench for looking at one piece at a time. Open /lab.html with any of:
 *   zone=sea            which light and world                      layers=ocean,terrain   only these files from world/ (default all, "none" for none)
 *   cam=x,y,z,tx,ty,tz  camera position and target                 fov=38                 vertical field of view
 *   t=3                 freeze time at 3 s (otherwise it runs)     tier=0|1|2             quality
 *   sun=elev,azim       override the sun                           mod=/src/x.ts          also call that file's `bench(engine, params)`; it may return (time) => void
 */
import * as THREE from 'three';
import { Engine } from './engine/engine';
import type { Zone } from './engine/types';
import { addWorld } from './registry';

const q = new URLSearchParams(location.search), num = (k: string): number[] | undefined => q.get(k)?.split(',').map(Number);
const report = (e: unknown): void => { document.getElementById('e')!.textContent += `${e instanceof Error ? (e.stack ?? e.message) : String(e)}\n`; console.error(e); };
addEventListener('error', (e) => report(e.error ?? e.message)); addEventListener('unhandledrejection', (e) => report(e.reason));

declare global { interface Window { __ready?: boolean; __engine?: Engine } }

async function main(): Promise<void> {
  const engine = new Engine(document.getElementById('c') as HTMLCanvasElement, q.has('tier') ? Number(q.get('tier')) : undefined);
  window.__engine = engine;
  const list = q.get('layers'); if (list !== 'none') await addWorld(engine, list?.split(','));
  const zone = (q.get('zone') ?? 'sea') as Zone, sun = num('sun');
  engine.setZone(zone, sun ? { elevation: sun[0], azimuth: sun[1] } : undefined);
  await engine.init();
  const cam = num('cam') ?? [0, 30, 0, 0, 28, -100]; engine.camera.fov = Number(q.get('fov') ?? 38);
  engine.camera.position.set(cam[0]!, cam[1]!, cam[2]!); engine.camera.lookAt(new THREE.Vector3(cam[3], cam[4], cam[5]));
  let step: ((time: number) => void) | undefined;
  const mod = q.get('mod'); if (mod) step = await ((await import(/* @vite-ignore */ mod)) as { bench: (e: Engine, p: URLSearchParams) => Promise<((t: number) => void) | undefined> }).bench(engine, q);
  engine.setZone(zone, sun ? { elevation: sun[0], azimuth: sun[1] } : undefined);
  const fixed = q.has('t') ? Number(q.get('t')) : undefined; let last = performance.now(), n = 0, sum = 0; const start = last;
  const loop = (now: number): void => {
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    const t = fixed ?? (now - start) / 1000; step?.(t); engine.render(t, fixed === undefined ? dt : 1 / 60);
    if (++n > 10) sum += dt;
    if (n === (fixed === undefined ? 60 : 24)) window.__ready = true;
    window.__info = { gpu: engine.gpu, fps: n > 11 ? Math.round((n - 10) / sum) : 0, size: [engine.frame.width, engine.frame.height], calls: engine.renderer.info.render.calls, tris: engine.renderer.info.render.triangles, tier: engine.frame.quality.tier };
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
}
main().catch(report);
