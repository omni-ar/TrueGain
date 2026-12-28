/**
 * Measures what the ocean and the clouds cost on the graphics card, and can fly the camera to look for ghosting.
 *   /lab.html?layers=none&mod=/src/world/_cloudBench.ts&parts=ocean,clouds&zone=high&move=0,0,-300   metres per second
 * `dart=x,y,z` hangs a plain dart-shaped body in front of the camera, to look for halos and ghosts around its thin edges.
 * `norays=1` switches the light shafts of post.ts off, to see what the scene itself looks like.
 * `load=8` draws every frame eight times, so the card runs at full speed and the times mean something.
 * `jump=x,y,z` moves the camera by that much shortly before the picture is taken, to see how fast the clouds settle after a cut.
 * `shade=height` lays a plain sheet over the land that shows `cloudShadow`.
 * `parts` loads files from world/ directly, for when the dev server has not noticed new files yet.
 */
import * as THREE from 'three';
import { type Engine, hazed } from '../engine/engine';
import type { Layer, Volume } from '../engine/types';
import { cloudShadow } from './clouds';

type Hook = (...a: unknown[]) => unknown;
interface Inside { volumes: { render: Hook; name: string }[]; layers: { update: Hook; name: string }[]; scenes: Record<string, { onBeforeRender: Hook; onAfterRender: Hook }>; post: { render: Hook } }

export async function bench(engine: Engine, params: URLSearchParams): Promise<(time: number) => void> {
  for (const name of params.get('parts')?.split(',') ?? []) {
    const part = ((await import(/* @vite-ignore */ `/src/world/${name}.ts`)) as { create: (e: Engine) => Layer | Volume }).create(engine), t = performance.now();
    if ('render' in part) engine.addVolume(part); else engine.add(part);
    await part.init(engine.frame); engine.renderer.getContext().finish(); console.log(`WebGL start-up of ${name}: ${(performance.now() - t).toFixed(0)} ms`);
  }
  const gl = engine.renderer.getContext() as WebGL2RenderingContext, ext = gl.getExtension('EXT_disjoint_timer_query_webgl2') as { TIME_ELAPSED_EXT: number } | null;
  const pending: { name: string; q: WebGLQuery }[] = [], sums = new Map<string, number[]>(); let open = '';
  const begin = (name: string): void => { if (!ext || open || frame < 8) return; const q = gl.createQuery(); if (!q) return; gl.beginQuery(ext.TIME_ELAPSED_EXT, q); pending.push({ name, q }); open = name; };
  const end = (name: string): void => { if (ext && open === name) { gl.endQuery(ext.TIME_ELAPSED_EXT); open = ''; } };
  const wrap = (o: Record<string, Hook>, key: string, name: string): void => { const f = o[key]!.bind(o); o[key] = (...a) => { begin(name); const r = f(...a); end(name); return r; }; };
  const e = engine as unknown as Inside;
  for (const v of e.volumes) wrap(v as unknown as Record<string, Hook>, 'render', v.name);
  for (const l of e.layers) if (l.name === 'ocean') wrap(l as unknown as Record<string, Hook>, 'update', 'ocean-waves');
  e.scenes.water!.onBeforeRender = () => begin('ocean-draw'); e.scenes.water!.onAfterRender = () => end('ocean-draw');
  wrap(e.post as unknown as Record<string, Hook>, 'render', 'post');

  if (params.has('norays')) { const mask = (engine.post as unknown as { mask: { render: (r: THREE.WebGLRenderer, t: THREE.WebGLRenderTarget) => void } }).mask; mask.render = (r, t) => { r.setRenderTarget(t); r.clear(true, false, false); }; }
  const move = params.get('move')?.split(',').map(Number), from = engine.camera.position.clone(); let frame = 0, said = false;
  const spin = Number(params.get('spin') ?? 0);
  const at = params.get('dart')?.split(',').map(Number), dart = new THREE.Group();
  if (at) {
    const m = hazed(new THREE.MeshStandardMaterial({ color: 0x767b80, roughness: 0.5, metalness: 0.3 }), engine.shared, 'dart'), add = (g: THREE.BufferGeometry, x: number, y: number, z: number): void => { const o = new THREE.Mesh(g, m); o.position.set(x, y, z); dart.add(o); };
    add(new THREE.CylinderGeometry(0.75, 0.9, 11, 20).rotateX(Math.PI / 2), 0, 0, 0); add(new THREE.ConeGeometry(0.75, 5, 20).rotateX(-Math.PI / 2), 0, 0, -8); add(new THREE.BoxGeometry(11, 0.12, 3.2), 0, 0, 1.5); add(new THREE.BoxGeometry(0.1, 2.6, 2), 0, 1.7, 4.4); add(new THREE.CylinderGeometry(0.04, 0.04, 2.4, 6).rotateX(Math.PI / 2), 0, 0, -11.5);
    dart.rotation.set(0.08, 0.5, 0.35); engine.place(dart);
  }
  const jump = params.get('jump')?.split(',').map(Number);
  if (params.has('shade')) {
    const sheet = new THREE.Mesh(new THREE.PlaneGeometry(40000, 40000).rotateX(-Math.PI / 2), new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, uniforms: { ...cloudShadow.uniforms, uSunDir: engine.shared.uSunDir }, vertexShader: 'out vec3 vW; void main(){ vW = (modelMatrix * vec4(position, 1.)).xyz; gl_Position = projectionMatrix * viewMatrix * vec4(vW, 1.); }', fragmentShader: `precision highp float; in vec3 vW; uniform vec3 uSunDir; layout(location = 0) out vec4 o; ${cloudShadow.glsl} void main(){ o = vec4(vec3(.4 * cloudShadow(vW, uSunDir)), 1.); }` }));
    sheet.position.y = Number(params.get('shade')); engine.place(sheet);
  }
  const load = Number(params.get('load') ?? 1);
  return (time) => {
    frame++;
    if (move) engine.camera.position.set(from.x + (move[0]! * frame) / 60, from.y + (move[1]! * frame) / 60, from.z + (move[2]! * frame) / 60);
    if (at) dart.position.copy(engine.camera.position).add(new THREE.Vector3(at[0], at[1], at[2]));
    if (jump && frame === 21) engine.camera.position.add(new THREE.Vector3(jump[0], jump[1], jump[2]));
    if (spin) engine.camera.rotateY((spin * Math.PI) / 180 / 60);
    for (let i = 1; i < load; i++) engine.render(time, 1 / 60);
    for (let i = pending.length - 1; i >= 0; i--) {
      const p = pending[i]!; if (p.name === open || !gl.getQueryParameter(p.q, gl.QUERY_RESULT_AVAILABLE)) continue;
      const ms = Number(gl.getQueryParameter(p.q, gl.QUERY_RESULT)) / 1e6; gl.deleteQuery(p.q); pending.splice(i, 1);
      sums.set(p.name, [...(sums.get(p.name) ?? []), ms]);
    }
    if (!said && frame === 23) { said = true; console.log('WebGL cost in ms:', [...sums].map(([k, v]) => { const s = v.sort((a, b) => a - b); return `${k} ${s[s.length >> 1]!.toFixed(2)}`; }).join(', ') || (ext ? 'no results yet' : 'no timer')); }
  };
}
