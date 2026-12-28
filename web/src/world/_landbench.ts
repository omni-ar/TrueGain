import type { Engine } from '../engine/engine';
import type { Layer, Volume } from '../engine/types';

/**
 * Lab helper. mod=/src/world/_landbench.ts measures graphics card time per frame and shows it next to the card's name.
 * land=terrain,foliage also loads those files directly, for when the dev server's file list is older than the files.
 */
export async function bench(engine: Engine, q: URLSearchParams): Promise<(t: number) => void> {
  const t0 = performance.now();
  for (const n of (q.get('land') ?? '').split(',').filter(Boolean)) {
    const m = (await import(/* @vite-ignore */ `/src/world/${n}.ts`)) as { create: (e: Engine) => Layer | Volume }, part = m.create(engine);
    if ('render' in part) engine.addVolume(part); else engine.add(part);
    await part.init(engine.frame);
  }
  const gl = engine.renderer.getContext() as WebGL2RenderingContext, ext = gl.getExtension('EXT_disjoint_timer_query_webgl2') as { TIME_ELAPSED_EXT: number } | null;
  if (q.has('prof')) {
    const g = await import('./_landfield'), sync = (): void => gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4)), marks: string[] = []; engine.renderer.setRenderTarget(null); const t1 = performance.now(); await g.useLand(engine.frame); sync(); marks.push(`compile ${(performance.now() - t1).toFixed(0)}`);
    for (const round of [0, 1]) { let a = performance.now(); const z0 = a, zone = round ? 'valley' : 'ridge'; for (let i = 0; i < 400; i++) { const ok = g.growSome(zone); sync(); const b = performance.now(); if (b - a > 25) marks.push(`${i}:${(b - a).toFixed(0)}`); a = b; if (ok) break; } marks.push(`${zone} total ${(a - z0).toFixed(0)} |`); }
    console.warn('WebGL bake ' + marks.join(' '));
  }
  let open: WebGLQuery | null = null, n = 0, first = 0, calls = 0, tris = 0; const wait: WebGLQuery[] = [], got: number[] = [], px = new Uint8Array(4);
  engine.renderer.info.autoReset = false;
  const draw = engine.render.bind(engine);
  engine.render = (t, dt) => { if (ext && n > 5) { open = gl.createQuery()!; gl.beginQuery(ext.TIME_ELAPSED_EXT, open); } draw(t, dt); if (open) { gl.endQuery(ext!.TIME_ELAPSED_EXT); wait.push(open); open = null; } };
  return () => {
    calls = engine.renderer.info.render.calls; tris = engine.renderer.info.render.triangles; engine.renderer.info.reset();
    if (n === 1) { gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px); first = performance.now() - t0; }
    n++;
    if (ext) {
      while (wait.length && gl.getQueryParameter(wait[0]!, gl.QUERY_RESULT_AVAILABLE)) got.push((gl.getQueryParameter(wait.shift()!, gl.QUERY_RESULT) as number) / 1e6);
    }
    const s = got.slice(2).sort((a, b) => a - b);
    (engine as { gpu: string }).gpu = `${s.length ? s[s.length >> 1]!.toFixed(2) : '?'} ms gpu (low ${s.length ? s[Math.floor(s.length * 0.1)]!.toFixed(2) : '?'}), first frame ${(first / 1000).toFixed(2)} s, ${calls} calls, ${(tris / 1e6).toFixed(2)} M tris`;
  };
}
