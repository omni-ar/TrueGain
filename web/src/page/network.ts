import type { InferenceSession } from 'onnxruntime-web';

/** One entry of public/models/registry.json, written by `python -m truegain.ship`. */
export interface Entry { id: string; title: string; file: string; bytes: number; cut: number; exam: { cheats: number; right: number; caught: number; blocked: number }; new_right: { unusual: number; unusual_blocked: number }; caught_by_other_runs?: number[] }

/** Downloads a whole file. A connection that dies halfway gives no error, so after a few quiet seconds this starts again. */
export async function download(url: string | URL, tries = 5, quiet = 4000): Promise<Uint8Array<ArrayBuffer>> {
  for (let n = 1; ; n++) {
    const stop = new AbortController(); let timer = 0;
    const heard = (): void => { clearTimeout(timer); timer = window.setTimeout(() => stop.abort(), quiet * n); };
    try {
      heard(); const r = await fetch(url, { signal: stop.signal }); if (!r.ok || !r.body) throw new Error(`${r.status} for ${String(url)}`);
      const parts: Uint8Array<ArrayBuffer>[] = [], body = r.body.getReader();
      for (;;) { const { done, value } = await body.read(); if (done) break; heard(); parts.push(value); }
      return new Uint8Array(await new Blob(parts).arrayBuffer());
    } catch (e) { if (n >= tries) throw e; await new Promise((ok) => setTimeout(ok, 300)); } finally { clearTimeout(timer); }
  }
}
export const json = async <T>(url: string | URL): Promise<T> => JSON.parse(new TextDecoder().decode(await download(url))) as T;

type Ort = typeof import('onnxruntime-web/wasm');
let engine: Promise<Ort> | null = null;
const loaded = new Map<string, Promise<InferenceSession>>();

/** The runtime is large, so it is only fetched once a visitor wants to fly. */
function runtime(): Promise<Ort> {
  return (engine ??= (async () => {
    const [ort, wasm] = await Promise.all([import('onnxruntime-web/wasm'), import('onnxruntime-web/ort-wasm-simd-threaded.wasm?url')]);
    ort.env.wasm.numThreads = 1; ort.env.wasm.wasmBinary = await download(new URL(wasm.default, location.href));
    return ort;
  })().catch((e: unknown) => { engine = null; throw e; }));
}

export const registry = async (): Promise<Entry[]> => (await json<{ models: Entry[] }>('./models/registry.json')).models;

export function network(entry: Entry): Promise<InferenceSession> {
  let s = loaded.get(entry.id);
  if (!s) {
    s = Promise.all([runtime(), download(`./models/${entry.file}`)]).then(([ort, file]) => ort.InferenceSession.create(file, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }));
    s.catch(() => loaded.delete(entry.id)); loaded.set(entry.id, s);
  }
  return s;
}

/** How much each answer looks like a cheat. Shorter ones are filled up with zeros, which the network ignores. */
export async function scores(entry: Entry, rows: number[][]): Promise<number[]> {
  const [ort, session] = await Promise.all([runtime(), network(entry)]), wide = Math.max(...rows.map((r) => r.length)), flat = new BigInt64Array(rows.length * wide);
  rows.forEach((r, i) => r.forEach((n, j) => { flat[i * wide + j] = BigInt(n); }));
  const out = await session.run({ pieces: new ort.Tensor('int64', flat, [rows.length, wide]) });
  return Array.from(out.score!.data as Float32Array);
}
