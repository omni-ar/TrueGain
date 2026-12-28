import type { InferenceSession } from 'onnxruntime-web';

/** One entry of public/models/registry.json, written by `python -m truegain.ship`. */
export interface Entry { id: string; title: string; file: string; bytes: number; cut: number; exam: { cheats: number; right: number; caught: number; blocked: number }; new_right: { unusual: number; unusual_blocked: number }; caught_by_other_runs?: number[] }

type Ort = typeof import('onnxruntime-web/wasm');
let engine: Promise<Ort> | null = null;
const loaded = new Map<string, Promise<InferenceSession>>();

/** The runtime is large, so it is only fetched once a visitor wants to fly. */
function runtime(): Promise<Ort> {
  return (engine ??= (async () => {
    const [ort, wasm] = await Promise.all([import('onnxruntime-web/wasm'), import('onnxruntime-web/ort-wasm-simd-threaded.wasm?url')]);
    ort.env.wasm.numThreads = 1; ort.env.wasm.wasmPaths = { wasm: new URL(wasm.default, location.href).href };
    return ort;
  })().catch((e: unknown) => { engine = null; throw e; }));
}

export const registry = async (): Promise<Entry[]> => { const r = await fetch('./models/registry.json'); if (!r.ok) throw new Error('no list of models'); const all = (await r.json()) as { models: Entry[] }; return all.models; };

export function network(entry: Entry): Promise<InferenceSession> {
  let s = loaded.get(entry.id);
  if (!s) {
    s = runtime().then((ort) => ort.InferenceSession.create(`./models/${entry.file}`, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' }));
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
