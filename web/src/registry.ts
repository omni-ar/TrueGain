import type { Engine } from './engine/engine';
import type { Layer, Volume } from './engine/types';

type Module = { create?: (engine: Engine) => Layer | Volume };
/** Every file in world/ that exports `create(engine)` is a layer or a volume. Its file name is its name. */
const files = import.meta.glob<Module>('./world/*.ts');
export const available = (): string[] => Object.keys(files).map((k) => k.slice(8, -3));

export async function addWorld(engine: Engine, only?: readonly string[]): Promise<void> {
  for (const [path, load] of Object.entries(files)) {
    if (only && !only.includes(path.slice(8, -3))) continue;
    const m = await load();
    if (!m.create) continue;
    const part = m.create(engine);
    if ('render' in part) engine.addVolume(part); else engine.add(part);
  }
}
