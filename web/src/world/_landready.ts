import type { Zone } from '../engine/types';
import { prepareCity } from './city';
import { prepareTrees } from './foliage';
import { prepareGround } from './terrain';

const done = new Set<Zone>();

/**
 * Builds a zone's ground, trees and streets a little per call, so that cutting to it does not pause the film.
 * Call it once per frame while an earlier zone is on screen, after engine.init. Returns true when there is nothing left to do.
 */
export function prepareLand(zone: Zone, steps = 1): boolean {
  if (done.has(zone)) return true;
  if (!prepareGround(zone, steps)) return false;
  if (zone === 'city') prepareCity(); else prepareTrees(zone);
  done.add(zone); return true;
}
