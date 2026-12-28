import type { Quality } from './types';

const TIERS: readonly Quality[] = [
  { tier: 0, pixelRatio: 0.75, msaa: 0, shadowSize: 1024, oceanSize: 128, ssrSteps: 0, cloudScale: 0.25, cloudSteps: 36, foliage: 0.3, particles: 0.4 },
  { tier: 1, pixelRatio: 1, msaa: 2, shadowSize: 2048, oceanSize: 128, ssrSteps: 20, cloudScale: 0.34, cloudSteps: 56, foliage: 0.6, particles: 0.75 },
  { tier: 2, pixelRatio: 1.25, msaa: 4, shadowSize: 2048, oceanSize: 256, ssrSteps: 36, cloudScale: 0.5, cloudSteps: 80, foliage: 1, particles: 1 },
];

export const quality = (tier: number): Quality => ({ ...TIERS[Math.max(0, Math.min(2, tier))]! });

/** First guess from the graphics card's name. The frame timer corrects it afterwards. */
export function guessTier(gpu: string): 0 | 1 | 2 {
  if (/swiftshader|llvmpipe|software|basic render/i.test(gpu)) return 0;
  if (/rtx|radeon rx|radeon pro|apple m[2-9]|arc a[57]/i.test(gpu)) return 2;
  if (/adreno|mali|powervr|apple gpu|intel.*(hd|uhd) graphics/i.test(gpu)) return 0;
  return 1;
}
