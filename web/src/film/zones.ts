import type { Zone } from '../engine/types';

export interface ZoneLook {
  /** Degrees. Azimuth 0 is straight ahead of the flight, 90 is to the right. */
  sun: { elevation: number; azimuth: number };
  haze: number; hazeHeight: number; exposure: number;
  /** Colour of the light bouncing up from below, used for reflections on the aircraft. */
  ground: number;
}

/** One day, told across six places. The sun sets on the city and rises again as the last jet climbs. */
export const ZONES: Record<Zone, ZoneLook> = {
  sea: { sun: { elevation: 5, azimuth: 24 }, haze: 2.6e-5, hazeHeight: 900, exposure: 0.62, ground: 0x0b1c26 },
  ridge: { sun: { elevation: 36, azimuth: -52 }, haze: 1.7e-5, hazeHeight: 1800, exposure: 0.36, ground: 0x8a8f96 },
  valley: { sun: { elevation: 13, azimuth: 34 }, haze: 4.5e-5, hazeHeight: 700, exposure: 0.46, ground: 0x24301c },
  city: { sun: { elevation: 1.2, azimuth: -30 }, haze: 4.2e-5, hazeHeight: 800, exposure: 1.25, ground: 0x15161c },
  high: { sun: { elevation: 7, azimuth: 18 }, haze: 6e-6, hazeHeight: 2500, exposure: 0.52, ground: 0xb9b4b0 },
  hangar: { sun: { elevation: -3, azimuth: 0 }, haze: 6e-5, hazeHeight: 400, exposure: 2.2, ground: 0x08090b },
};
