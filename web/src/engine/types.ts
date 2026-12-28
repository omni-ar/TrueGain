import type * as THREE from 'three';

/** Each chapter of the film happens in one zone. Only one zone is visible at a time, and every zone is centred on the origin. */
export type Zone = 'sea' | 'ridge' | 'valley' | 'city' | 'high' | 'hangar';

/** opaque: drawn first, may use three's lit materials. water: may read the opaque colour and depth. blend: smoke, fire, glass-like things. */
export type Stage = 'opaque' | 'water' | 'blend';

export interface Quality {
  tier: 0 | 1 | 2;
  pixelRatio: number;
  msaa: number;
  shadowSize: number;
  oceanSize: 128 | 256;
  ssrSteps: number;
  cloudScale: number;
  cloudSteps: number;
  foliage: number;
  particles: number;
}

export interface LightState {
  /** Unit vector from the scene towards the sun. */
  sunDir: THREE.Vector3;
  /** Sunlight reaching the ground, linear, already dimmed and reddened by the air. */
  sunColor: THREE.Color;
  /** Average light from the sky, linear. */
  skyColor: THREE.Color;
  /** Haze per metre at sea level, and the height in metres over which it thins out. */
  haze: number;
  hazeHeight: number;
  exposure: number;
}

/** One set of uniform objects shared by every custom material, so a value is written once per frame. */
export interface Shared {
  uTime: { value: number };
  uCamPos: { value: THREE.Vector3 };
  uSunDir: { value: THREE.Vector3 };
  uSunColor: { value: THREE.Color };
  uSkyColor: { value: THREE.Color };
  uHaze: { value: THREE.Vector2 };
  uSkyLUT: { value: THREE.Texture | null };
  uSceneColor: { value: THREE.Texture | null };
  uSceneDepth: { value: THREE.Texture | null };
  uResolution: { value: THREE.Vector2 };
  uNearFar: { value: THREE.Vector2 };
  uViewProj: { value: THREE.Matrix4 };
  uInvViewProj: { value: THREE.Matrix4 };
  uBlue: { value: THREE.Texture | null };
  uFrame: { value: number };
}

export interface Frame {
  /** Seconds since the page started. Use it for waves, wind and drifting cloud. */
  time: number;
  dt: number;
  index: number;
  zone: Zone;
  camera: THREE.PerspectiveCamera;
  light: LightState;
  quality: Quality;
  shared: Shared;
  renderer: THREE.WebGLRenderer;
  /** Drawing size in pixels. */
  width: number;
  height: number;
}

export interface Layer {
  readonly name: string;
  readonly stage: Stage;
  readonly zones: readonly Zone[];
  readonly object: THREE.Object3D;
  init(f: Frame): Promise<void> | void;
  /** Only called while the current zone is in `zones`. */
  update(f: Frame): void;
  dispose?(): void;
}

/** A volume is marched after everything solid. It returns premultiplied light in rgb and what still shines through in a. */
export interface Volume {
  readonly name: string;
  readonly zones: readonly Zone[];
  init(f: Frame): Promise<void> | void;
  render(f: Frame, depth: THREE.Texture): THREE.Texture;
  dispose?(): void;
}
