import * as THREE from 'three';
import { Pass } from '../engine/pass';
import type { Frame, Zone } from '../engine/types';

/**
 * The ground of the three land zones. Each zone is grown once on the graphics card: rock is pushed up while rivers cut it down
 * (stream-power erosion with a slope limit), coarse grid first, then finer ones. The result is two height maps, a wide one and a
 * finer one along the flight corridor, plus normals, sun shadow, open sky and what grows where.
 */
export type LandZone = 'ridge' | 'valley' | 'city';
export const LAND_ZONES: readonly LandZone[] = ['ridge', 'valley', 'city'];
export const isLand = (z: Zone): z is LandZone => z === 'ridge' || z === 'valley' || z === 'city';

interface Rect { x: number; z: number; w: number; h: number }
export const FAR: Rect = { x: -32768, z: -40768, w: 65536, h: 65536 };
export const NEAR: Rect = { x: -6144, z: -26624, w: 12288, h: 32768 };

export interface LandMaps {
  zone: LandZone;
  height: [THREE.Texture, THREE.Texture];
  normal: [THREE.Texture, THREE.Texture];
  /** r sunlight, g open sky, b forest, a flow of water */
  cover: [THREE.Texture, THREE.Texture];
  /** r fallen debris, g curvature, b wetness, a unused */
  soil: [THREE.Texture, THREE.Texture];
  /** Shadows of single trees along the corridor, filled in by foliage.ts. */
  woods: THREE.Texture | null;
  cpu: { far: Float32Array; near: Float32Array };
  sunKey: string;
  targets: THREE.WebGLRenderTarget[];
  shade: (sun: THREE.Vector3) => void;
}

/** Ground covered by the tree shadow map: x from, z from, width, length. */
export const WOODS = [-1536, -21700, 3072, 26880] as const;

export const NOISE = /* glsl */ `
uvec2 pcg2(uvec2 v){ v = v * 1664525u + 1013904223u; v.x += v.y * 1664525u; v.y += v.x * 1664525u; v ^= v >> 16u; v.x += v.y * 1664525u; v.y += v.x * 1664525u; v ^= v >> 16u; return v; }
vec2 cellRand(ivec2 c){ return vec2(pcg2(uvec2(c + 65536)) >> 8u) / 16777216.; }
vec2 gvec(ivec2 c){ float a = cellRand(c).x * 6.2831853; return vec2(cos(a), sin(a)); }
float gn(vec2 p){ vec2 b = floor(p), f = p - b; ivec2 i = ivec2(b); vec2 u = f * f * f * (f * (f * 6. - 15.) + 10.);
  return 1.5 * mix(mix(dot(gvec(i), f), dot(gvec(i + ivec2(1, 0)), f - vec2(1., 0.)), u.x), mix(dot(gvec(i + ivec2(0, 1)), f - vec2(0., 1.)), dot(gvec(i + ivec2(1, 1)), f - vec2(1., 1.)), u.x), u.y); }
const mat2 TURN = mat2(.8, .6, -.6, .8);
float sq(float x){ return x * x; }
float fbm(vec2 p, int n){ float s = 0., a = .5; for (int i = 0; i < 8; i++){ if (i >= n) break; s += a * gn(p); p = TURN * p * 2.03 + 17.3; a *= .5; } return s; }
float ridged(vec2 p, int n){ float s = 0., a = .5, w = 1.; for (int i = 0; i < 8; i++){ if (i >= n) break; float v = 1. - abs(gn(p)); v *= v; s += a * v * w; w = clamp(v * 1.4, 0., 1.); p = TURN * p * 2.07 + 9.1; a *= .5; } return s; }
`;

/** Shared look-ups. The near map already equals the far map along its border, so choosing one of them leaves no seam. */
export const LAND_GLSL = /* glsl */ `
uniform highp sampler2D uHFar, uHNear;
const vec4 FAR_R = vec4(${FAR.x.toFixed(1)}, ${FAR.z.toFixed(1)}, ${FAR.w.toFixed(1)}, ${FAR.h.toFixed(1)}), NEAR_R = vec4(${NEAR.x.toFixed(1)}, ${NEAR.z.toFixed(1)}, ${NEAR.w.toFixed(1)}, ${NEAR.h.toFixed(1)});
vec4 bilin(highp sampler2D t, vec2 uv){ ivec2 s = textureSize(t, 0); vec2 q = clamp(uv * vec2(s) - .5, vec2(0.), vec2(s) - 1.001); ivec2 i = ivec2(q); vec2 f = q - vec2(i);
  return mix(mix(texelFetch(t, i, 0), texelFetch(t, i + ivec2(1, 0), 0), f.x), mix(texelFetch(t, i + ivec2(0, 1), 0), texelFetch(t, i + ivec2(1, 1), 0), f.x), f.y); }
bool inNear(vec2 p){ vec2 n = (p - NEAR_R.xy) / NEAR_R.zw; return n.x > .001 && n.x < .999 && n.y > .001 && n.y < .999; }
float landHeight(vec2 p){ return inNear(p) ? bilin(uHNear, (p - NEAR_R.xy) / NEAR_R.zw).r : bilin(uHFar, (p - FAR_R.xy) / FAR_R.zw).r; }
`;

/** Street level in the city, and the part of the airfield there that nothing else may use. */
export const CITY_LEVEL = 2.4, FIELD_SIDE = 318, FIELD_END = -2872;
/** Shoreline of the bay, the same in both languages. */
export const coastX = (z: number): number => 905 + 190 * Math.exp(-(((z + 10800) / 1500) ** 2)) - 70 * Math.exp(-(((z + 6100) / 800) ** 2));
const COAST_GLSL = 'float coastX(float z){ float a = (z + 10800.) / 1500., b = (z + 6100.) / 800.; return 905. + 190. * exp(-a * a) - 70. * exp(-b * b); }';

/** The city's river: down the flight corridor, then round into the bay just past the airfield. */
export const RIVER_HALF = 150;
export const RIVER_LINE: readonly (readonly [number, number])[] = [[-9000, -19900], [-6200, -18300], [-3900, -16700], [-2200, -15200], [-1050, -13900], [-380, -12850], [-60, -11950], [0, -11300],
  ...Array.from({ length: 11 }, (_, i) => { const t = i / 10, u = 1 - t; return [2 * u * t * 20 + t * t * 1250, u * u * -4500 + 2 * u * t * -3170 + t * t * -3090] as const; })];
/** Metres from the river's edge, negative on the water. */
export function riverGap(x: number, z: number): number {
  let d = 1e9; for (let i = 0; i + 1 < RIVER_LINE.length; i++) { const [ax, az] = RIVER_LINE[i]!, [bx, bz] = RIVER_LINE[i + 1]!, ux = bx - ax, uz = bz - az, t = Math.min(1, Math.max(0, ((x - ax) * ux + (z - az) * uz) / (ux * ux + uz * uz))); d = Math.min(d, Math.hypot(x - ax - ux * t, z - az - uz * t)); } return d - RIVER_HALF;
}
export const GAP_GLSL = `const vec2 RL[${RIVER_LINE.length}] = vec2[${RIVER_LINE.length}](${RIVER_LINE.map(([x, z]) => `vec2(${x.toFixed(2)}, ${z.toFixed(2)})`).join(', ')});
float riverGap(vec2 p){ float d = 1e9; for (int i = 0; i < ${RIVER_LINE.length - 1}; i++){ vec2 u = RL[i + 1] - RL[i], v = p - RL[i]; d = min(d, length(v - u * clamp(dot(v, u) / dot(u, u), 0., 1.))); } return d - ${RIVER_HALF.toFixed(1)}; }`;

/** Middle and half width of the river in the valley. Needs NOISE. */
export const RIVER_GLSL = /* glsl */ `
    float riverX(float z){ float f = smoothstep(-2700., -5200., z) + smoothstep(700., 3000., z); return mix(640., 330. * sin(z / 1500. + .7) + 260. * gn(vec2(z / 2700., 8.)), min(f, 1.)); }
    float riverW(float z){ return 46. + 26. * gn(vec2(z / 800., 2.)) + 330. * smoothstep(1700., 0., abs(z + 9700.)) + 180. * smoothstep(1500., 0., abs(z + 15800.)); }`;
/** The braided stream on the ridge's valley floor, on both sides of the airfield. x: metres from its middle, y: half width of its gravel. Needs NOISE. */
export const STREAM_GLSL = /* glsl */ `
    vec2 stream(vec2 p){ float z = p.y, x = 95. * gn(vec2(z / 1500., 61.)) + 60. * sin(z / 910. + 1.3) + 300. * smoothstep(-4300., -3000., z) * smoothstep(2600., 900., z); return vec2(p.x - x + 20. * gn(p / 170.) + 7. * gn(p / 41.), (34. + 24. * gn(vec2(z / 620., 71.))) * max(smoothstep(-2950., -3500., z), smoothstep(700., 1400., z))); }`;
/** Level of the river. */
export const RIVER_Y = -2.2;

/** x: how fast rock rises, y: height of ground that never moves, z: 1 where it never moves, w: steepest stable slope. */
const CONTROL: Record<LandZone, string> = {
  ridge: /* glsl */ `
    /** Side valleys that open into the main one. x: distance outside the valley floor, y: height of the floor. */
    vec2 side(vec2 p, float z0, float s, float lean, float wide, float seed, float floorAt){
      vec2 d = normalize(vec2(s, -lean)), v = p - vec2(s * 200., z0); float t = dot(v, d), off = dot(v, vec2(-d.y, d.x)) + 520. * gn(vec2(t / 2300., seed)) * smoothstep(0., 1500., t) + 90. * gn(vec2(t / 480., seed + 4.));
      float w = mix(wide, wide * .3, smoothstep(0., 7000., t)); return vec2(max(abs(off) - w, max(-t, t - 8200.)), floorAt + .035 * max(t, 0.) + 230. * smoothstep(900., 2600., t) + 260. * smoothstep(4200., 5200., t)); }
    float floorAt(float z){ return 250. * smoothstep(-2900., -17000., z) + 40. * smoothstep(700., 7000., z) - .5; }
    vec4 control(vec2 p){
      float z = p.y, field = smoothstep(700., 0., max(abs(z + 1200.) - 1700., 0.));
      float l = -(250. + 640. * sq(.5 + .5 * gn(vec2(z / 2300., 3.7))) + 110. * gn(vec2(z / 610., 5.))), r = 250. + 640. * sq(.5 + .5 * gn(vec2(z / 2100., 21.7))) + 110. * gn(vec2(z / 560., 15.));
      l = min(l, -300. * field); r = max(r, 300. * field);
      float d = max(l - p.x, p.x - r), base = floorAt(z);
      base += (1. - field) * (6. * gn(p / 310.) + 3. * gn(p / 90.) + 16. * smoothstep(-260., 40., d));
      float keepOut = 1e9; vec2 v;
      #define SIDE(z0, s, lean, wide, seed) v = side(p, z0, s, lean, wide, seed, floorAt(z0)); if (v.x < d){ d = v.x; base = v.y + 5. * gn(p / 210.); }
      SIDE(-3900., 1., .55, 230., 2.) SIDE(-6700., -1., .35, 260., 5.) SIDE(-10100., 1., .8, 210., 8.) SIDE(-13300., -1., .7, 280., 11.) SIDE(2300., -1., -.3, 220., 14.) SIDE(-18600., 1., .4, 260., 17.)
      vec2 q = p + 900. * vec2(gn(p / 4700. + 11.), gn(p / 4700. + 37.));
      float mass = fbm(q / 6400. + 3., 3), peaks = ridged(q / 6100. + 7., 2), up = smoothstep(-20., 600., d) * (.45 + 1.15 * peaks + .6 * mass) * mix(1., .72, smoothstep(9000., 26000., abs(p.x)));
      float hard = .98 + .5 * gn(q / 1500.) + .3 * gn(p / 330. + 5.) + .14 * gn(p / 97.);
      return vec4(max(up, .06), base, step(d, 0.), clamp(hard, .45, 1.9)); }`,
  valley: /* glsl */ `
    ${RIVER_GLSL}
    vec4 control(vec2 p){
      float z = p.y, field = smoothstep(700., 0., max(abs(z + 1200.) - 1700., 0.)), rx = riverX(z);
      float l = min(-(330. + 420. * (.5 + .5 * gn(vec2(z / 2600., 3.)))), rx - 170. - riverW(z)), r = max(330. + 420. * (.5 + .5 * gn(vec2(z / 2400., 23.))), rx + 170. + riverW(z));
      float d = max(l - p.x, p.x - r), rd = abs(p.x - rx + 14. * gn(p / 130.)) - riverW(z);
      float bank = smoothstep(-34., 16., rd), base = mix(-7., 1.4 + 5. * smoothstep(10., 420., rd) + 1.6 * gn(p / 240.) * smoothstep(20., 120., rd), bank);
      base = mix(base, -.5, field * smoothstep(420., 260., abs(p.x)));
      vec2 q = p + 700. * vec2(gn(p / 3900. + 51.), gn(p / 3900. + 77.));
      float mass = fbm(q / 5200. + 9., 3), up = smoothstep(-60., 1500., d) * (.75 + .9 * mass) * mix(1., 2.3, smoothstep(6000., 22000., abs(p.x) + .55 * max(-z - 17000., 0.)));
      return vec4(max(up, .05), base, step(d, 0.), clamp(.52 + .2 * gn(q / 900.) + .1 * gn(p / 210.), .3, .85)); }`,
  city: /* glsl */ `
    ${COAST_GLSL}
    ${GAP_GLSL}
    vec4 control(vec2 p){
      float z = p.y, wob = 1100. * gn(p / 5200. + 2.) + 420. * gn(p / 1700.);
      float bay = p.x - coastX(z), farShore = 12500. + 1.3 * wob - .22 * max(-z - 9000., 0.);
      float head = -21500. + 1.2 * wob + .35 * max(p.x - 900., 0.);           // the hills ahead close the bay
      float land = max(p.x - farShore, 0.) + 0.;
      float hills = max(max(-6200. + wob - p.x, head - z), max(p.x - farShore - 260., z - 11500. + wob));
      float wet = smoothstep(-44., -10., bay) * smoothstep(120., -40., max(p.x - farShore, head - z)); wet = max(wet, .8 * smoothstep(44., 10., riverGap(p)));   // the quays hide the slope
      float base = mix(${(CITY_LEVEL - 0.6).toFixed(2)}, -24., wet);
      base = mix(base, -.5, smoothstep(${(FIELD_END - 30).toFixed(1)}, ${FIELD_END.toFixed(1)}, z) * smoothstep(${(FIELD_SIDE + 26).toFixed(1)}, ${FIELD_SIDE.toFixed(1)}, abs(p.x)));
      vec2 q = p + 800. * vec2(gn(p / 4300. + 31.), gn(p / 4300. + 87.));
      float up = smoothstep(0., 2600., hills) * (.8 + .9 * fbm(q / 6000., 3));
      return vec4(max(up, .04), base, step(hills, 0.), clamp(.5 + .22 * gn(q / 1100.) + .1 * gn(p / 260.), .3, .85)); }`,
};
/** relief: uplift over erodibility in metres. fill: how much debris settles. scale: map detail compared to the tier's full size. bands: how much hard and soft layers differ. */
const SHAPE: Record<LandZone, { relief: number; fill: number; scale: number; bands: number }> = {
  ridge: { relief: 640, fill: 1, scale: 1, bands: 0.5 },
  valley: { relief: 120, fill: 1.6, scale: 0.75, bands: 0.15 },
  city: { relief: 84, fill: 1.6, scale: 0.5, bands: 0.1 },
};

const GROWS: Record<LandZone, string> = {
  ridge: /* glsl */ `${STREAM_GLSL}
    float grows(vec2 p, float h, float slope, float flow, float curve, float debris){
    float line = 760. + 190. * gn(p / 900.) + 90. * gn(p / 210.) + 160. * smoothstep(.4, .7, flow);
    float g = smoothstep(line + 60., line - 190., h) * smoothstep(1.25, .72, slope);
    g *= smoothstep(-.34, .12, gn(p / 420. + 4.) + .55 * gn(p / 130.) + .5 * smoothstep(.12, .3, slope) - .1);
    g *= smoothstep(205., 330., abs(p.x) + 45. * gn(p / 95.) + 105. * max(smoothstep(-3200., -4200., p.y), smoothstep(700., 1700., p.y))); vec2 s = stream(p); g *= smoothstep(4., 26., abs(s.x) - s.y); return g; }`,
  valley: /* glsl */ `float grows(vec2 p, float h, float slope, float flow, float curve, float debris){
    float g = smoothstep(1.1, .7, slope) * smoothstep(1.5, 4.5, h) * smoothstep(1500., 1150., h + 160. * gn(p / 700.));
    float open = gn(p / 760. + 14.) + .55 * gn(p / 240.) + .28 * gn(p / 80.);
    g *= smoothstep(-.52, -.2, open + .75 * smoothstep(.06, .26, slope) - .12);
    float side = abs(p.x) + 50. * gn(p / 110.); g *= smoothstep(190., 280., side + 70. * smoothstep(-3000., -4200., p.y)); return g; }`,
  city: /* glsl */ `float grows(vec2 p, float h, float slope, float flow, float curve, float debris){ return smoothstep(.05, .2, slope) * smoothstep(-.4, .1, gn(p / 500.) + .4 * gn(p / 140.)); }`,
};

const HEAD = 'uniform highp sampler2D uS, uC; uniform vec2 uOrg; uniform float uDx;\n';
const OFF = 'const ivec2 N8[8] = ivec2[8](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1), ivec2(1, 1), ivec2(-1, 1), ivec2(1, -1), ivec2(-1, -1));\n';

type U = Record<string, THREE.IUniform>;

class Baker {
  private readonly u: U = {
    uS: { value: null }, uC: { value: null }, uOrg: { value: new THREE.Vector2() }, uDx: { value: 1 }, uRelief: { value: 1 }, uStep: { value: 0.1 }, uFill: { value: 0.2 }, uGrit: { value: 0 }, uBands: { value: 0 },
    uHFar: { value: null }, uHNear: { value: null }, uCoarse: { value: null }, uCOrg: { value: new THREE.Vector4() }, uIsNear: { value: 0 }, uSunStep: { value: new THREE.Vector4() }, uSunFar: { value: null }, uSun2: { value: new THREE.Vector2() }, uState: { value: null },
    uMap: { value: null }, uAO: { value: null }, uGrow: { value: null },
  };
  private readonly passes = new Map<string, Pass>();
  constructor(private readonly r: THREE.WebGLRenderer) {}

  /** Compiles every shader for the given zones side by side, so that baking later does not wait for the compiler. */
  async compile(zones: readonly LandZone[]): Promise<void> {
    this.dry = true; for (const z of zones) this.steps(z, 2, new THREE.Vector3(0, 1, 0)).next(); this.shade(null, [], [], [], new THREE.Vector3(0, 1, 0)); this.read(null, 4, 4); this.dry = false;
    const cam = new THREE.Camera(); await Promise.all([...this.passes.values()].map((p) => this.r.compileAsync(p['scene'], cam)));
  }
  private dry = false;

  private pass(name: string, code: () => string): Pass {
    let p = this.passes.get(name);
    if (!p) { p = new Pass(HEAD + code(), this.u); this.passes.set(name, p); }
    return p;
  }
  private target(w: number, h: number, format: THREE.PixelFormat, type: THREE.TextureDataType, mips = false): THREE.WebGLRenderTarget {
    const t = new THREE.WebGLRenderTarget(w, h, { format, type, depthBuffer: false, generateMipmaps: mips, minFilter: mips ? THREE.LinearMipmapLinearFilter : THREE.NearestFilter, magFilter: mips ? THREE.LinearFilter : THREE.NearestFilter });
    if (mips) t.texture.anisotropy = 8;
    return t;
  }

  /** Runs in small steps so it can be spread over frames. Zones share one set of uniforms, so each step puts its own values back first. */
  *bake(zone: LandZone, tier: number, sun: THREE.Vector3): Generator<void, LandMaps> {
    const g = this.steps(zone, tier, sun); let saved: [THREE.IUniform, unknown][] = [];
    for (;;) {
      for (const [k, v] of saved) if (k.value && typeof k.value === 'object' && 'copy' in k.value && !(k.value instanceof THREE.Texture)) k.value.copy(v); else k.value = v;
      const s = g.next(); if (s.done) return s.value;
      saved = Object.values(this.u).map((k) => [k, k.value && typeof k.value === 'object' && 'copy' in k.value && !(k.value instanceof THREE.Texture) ? k.value.clone() : k.value]);
      yield;
    }
  }

  private *steps(zone: LandZone, tier: number, sun: THREE.Vector3): Generator<void, LandMaps> {
    const { u, r } = this, shape = SHAPE[zone], full = tier === 2 ? 1 : tier === 1 ? 0.75 : 0.5;
    const size = (n: number, k: number): number => Math.round((n * full * k) / 64) * 64;
    const farN = size(2048, Math.max(shape.scale, 0.75)), nearW = size(1536, shape.scale), nearH = (nearW * 8) / 3;
    u.uRelief!.value = shape.relief; u.uBands!.value = shape.bands;

    const control = this.pass(`control-${zone}`, () => `${NOISE}${CONTROL[zone]} void main(){ o = control(uOrg + gl_FragCoord.xy * uDx); }`);
    const start = this.pass('start', () => `${NOISE} void main(){ vec4 c = texelFetch(uC, ivec2(gl_FragCoord.xy), 0); vec2 p = uOrg + gl_FragCoord.xy * uDx; o = vec4(c.y + (1. - c.z) * (30. + 60. * c.x + 40. * fbm(p / 2400., 5)), uDx * uDx, 0., 0.); }`);
    // Water collects from every higher neighbour in proportion to slope squared; rock wears towards the lowest neighbour.
    const erode = this.pass('erode', () => `${OFF}${NOISE} uniform float uRelief, uStep, uBands; void main(){
      ivec2 p = ivec2(gl_FragCoord.xy), m = textureSize(uS, 0) - 1; vec4 s = texelFetch(uS, p, 0), c = texelFetch(uC, p, 0);
      vec2 wp = uOrg + gl_FragCoord.xy * uDx; float bed = s.x + dot(wp, vec2(.16, -.1)); c.w *= 1. + uBands * (gn(vec2(bed / 210., 3.1)) + .5 * gn(vec2(bed / 74., 8.3))) * smoothstep(150., 500., s.x);
      float best = 0., hr = s.x, dr = uDx, sum = 0., area = uDx * uDx;
      for (int i = 0; i < 8; i++){ vec4 n = texelFetch(uS, clamp(p + N8[i], ivec2(0), m), 0); float d = (i < 4 ? 1. : 1.41421) * uDx, g = (s.x - n.x) / d;
        if (g > best){ best = g; hr = n.x; dr = d; } if (g > 0.) sum += g * g; else if (n.z > 0.) area += n.y * g * g / n.z; }
      float k = uStep * sqrt(min(area, 4e7)) / dr, h = (s.x + uStep * uRelief * c.x + k * hr) / (1. + k);
      h = min(h, hr + c.w * dr); if (best <= 0.) h = s.x + uStep * uRelief * c.x;
      if (p.x == 0 || p.y == 0 || p.x == m.x || p.y == m.y){ h = s.x; area = max(area, s.y); }
      o = vec4(mix(h, c.y, c.z), area, sum, s.w); }`);
    // Hollows fill with debris, ridges stay sharp.
    const settle = this.pass('settle', () => `${OFF} uniform float uFill; void main(){
      ivec2 p = ivec2(gl_FragCoord.xy), m = textureSize(uS, 0) - 1; vec4 s = texelFetch(uS, p, 0), c = texelFetch(uC, p, 0); float a = 0., lo = 1e9, hi = -1e9;
      for (int i = 0; i < 8; i++){ float h = texelFetch(uS, clamp(p + N8[i], ivec2(0), m), 0).x; a += h * (i < 4 ? .15 : .1); lo = min(lo, h); hi = max(hi, h); }
      float up = max(a - s.x, 0.) * uFill * smoothstep(1.5, .7, (hi - lo) / (2.2 * uDx)) * (1. - c.z); o = vec4(s.x + up, s.y, s.z, s.w + up); }`);
    const refine = this.pass('refine', () => `${NOISE} uniform highp sampler2D uCoarse; uniform vec4 uCOrg; uniform float uGrit; uniform int uIsNear;
      vec4 cub(vec2 uv){ vec2 s = vec2(textureSize(uCoarse, 0)), q = uv * s - .5, b = floor(q), f = q - b; vec4 r = vec4(0.); float ws = 0.;
        for (int j = -1; j <= 2; j++) for (int i = -1; i <= 2; i++){ vec2 d = abs(vec2(float(i), float(j)) - f); vec2 w = mix(vec2(2. / 3.) - d * d * (1. - d * .5), pow(max(2. - d, 0.), vec2(3.)) / 6., step(1., d)); vec4 v = texelFetch(uCoarse, clamp(ivec2(b) + ivec2(i, j), ivec2(0), ivec2(s) - 1), 0); r += v * w.x * w.y; ws += w.x * w.y; } return r / ws; }
      void main(){ ivec2 q = ivec2(gl_FragCoord.xy); vec4 c = texelFetch(uC, q, 0); vec2 p = uOrg + gl_FragCoord.xy * uDx; vec4 s = cub((p - uCOrg.xy) / uCOrg.zw);
        float n = gn(p / (uDx * 5.3)) + .6 * gn(p / (uDx * 11.7) + 3.) + .4 * gn(p / (uDx * 2.9) + 7.); s.x += n * uGrit * uDx * c.w * (1. - c.z);
        o = vec4(mix(s.x, c.y, c.z), s.y, 0., s.w); }`);

    const heights = this.pass('height', () => `uniform int uIsNear; ${LAND_GLSL}
      void main(){ vec2 p = uOrg + gl_FragCoord.xy * uDx; float h = texelFetch(uS, ivec2(gl_FragCoord.xy), 0).x;
        if (uIsNear == 1){ vec2 e = min(p - NEAR_R.xy, NEAR_R.xy + NEAR_R.zw - p); h = mix(bilin(uHFar, (p - FAR_R.xy) / FAR_R.zw).r, h, smoothstep(60., 900., min(e.x, e.y))); } o = vec4(h, 0., 0., 1.); }`);
    const normals = this.pass('normal', () => `void main(){ ivec2 p = ivec2(gl_FragCoord.xy), m = textureSize(uS, 0) - 1;
      #define H(x, y) texelFetch(uS, clamp(p + ivec2(x, y), ivec2(0), m), 0).r
      float a = H(-1, -1), b = H(0, -1), c = H(1, -1), d = H(-1, 0), e = H(1, 0), f = H(-1, 1), g = H(0, 1), h = H(1, 1);
      vec3 n = normalize(vec3((a + 2. * d + f - c - 2. * e - h) / (8. * uDx), 1., (a + 2. * b + c - f - 2. * g - h) / (8. * uDx))); o = vec4(n.xz, 0., 1.); }`);
    const soil = this.pass('soil', () => `uniform highp sampler2D uState; void main(){ ivec2 q = ivec2(gl_FragCoord.xy) * 2, m = textureSize(uState, 0) - 1; vec4 s = vec4(0.); float ring = 0.;
      for (int j = 0; j < 2; j++) for (int i = 0; i < 2; i++) s += texelFetch(uState, min(q + ivec2(i, j), m), 0) * .25;
      for (int j = -1; j <= 1; j++) for (int i = -1; i <= 1; i++) ring += texelFetch(uState, clamp(q + ivec2(i, j) * 5, ivec2(0), m), 0).x / 9.;
      float flow = (log2(max(s.y, 1.)) - 7.) / 18.; o = vec4(clamp(s.w / 24., 0., 1.), clamp(.5 + (s.x - ring) / (uDx * 5.), 0., 1.), clamp(flow, 0., 1.), 1.); }`);
    const sky = this.pass(`sky-${zone}`, () => `${NOISE}${LAND_GLSL}${GROWS[zone]} uniform highp sampler2D uState; void main(){ vec2 p = uOrg + gl_FragCoord.xy * uDx; float h = landHeight(p), v = 0.; float a0 = cellRand(ivec2(gl_FragCoord.xy) & 3).x * .628;
      for (int i = 0; i < 10; i++){ float a = a0 + float(i) * .6283185, t = uDx * 1.6, s = 0.; vec2 d = vec2(cos(a), sin(a)); for (int k = 0; k < 9; k++){ s = max(s, (landHeight(p + d * t) - h) / t); t *= 1.95; } v += 1. / (1. + s * s); }
      ivec2 q = ivec2(gl_FragCoord.xy), m = textureSize(uState, 0) - 1; vec4 st = texelFetch(uState, q, 0);
      float sl = length(vec2(texelFetch(uState, min(q + ivec2(1, 0), m), 0).x - texelFetch(uState, max(q - ivec2(1, 0), ivec2(0)), 0).x, texelFetch(uState, min(q + ivec2(0, 1), m), 0).x - texelFetch(uState, max(q - ivec2(0, 1), ivec2(0)), 0).x)) / (2. * uDx);
      float flow = clamp((log2(max(st.y, 1.)) - 7.) / 18., 0., 1.); o = vec4(v / 10., clamp(grows(p, h, sl, flow, 0., st.w), 0., 1.), flow, 1.); }`);
    if (this.dry) return null as never;

    const tmp: THREE.WebGLRenderTarget[] = [];
    const grid = (w: number, h: number): { a: THREE.WebGLRenderTarget; b: THREE.WebGLRenderTarget; c: THREE.WebGLRenderTarget } => {
      const g = { a: this.target(w, h, THREE.RGBAFormat, THREE.FloatType), b: this.target(w, h, THREE.RGBAFormat, THREE.FloatType), c: this.target(w, h, THREE.RGBAFormat, THREE.FloatType) };
      tmp.push(g.a, g.b, g.c); return g;
    };
    const free = (g: { a: THREE.WebGLRenderTarget; b: THREE.WebGLRenderTarget; c: THREE.WebGLRenderTarget }): void => { g.a.dispose(); g.b.dispose(); g.c.dispose(); };
    const setRect = (rect: Rect, w: number): void => { (u.uOrg!.value as THREE.Vector2).set(rect.x, rect.z); u.uDx!.value = rect.w / w; };
    let prev: ReturnType<typeof grid> | null = null, from: Rect = FAR;
    const level = function* (this: Baker, rect: Rect, w: number, h: number, passes: number, step: number, fills: number, grit: number): Generator<void, ReturnType<typeof grid>> {
      const g = grid(w, h); setRect(rect, w); control.render(r, g.c); u.uC!.value = g.c.texture;
      if (prev) { u.uCoarse!.value = prev.a.texture; (u.uCOrg!.value as THREE.Vector4).set(from.x, from.z, from.w, from.h); u.uGrit!.value = grit; refine.render(r, g.a); } else start.render(r, g.a);
      const run = (p: Pass): void => { u.uS!.value = g.a.texture; p.render(r, g.b); const t = g.a; g.a = g.b; g.b = t; };
      const batch = Math.max(1, Math.round(3e6 / (w * h)));
      for (let i = 0; i < passes; i++) { u.uStep!.value = step * (i > passes - 8 ? 0.5 : 1); run(erode); if (i % batch === batch - 1) { yield; setRect(rect, w); u.uC!.value = g.c.texture; } }
      u.uFill!.value = 0.85; for (let i = 0; i < Math.round(fills * shape.fill); i++) run(settle);
      if (prev && prev !== keep) free(prev);
      prev = g; from = rect; return g;
    }.bind(this);

    let keep: ReturnType<typeof grid> | null = null;
    const n8 = farN / 8;
    yield* level(FAR, n8, n8, 420, 0.16, 2, 0);
    yield* level(FAR, n8 * 2, n8 * 2, 200, 0.1, 4, 0.22);
    yield* level(FAR, n8 * 4, n8 * 4, 90, 0.07, 6, 0.24);
    const farG = yield* level(FAR, farN, farN, 34, 0.05, 6, 0.26);
    keep = farG;
    const kn = nearW * nearH > 3e6 ? 2 : 1;
    if (kn === 2) yield* level(NEAR, nearW / 2, nearH / 2, 60, 0.05, 6, 0.24);
    const nearG = yield* level(NEAR, nearW, nearH, 26, 0.04, 8, 0.3);

    // Final heights. The near map runs into the far one along its border.
    const targets: THREE.WebGLRenderTarget[] = [];
    const make = (w: number, h: number, f: THREE.PixelFormat, t: THREE.TextureDataType, m: boolean): THREE.WebGLRenderTarget => { const x = this.target(w, h, f, t, m); targets.push(x); return x; };
    const hf = make(farN, farN, THREE.RedFormat, THREE.FloatType, false), hn = make(nearW, nearH, THREE.RedFormat, THREE.FloatType, false);
    setRect(FAR, farN); u.uIsNear!.value = 0; u.uS!.value = farG.a.texture; heights.render(r, hf);
    setRect(NEAR, nearW); u.uIsNear!.value = 1; u.uS!.value = nearG.a.texture; u.uHFar!.value = hf.texture; heights.render(r, hn);
    yield;

    // Open sky, from the height of the horizon in ten directions, and where trees grow.
    u.uHNear!.value = hn.texture;
    const nf = make(farN, farN, THREE.RGFormat, THREE.HalfFloatType, true), nn = make(nearW, nearH, THREE.RGFormat, THREE.HalfFloatType, true);
    const sf = make(farN / 2, farN / 2, THREE.RGBAFormat, THREE.UnsignedByteType, true), sn = make(nearW / 2, nearH / 2, THREE.RGBAFormat, THREE.UnsignedByteType, true);
    const vf = make(farN, farN, THREE.RGBAFormat, THREE.UnsignedByteType, false), vn = make(nearW, nearH, THREE.RGBAFormat, THREE.UnsignedByteType, false);
    setRect(FAR, farN); u.uS!.value = hf.texture; normals.render(r, nf); u.uState!.value = farG.a.texture; soil.render(r, sf); sky.render(r, vf); yield;
    setRect(NEAR, nearW); u.uS!.value = hn.texture; normals.render(r, nn); u.uState!.value = nearG.a.texture; soil.render(r, sn); sky.render(r, vn); yield;
    for (const t of tmp) t.dispose();

    const cf = make(farN, farN, THREE.RGBAFormat, THREE.UnsignedByteType, true), cn = make(nearW, nearH, THREE.RGBAFormat, THREE.UnsignedByteType, true);
    const cpu = { far: this.read(hf.texture, 512, 512), near: this.read(hn.texture, 768, 2048) };
    const maps: LandMaps = {
      zone, height: [hf.texture, hn.texture], normal: [nf.texture, nn.texture], cover: [cf.texture, cn.texture], soil: [sf.texture, sn.texture], woods: null, cpu, sunKey: '', targets,
      shade: (dir) => { this.shade(maps, [vf, vn], [cf, cn], [farN, nearW], dir); },
    };
    maps.shade(sun);
    return maps;
  }

  /**
   * Sun shadow. S(p) is the height the shadow reaches above p; doubling the look-ahead each pass gives the exact answer in a dozen passes.
   * It is done for the lower and upper edge of a slightly enlarged sun, which gives a soft edge that widens with distance.
   */
  private shade(maps: LandMaps | null, sky: THREE.WebGLRenderTarget[], out: THREE.WebGLRenderTarget[], widths: number[], sun: THREE.Vector3): void {
    const { u, r } = this, flat = Math.hypot(sun.x, sun.z) || 1e-4, el = Math.atan2(sun.y, flat), half = 0.0075;
    const t1 = Math.tan(Math.max(el - half, 0.002)), t2 = Math.tan(Math.max(el + half, 0.006));
    const first = this.pass('sun0', () => 'void main(){ o = texelFetch(uS, ivec2(gl_FragCoord.xy), 0).rrrr; }');
    const twice = this.pass('sun1', () => `${LAND_GLSL} uniform vec4 uSunStep; uniform highp sampler2D uSunFar; uniform int uIsNear; void main(){
      vec2 p = uOrg + gl_FragCoord.xy * uDx, q = p + uSunStep.xy; vec2 s = texelFetch(uS, ivec2(gl_FragCoord.xy), 0).rg, t = vec2(-1e4);
      vec4 R = uIsNear == 1 ? NEAR_R : FAR_R; vec2 k = (q - R.xy) / R.zw;
      if (k.x > 0. && k.x < 1. && k.y > 0. && k.y < 1.) t = bilin(uS, k).rg; else if (uIsNear == 1) t = bilin(uSunFar, (q - FAR_R.xy) / FAR_R.zw).rg;
      o = vec4(max(s, t - uSunStep.zw), 0., 1.); }`);
    const last = this.pass('sun2', () => `uniform highp sampler2D uHNear; uniform sampler2D uMap; void main(){ ivec2 p = ivec2(gl_FragCoord.xy); vec2 s = texelFetch(uS, p, 0).rg; float h = texelFetch(uHNear, p, 0).r; vec4 v = texelFetch(uMap, p, 0);
      float lit = clamp((h - s.y + .3 * uDx) / max(s.x - s.y, .3 * uDx), 0., 1.); o = vec4(lit * lit * (3. - 2. * lit), v.r, v.g, v.b); }`);
    if (!maps) return;
    let farS: THREE.WebGLRenderTarget | null = null;
    for (const near of [0, 1]) {
      const rect = near ? NEAR : FAR, w = widths[near]!, h = Math.round((w * rect.h) / rect.w), dx = rect.w / w;
      let a = this.target(w, h, THREE.RGFormat, THREE.FloatType), b = this.target(w, h, THREE.RGFormat, THREE.FloatType);
      (u.uOrg!.value as THREE.Vector2).set(rect.x, rect.z); u.uDx!.value = dx; u.uIsNear!.value = near; u.uSunFar!.value = farS?.texture ?? null;
      u.uS!.value = maps.height[near]!; first.render(r, a);
      for (let k = 0, d = dx; d < 14000; k++, d *= 2) {
        (u.uSunStep!.value as THREE.Vector4).set((sun.x / flat) * d, (sun.z / flat) * d, t1 * d, t2 * d);
        u.uS!.value = a.texture; twice.render(r, b); [a, b] = [b, a];
      }
      u.uS!.value = a.texture; const keepNear: unknown = u.uHNear!.value; u.uHNear!.value = maps.height[near]!; u.uMap!.value = sky[near]!.texture; last.render(r, out[near]!); u.uHNear!.value = keepNear;
      b.dispose(); if (near) { a.dispose(); farS?.dispose(); } else farS = a;
    }
    maps.sunKey = sunKey(sun);
  }

  /** Four heights per pixel, because reading back single-channel float targets is not supported everywhere. */
  private read(tex: THREE.Texture | null, w: number, h: number): Float32Array {
    const p = this.pass('pack', () => `uniform vec2 uSun2; ${LAND_GLSL} void main(){ vec4 v; for (int i = 0; i < 4; i++) v[i] = bilin(uS, vec2((floor(gl_FragCoord.x) * 4. + float(i) + .5) / uSun2.x, gl_FragCoord.y / uSun2.y)).r; o = v; }`);
    if (this.dry) return new Float32Array(0);
    const t = this.target(w / 4, h, THREE.RGBAFormat, THREE.FloatType), out = new Float32Array(w * h);
    (this.u.uSun2!.value as THREE.Vector2).set(w, h); this.u.uS!.value = tex; p.render(this.r, t);
    this.r.readRenderTargetPixels(t, 0, 0, w / 4, h, out); t.dispose();
    return out;
  }
}

const sunKey = (s: THREE.Vector3): string => `${s.x.toFixed(3)},${s.y.toFixed(3)},${s.z.toFixed(3)}`;
const done: Partial<Record<LandZone, LandMaps>> = {};
const going: Partial<Record<LandZone, Generator<void, LandMaps>>> = {};
let baker: Baker | null = null, ctx: Frame | null = null;

let ready: Promise<void> | null = null;
/** Every land layer awaits this in init. It compiles the baking shaders; the baking itself waits until a zone is needed. */
export function useLand(f: Frame): Promise<void> { ctx = f; baker ??= new Baker(f.renderer); return (ready ??= baker.compile(LAND_ZONES)); }

function sunFor(f: Frame): THREE.Vector3 { return f.light.sunDir; }

/** Grows the zone if that has not happened yet, and refreshes its shadows when the sun has moved. */
export function land(zone: LandZone): LandMaps {
  if (!ctx || !baker) throw new Error('land() needs useLand() first');
  let m = done[zone];
  const r = ctx.renderer, back = r.getRenderTarget();
  if (!m) {
    const g = going[zone] ?? baker.bake(zone, ctx.quality.tier, sunFor(ctx)); let s = g.next(); while (!s.done) s = g.next();
    m = done[zone] = s.value; delete going[zone];
  }
  if (ctx.zone === zone && m.sunKey !== sunKey(ctx.light.sunDir)) m.shade(ctx.light.sunDir);
  r.setRenderTarget(back);
  return m;
}

/** Does a little of the work for a zone that will be needed soon. Returns true once it is ready. Spread it over earlier frames to avoid a pause. */
export function growSome(zone: LandZone, steps = 1): boolean {
  if (done[zone]) return true;
  if (!ctx || !baker) return false;
  const g = (going[zone] ??= baker.bake(zone, ctx.quality.tier, sunFor(ctx))), r = ctx.renderer, back = r.getRenderTarget();
  for (let i = 0; i < steps; i++) { const s = g.next(); if (s.done) { done[zone] = s.value; delete going[zone]; break; } }
  r.setRenderTarget(back);
  return !!done[zone];
}

function sample(a: Float32Array, w: number, h: number, u: number, v: number): number {
  const x = Math.min(Math.max(u * w - 0.5, 0), w - 1.001), y = Math.min(Math.max(v * h - 0.5, 0), h - 1.001), i = x | 0, j = y | 0, fx = x - i, fy = y - j, k = j * w + i;
  return (a[k]! * (1 - fx) + a[k + 1]! * fx) * (1 - fy) + (a[k + w]! * (1 - fx) + a[k + w + 1]! * fx) * fy;
}

export function heightAt(zone: LandZone, x: number, z: number): number {
  const c = land(zone).cpu, u = (x - NEAR.x) / NEAR.w, v = (z - NEAR.z) / NEAR.h;
  if (u > 0.001 && u < 0.999 && v > 0.001 && v < 0.999) return sample(c.near, 768, 2048, u, v);
  return sample(c.far, 512, 512, (x - FAR.x) / FAR.w, (z - FAR.z) / FAR.h);
}
