import * as THREE from 'three';
import type { Engine } from '../engine/engine';
import { COMMON } from '../engine/glsl';
import { hdrTarget, Pass } from '../engine/pass';
import type { Frame, Volume, Zone } from '../engine/types';
import { cloudEnv, noClouds } from './_cloudEnv';
import { cloudNoise, WeatherMap } from './_cloudNoise';

interface Mood {
  kind: number;
  /** Metres covered by one tile of the weather map. */
  size: number;
  /** Lowest and highest possible cloud, and how far to look. */
  floor: number; ceiling: number; far: number;
  /** Size in metres of the noise blocks and how far they push the surface in and out. */
  lumps: number; push: number; crumbs: number; bite: number;
  /** 0 = soft joined noise, 1 = hard cauliflower heads. */
  hard: number;
  /** Light lost per metre in the thick of it, and metres from edge to full thickness. */
  density: number; soft: number;
  /** Shortest step in metres, and step as a share of the distance. */
  step: number; grow: number;
  cirrus: number;
  /** Light from below: the lit city. */
  below: [number, number, number];
  /** Extra haze over distance, metres to the point where little is left. */
  fade: number;
  wind: [number, number];
  shafts: number;
  /** 0 = flat base, 1 = base as lumpy as the top. */
  ragged: number; rise: number;
  sun: number; sky: number;
  /** How much crisper the edge is right in front of the camera. */
  crisp: number;
}

const BASE = { size: 48000, lumps: 3600, push: 230, crumbs: 520, bite: 84, hard: 0.5, density: 0.06, soft: 42, step: 6, grow: 0.011, cirrus: 0, below: [0, 0, 0] as [number, number, number], fade: 90000, wind: [4, -2] as [number, number], shafts: 0, ragged: 0.3, rise: 420, sun: 1.55, sky: 1, crisp: 0.32 };
const MOODS: Partial<Record<Zone, Mood>> = {
  high: { ...BASE, kind: 0, floor: 900, ceiling: 5400, far: 110000, push: 190, lumps: 2800, hard: 0.72, cirrus: 0.55, fade: 120000 },
  sea: { ...BASE, kind: 1, size: 64000, floor: 520, ceiling: 2700, far: 60000, push: 150, lumps: 2400, ragged: 0.12, rise: 130, hard: 0.7, cirrus: 1, fade: 60000 },
  ridge: { ...BASE, kind: 2, size: 40000, floor: 1000, ceiling: 2700, far: 45000, push: 200, lumps: 2600, hard: 0.35, soft: 70, density: 0.04, ragged: 0.9, cirrus: 0.5, fade: 70000, wind: [9, 5] },
  valley: { ...BASE, kind: 3, size: 24000, floor: -60, ceiling: 300, far: 26000, push: 75, lumps: 2100, crumbs: 400, bite: 0, hard: 0, density: 0.00048, soft: 150, crisp: 1, ragged: 1, step: 30, grow: 0.06, cirrus: 0.35, fade: 90000, wind: [1.5, -1], shafts: 1 },
  city: { ...BASE, kind: 4, size: 40000, floor: 850, ceiling: 2600, far: 50000, push: 170, lumps: 2900, hard: 0.35, density: 0.03, soft: 130, step: 18, grow: 0.014, ragged: 0.95, sun: 0.85, sky: 0.36, below: [0.12, 0.055, 0.022], fade: 45000, wind: [6, 3] },
};

const FIELD = /* glsl */ `
uniform sampler3D uShape, uDetail; uniform sampler2D uWeather, uCirrus;
uniform vec4 uMap;   // 1 / size, unused, crispness close by, soft edge
uniform vec4 uForm;  // 1 / lumps, push, 1 / crumbs, bite
uniform vec4 uBody;  // density, hardness, shortest step, growth
uniform vec4 uSlab;  // floor, ceiling, far, fade
uniform vec4 uExtra; // cirrus, shafts, pixel angle, share of the lumps that also shapes the base
uniform float uDetailLod, uBaseRise; uniform vec2 uTone;  // strength of sunlight and of sky light
uniform vec3 uBelow, uDrift; uniform sampler2D uGround; uniform vec4 uGroundAt; // sunlight on the land; corner and 1 / size, z = 0 when unknown

vec4 weather(vec2 p){ return textureLod(uWeather, (p - uDrift.xz + vec2(0., 8000.)) * uMap.x + .5, 0.); }
/** Metres inside the rough outline of the cloud, before any noise. */
float outline(vec3 p, vec4 w){ return min((p.y - w.x * 1000.) * -max(w.z, .6), p.y - w.y * 1000.); }
float gBite; // metres the crumbs took away at the last point looked at
/** Metres inside the finished cloud. The lumps push the outline in and out; the crumbs only bite into it. */
float inside(vec3 p, vec4 w, float e, float lod, float t){
  vec3 q = p - uDrift; vec2 n = textureLod(uShape, q * uForm.x, max(lod, 0.)).rg; float v = mix(n.r * 1.25, n.g * 1.55, uBody.y), up = p.y - w.y * 1000.; gBite = 0.;
  float d = e + uForm.y * mix(uExtra.w, 1., smoothstep(0., uBaseRise, up)) * (v * 2. - 1.25), whole = d;
  if (t < 14000. && d > 0. && d < uMap.w * 2.){
    float fl = lod + uDetailLod + 1.3 * smoothstep(1500., 5000., t), c = textureLod(uDetail, q * uForm.z + vec3(0., uTime * .0012, 0.), max(fl, 0.)).r, turn = smoothstep(60., 380., up); d -= uForm.w * mix(c, 1. - c, turn) * 1.7;
    if (t < 2600.){ float c2 = textureLod(uDetail, q * uForm.z * 4.3 + .37, max(fl + 2.1, 0.)).r; d -= uForm.w * .45 * mix(c2, 1. - c2, turn) * smoothstep(2600., 900., t); } gBite = whole - d; }
  return d; }
/** Close to the camera the edge is crisper, or it would look out of focus. */
float thick(float d, float t0){ float t = clamp(d / (uMap.w * mix(uMap.z, 1., smoothstep(150., 4000., t0))), 0., 1.); return t * (.35 + .65 * t); }
`;

const LIGHT = /* glsl */ `
/** Beams: follow the sunbeam through this point down to the land and see whether it arrives there, then thin it by gaps in the haze above. */
float shaftAt(vec3 p){
  vec2 q = p.xz - uSunDir.xz / max(uSunDir.y, .08) * (p.y - 4.); float gap = smoothstep(.3, .62, textureLod(uShape, vec3(q / 2300., .37), 1.).r * .6 + textureLod(uShape, vec3(q / 780., .71), 1.).r * .4);
  float lit = uGroundAt.z > 0. ? textureLod(uGround, (q - uGroundAt.xy) * uGroundAt.z, 1.).r : 1.; return lit * mix(.45, 1.5, gap); }
/** Cloud between a point and the sun: five growing steps nearby, then the shadow map of the whole field.
 * The steps skip the crumbs, so what they took away here has to be passed in, or every nook would count as deep inside. */
float towardsSun(vec3 p, vec4 w0, float lod, float bite){
  float sum = 0., at = 0., len = 38.;
  for (int i = 0; i < SUNSTEPS; i++){ vec3 q = p + uSunDir * (at + len * .5); vec4 w = weather(q.xz); float e = outline(q, w); if (e > -uForm.y) sum += thick(inside(q, w, e, lod + .4 + float(i) * .35, 1e6) - bite * exp(-(at + len * .5) / 150.), 1e6) * len; at += len; len *= 2.05; }
  return sum * uBody.x + 7. * smoothstep(120., -160., p.y - w0.w * 1000.); }

/** Everything between t0 and the limit along one ray. rgb = light, a = what shines through. dist: x = average depth, y = first contact. */
vec4 marchRay(vec3 ro, vec3 rd, float limit, float jitter, bool passThrough, out vec2 dist, out float stopped){
  float mu = dot(rd, uSunDir), T = 1.; vec3 L = vec3(0.); dist = vec2(0., 1e6); float wsum = 0.;
  vec3 amb = mix(uSkyColor, textureLod(uSkyLUT, vec2(.5, .98), 0.).rgb, .6);
  float t0 = 0., t1 = uSlab.z; stopped = limit;
  if (abs(rd.y) > 1e-5){ vec2 k = (uSlab.xy - ro.y) / rd.y; t0 = max(min(k.x, k.y), 0.); t1 = min(max(k.x, k.y), t1); } else if (ro.y < uSlab.x || ro.y > uSlab.y) t1 = -1.;
  float ph0 = mix(phaseHG(mu, -.22), phaseHG(mu, .78), .62), ph1 = mix(.0796, phaseHG(mu, .42), .8), ph2 = mix(.0796, phaseHG(mu, .2), .5);
  float t = t0, last = 0., was = -1., careful = -1.; bool skim = passThrough;
  float stepNow = max(uBody.z, t * uBody.w); t += stepNow * jitter;
  for (int i = 0; i < STEPS; i++){
    if (t > t1 || T < .012) break;
    if (t > limit){ if (skim && T > .995){ limit = 1e6; stopped = 1e6; skim = false; } else break; }
    vec3 p = ro + rd * t; vec4 w = weather(p.xz); float e = outline(p, w), least = max(uBody.z, t * uBody.w), wide = max(least, t * (uBody.w * 1.45 + t * 9e-7));
    float reach = uForm.y * 1.2; if (e < -reach){ last = t < careful ? least : max((-e - reach) * .85, wide); was = -reach * .5; t += last; continue; }
    float lod = log2(t * uExtra.z * uForm.x * float(NOISE) * 1.2);
    float d = inside(p, w, e, lod, t), dice = fract(jitter + float(i) * .61803399);
    if (d <= 0.){ was = d; last = t < careful ? least : max(-d * .5, wide) * (.6 + .5 * dice); t += last; continue; }
    // Came in with a long stride: go back to where the surface was crossed and walk in with short steps.
    if (last > least * 1.6 && t > careful){ careful = t; t -= last * d / (d - min(was, -1.)) + least * jitter; last = least; continue; }
    float rho = thick(d, t) * uBody.x, len = min(min(least, max(uBody.z, 20. + t * .003)), max(limit - t, 1.) + 1.);
    float bite = gBite, tau = towardsSun(p, w, lod, bite);
    // The deeper a crease lies inside the rough outline, the less sky it sees.
    float over = inside(p + vec3(0., 95., 0.), w, e - 95. * w.z, lod + .5, 1e6) - bite * .5, open = smoothstep(uForm.y * 1.1, -uForm.y * .5, e) / (1. + max(over, 0.) * .008), h = clamp((p.y - w.y * 1000.) / max((w.x - w.y) * 1000., 100.), 0., 1.);
    float shaft = uExtra.y > 0. ? shaftAt(p) : 1.;
    float edge = mix(1., 1. - .25 * exp(-tau * 2.2 - rho * 40.), clamp(.55 - .75 * mu, 0., 1.));
    vec3 S = uTone.x * (1. + .35 * max(-mu, 0.)) * uSunColor * shaft * (ph0 * exp(-tau) + 1.35 * ph1 * exp(-tau * .32) + 1.3 * ph2 * exp(-tau * .11)) * edge;
    S += uTone.y * amb * mix(.38, 1.05, h) * mix(.24, 1.2, open) + uBelow * exp(-max(p.y - w.y * 1000., 0.) / 260.) * mix(.55, 1., open);
    float a = 1. - exp(-rho * len); L += T * a * S; float w1 = T * a; dist.x += w1 * t; wsum += w1; if (dist.y > 9e5 && w1 > .004) dist.y = t; T *= 1. - a;
    last = len; t += len;
  }
  dist.x = wsum > 1e-4 ? dist.x / wsum : 1e6; if (T < .012) { T = 0.; }
  // Air in front of the cloud.
  if (wsum > 1e-4){ vec4 a = airlight(ro + rd * min(dist.x, 58000.)); L = L * a.a + a.rgb * (1. - T); L = mix(skyRadiance(rd) * (1. - T), L, exp(-2. * pow(dist.x / uSlab.w, 1.5))); }
  // Thin ice cloud behind everything else.
  if (uExtra.x > 0. && limit > 5e5 && rd.y > .012){
    float s = (8200. - ro.y) / rd.y; vec2 c = (ro.xz + rd.xz * s) / 52000.; float lod = max(log2(s * uExtra.z / 52000. * 1024. * 1.5), 0.);
    float k = textureLod(uCirrus, c + .13, lod).r * .75 + textureLod(uCirrus, c.yx * 2.3 + .4, lod + 1.2).r * .25; k = 1. - exp(-k * uExtra.x * .42 / sqrt(rd.y + .06)); k *= smoothstep(.012, .1, rd.y);
    vec3 S = uSunColor * (mix(phaseHG(mu, .1), phaseHG(mu, .72), .45) * 1.5 + .05) + uSkyColor * .55; L += T * k * S; T *= 1. - k;
  }
  return vec4(L, T);
}
`;

const MARCH = /* glsl */ `
layout(location = 1) out vec4 o1; uniform vec2 uJitter, uLow; uniform vec3 uFwd;
void main(){
  vec2 q = (floor(gl_FragCoord.xy) + .5 + uJitter) / uLow; float d = textureLod(uSceneDepth, q, 0.).r; vec3 rd = normalize(worldAt(q, 1.) - uCamPos);
  float far = d > .9999995 ? 1e6 : viewZ(d) / max(dot(rd, uFwd), .05); vec2 dist; float stopped;
  float j = fract(textureLod(uBlue, gl_FragCoord.xy / 64., 0.).r + uFrame * .61803399);
  o = marchRay(uCamPos, rd, far, j, far < 3000. && uBody.x > .001, dist, stopped); o1 = vec4(dist * .001, stopped * .001, 1.);
}`;

/** The view from the water, used by the ocean's reflections. */
const PANORAMA = /* glsl */ `
uniform vec3 uFrom;
void main(){ float a = (vUv.x - .5) * 6.2831853, s = vUv.y * 2. - 1., y = s * abs(s); if (y < -.01){ o = vec4(0., 0., 0., 1.); return; } y = max(y, .004); float c = sqrt(1. - y * y); vec2 d; float e; o = marchRay(uFrom, vec3(sin(a) * c, y, cos(a) * c), 1e6, .5, false, d, e); }`;

/**
 * Joins this frame's coarse picture with the last ones at full size. Every coarse sample is first cut off at whatever solid
 * thing stands in this very pixel, so outlines of aircraft and mountains stay as sharp as the scene itself.
 */
const JOIN = /* glsl */ `
layout(location = 1) out vec4 o1;
uniform sampler2D uNew, uNewD, uOld, uOldD; uniform mat4 uPrev; uniform vec2 uJitter, uLow; uniform vec3 uFwd; uniform float uKeep;
vec4 cubic(sampler2D s, vec2 uv){ // five-tap Catmull-Rom keeps the history sharp
  vec2 p = uv * uResolution, c = floor(p - .5) + .5, f = p - c, w0 = f * (-.5 + f * (1. - .5 * f)), w1 = 1. + f * f * (-2.5 + 1.5 * f), w2 = f * (.5 + f * (2. - 1.5 * f)), w3 = f * f * (-.5 + .5 * f), w12 = w1 + w2;
  vec2 a = (c - 1.) / uResolution, b = (c + w2 / w12) / uResolution, d = (c + 2.) / uResolution;
  vec4 r = textureLod(s, vec2(b.x, a.y), 0.) * w12.x * w0.y + textureLod(s, vec2(a.x, b.y), 0.) * w0.x * w12.y + textureLod(s, b, 0.) * w12.x * w12.y + textureLod(s, vec2(d.x, b.y), 0.) * w3.x * w12.y + textureLod(s, vec2(b.x, d.y), 0.) * w12.x * w3.y;
  return r / (w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y); }
void main(){
  float raw = textureLod(uSceneDepth, vUv, 0.).r; vec3 rd = normalize(worldAt(vUv, 1.) - uCamPos); float solid = raw > .9999995 ? 1e3 : viewZ(raw) / max(dot(rd, uFwd), .05) * .001;
  vec2 at = vUv * uLow - .5 - uJitter; ivec2 c = ivec2(round(at)), top = ivec2(uLow) - 1;
  vec4 sum = vec4(0.), m1 = vec4(0.), m2 = vec4(0.), ds = vec4(0.); float ws = 0., wm = 0.;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++){
    ivec2 i = clamp(c + ivec2(x, y), ivec2(0), top); vec4 v = texelFetch(uNew, i, 0), d = texelFetch(uNewD, i, 0); vec2 g = vec2(c + ivec2(x, y)) - at; float same = exp(-7. * abs(log2(max(d.z, 1e-3) / max(solid, 1e-3))));
    // This sample looked further than the pixel can see: keep only the cloud in front.
    if (d.z > solid * 1.03){ float f = clamp((solid - d.y) / (max(d.x - d.y, 0.) * 2. + .03), 0., 1.), T = f <= 0. ? 1. : pow(max(v.a, 1e-4), f); v = vec4(v.rgb * (1. - T) / max(1. - v.a, 1e-4), T); same = max(same, .15); }
    float k = same + 1e-3, w = exp(-dot(g, g) * 2.2) * k; sum += v * w; ds += d * w; ws += w; m1 += v * k; m2 += v * v * k; wm += k; }
  vec4 now = sum / ws, dn = ds / ws; m1 /= wm; vec4 dev = sqrt(max(m2 / wm - m1 * m1, 0.));
  vec3 wp = uCamPos + rd * min(dn.x, 100.) * 1000.; vec4 pc = uPrev * vec4(wp, 1.); vec2 pu = pc.xy / pc.w * .5 + .5;
  vec4 old = cubic(uOld, pu), od = textureLod(uOldD, pu, 0.); old = clamp(old, min(m1 - dev * 1.35, now), max(m1 + dev * 1.35, now));
  vec2 g0 = vec2(c) - at; float a = max(1. / (uKeep + 1.), mix(.02, .16, exp(-dot(g0, g0) * 3.2))); a = max(a, min(length((pu - vUv) * uResolution) * .004, .08));
  if (any(lessThan(pu, vec2(0.))) || any(greaterThan(pu, vec2(1.))) || pc.w < 0. || uKeep < .5) a = 1.;
  vec4 r = mix(old, now, a); o = vec4(max(r.rgb, 0.), clamp(r.a, 0., 1.)); o1 = mix(od, dn, a);
}`;

/** Where a solid outline crosses the picture, cloud and no cloud meet in a staircase. This turns it into a short ramp. */
const EDGES = /* glsl */ `
uniform sampler2D uNew;
float z(vec2 q){ return viewZ(textureLod(uSceneDepth, q, 0.).r); }
void main(){
  vec2 e = 1. / uResolution; float c = z(vUv), l = z(vUv - vec2(e.x, 0.)), r = z(vUv + vec2(e.x, 0.)), d = z(vUv - vec2(0., e.y)), u = z(vUv + vec2(0., e.y)); o = textureLod(uNew, vUv, 0.);
  // Only the pixels just inside the outline: outside it the sky behind the cloud would shine through as a bright line.
  if (max(max(l, r), max(d, u)) < 1.2 * c) return;
  vec4 s = vec4(0.); for (int i = 0; i < 4; i++) s += textureLod(uNew, vUv + (vec2(i & 1, i >> 1) - .5) * e, 0.); o = s * .25; }`;

/** Sunlight left after the clouds, 0..1, for shaders on the ground. Spread `cloudShadow.uniforms` into the material and paste `cloudShadow.glsl`. */
export const cloudShadow = {
  uniforms: { uCloudMap: { value: noClouds as THREE.Texture }, uCloudMapInfo: { value: new THREE.Vector4(1 / 48000, 0, 0, 0) } },
  glsl: /* glsl */ `
uniform sampler2D uCloudMap; uniform vec4 uCloudMapInfo; // 1 / size, drift, strength
float cloudShadow(vec3 wp, vec3 toSun){ if (uCloudMapInfo.w <= 0.) return 1.; vec2 p = wp.xz + toSun.xz / max(toSun.y, .05) * max(1500. - wp.y, 0.); vec4 w = textureLod(uCloudMap, (p - uCloudMapInfo.yz + vec2(0., 8000.)) * uCloudMapInfo.x + .5, 0.); return 1. - uCloudMapInfo.w * smoothstep(-.05, .25, w.x - w.y); }`,
};

const halton = (i: number, b: number): number => { let f = 1, r = 0; while (i > 0) { f /= b; r += f * (i % b); i = Math.floor(i / b); } return r; };

class Clouds implements Volume {
  readonly name = 'clouds';
  readonly zones = ['sea', 'ridge', 'valley', 'city', 'high'] as const;
  private readonly u: Record<string, THREE.IUniform>;
  private march: Pass | null = null; private pano: Pass | null = null; private readonly join: Pass; private readonly edges: Pass; private shown: THREE.WebGLRenderTarget | null = null;
  private noise: { shape: THREE.WebGL3DRenderTarget; detail: THREE.WebGL3DRenderTarget } | null = null;
  private map: WeatherMap | null = null;
  private low: THREE.WebGLRenderTarget | null = null; private full: THREE.WebGLRenderTarget[] = [];
  private readonly env = hdrTarget(256, 128, { wrapS: THREE.RepeatWrapping });
  private readonly prev = new THREE.Matrix4(); private readonly prevCam = new THREE.Vector3();
  private landMaps: ((zone: 'valley') => { cover: THREE.Texture[] }) | null = null; private landRect = { x: 0, z: 0, w: 1 };
  private key = ''; private envKey = ''; private tier = -1; private kept = 0; private lastTime = 0; private flip = 0;

  constructor(engine: Engine) {
    this.u = {
      ...engine.shared, uShape: { value: null }, uDetail: { value: null }, uWeather: { value: null }, uCirrus: { value: null }, uMap: { value: new THREE.Vector4() }, uForm: { value: new THREE.Vector4() }, uBody: { value: new THREE.Vector4() }, uSlab: { value: new THREE.Vector4() }, uExtra: { value: new THREE.Vector4() },
      uBelow: { value: new THREE.Vector3() }, uTone: { value: new THREE.Vector2(1, 1) }, uDetailLod: { value: 0 }, uBaseRise: { value: 420 }, uDrift: { value: new THREE.Vector3() }, uJitter: { value: new THREE.Vector2() }, uLow: { value: new THREE.Vector2() }, uFwd: { value: new THREE.Vector3() }, uFrom: { value: new THREE.Vector3() }, uGround: { value: noClouds }, uGroundAt: { value: new THREE.Vector4() },
      uNew: { value: null }, uNewD: { value: null }, uOld: { value: null }, uOldD: { value: null }, uPrev: { value: this.prev }, uKeep: { value: 0 },
    };
    this.join = new Pass(COMMON + JOIN, this.u); this.edges = new Pass(COMMON + EDGES, this.u);
  }

  async init(f: Frame): Promise<void> {
    const n = f.quality.tier === 0 ? 64 : 128; this.noise = cloudNoise(f.renderer, n); this.map = new WeatherMap(f.renderer);
    this.u.uShape!.value = this.noise.shape.texture; this.u.uDetail!.value = this.noise.detail.texture; this.u.uWeather!.value = this.map.map.texture; this.u.uCirrus!.value = this.map.cirrus.texture;
    this.build(f);
    // The valley's mist is lit by the same sun map as its ground. Without the terrain it is lit evenly.
    try { const l = await import('./_landfield'); this.landMaps = l.land; this.landRect = l.FAR; } catch { this.landMaps = null; }
  }

  private build(f: Frame): void {
    this.tier = f.quality.tier; this.march?.dispose(); this.pano?.dispose(); const d = (steps: number, sun: number): THREE.ShaderMaterialParameters => ({ defines: { STEPS: steps, SUNSTEPS: sun, NOISE: `${this.noise!.shape.width}.` } });
    this.march = new Pass(COMMON + FIELD + LIGHT + MARCH, this.u, d(Math.round(f.quality.cloudSteps * 1.6), [4, 5, 5][this.tier]!)); this.pano = new Pass(COMMON + FIELD + LIGHT + PANORAMA, this.u, d(40, 3)); this.key = '';
  }

  private resize(f: Frame): void {
    const k = f.quality.tier === 2 ? Math.max(f.quality.cloudScale, 0.64) : f.quality.cloudScale, w = Math.round(f.width * k), h = Math.round(f.height * k);
    if (this.low?.width === w && this.low.height === h && this.full[0]?.width === f.width) return;
    this.low?.dispose(); this.shown?.dispose(); for (const t of this.full) t.dispose(); this.shown = hdrTarget(f.width, f.height);
    this.low = hdrTarget(w, h, { count: 2, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter }); this.full = [0, 1].map(() => hdrTarget(f.width, f.height, { count: 2 }));
    (this.u.uLow!.value as THREE.Vector2).set(w, h); this.kept = 0;
  }

  render(f: Frame): THREE.Texture {
    const r = f.renderer, m = MOODS[f.zone]!, u = this.u; if (this.tier !== f.quality.tier) this.build(f); this.resize(f);
    const s = f.light.sunDir, key = `${f.zone} ${s.x.toFixed(4)} ${s.y.toFixed(4)}`;
    if (this.key !== key) {
      this.key = key; this.envKey = ''; this.kept = 0; this.map!.bake(r, m.kind, m.size, s);
      const far = [1.9, 1.2, 1][this.tier]!; // fewer steps have to reach as far
      (u.uForm!.value as THREE.Vector4).set(1 / m.lumps, m.push, 1 / m.crumbs, m.bite); (u.uBody!.value as THREE.Vector4).set(m.density, m.hard, m.step * far, m.grow * far); (u.uSlab!.value as THREE.Vector4).set(m.floor, m.ceiling, m.far, m.fade); (u.uBelow!.value as THREE.Vector3).fromArray(m.below);
      cloudShadow.uniforms.uCloudMap.value = this.map!.map.texture;
    }
    const drift = (u.uDrift!.value as THREE.Vector3).set(m.wind[0] * f.time, 0, m.wind[1] * f.time); (u.uMap!.value as THREE.Vector4).set(1 / m.size, 0, m.crisp, m.soft);
    cloudShadow.uniforms.uCloudMapInfo.value.set(1 / m.size, drift.x, drift.z, f.zone === 'ridge' ? 0.7 : 0);
    const angle = (2 * Math.tan((f.camera.fov * Math.PI) / 360)) / f.height; (u.uExtra!.value as THREE.Vector4).set(m.cirrus, m.shafts, angle, m.ragged); (u.uTone!.value as THREE.Vector2).set(m.sun, m.sky); u.uDetailLod!.value = Math.log2((m.lumps / m.crumbs) * 0.5); u.uBaseRise!.value = m.rise; f.camera.getWorldDirection(u.uFwd!.value as THREE.Vector3);
    const at = u.uGroundAt!.value as THREE.Vector4; at.z = 0;
    if (f.zone === 'valley' && this.landMaps) try { u.uGround!.value = this.landMaps('valley').cover[0]!; at.set(this.landRect.x, this.landRect.z, 1 / this.landRect.w, 0); } catch { /* the terrain is not there yet */ }
    // After a jump the old picture is worthless; start again and settle within a few frames.
    if (this.prevCam.distanceTo(f.camera.position) > 250 || Math.abs(f.time - this.lastTime) > 0.5) this.kept = 0;
    const i = f.index % 16; (u.uJitter!.value as THREE.Vector2).set(halton(i + 1, 2) - 0.5, halton(i + 1, 3) - 0.5); u.uKeep!.value = this.kept;
    this.march!.render(r, this.low);
    const out = this.full[this.flip]!, old = this.full[1 - this.flip]!; this.flip = 1 - this.flip;
    u.uNew!.value = this.low!.textures[0]; u.uNewD!.value = this.low!.textures[1]; u.uOld!.value = old.textures[0]; u.uOldD!.value = old.textures[1];
    this.join.render(r, out);
    this.prev.copy(f.shared.uViewProj.value); this.prevCam.copy(f.camera.position); this.lastTime = f.time; this.kept = Math.min(this.kept + 1, 60);
    if (f.zone === 'sea' || f.zone === 'city') this.reflectable(f);
    u.uNew!.value = out.textures[0]; this.edges.render(r, this.shown); return this.shown!.texture;
  }

  private reflectable(f: Frame): void {
    const c = f.camera.position, k = `${this.key} ${Math.round(c.x / 400)} ${Math.round(c.z / 400)} ${Math.round(f.time / 4)}`; if (k === this.envKey) return; this.envKey = k;
    (this.u.uFrom!.value as THREE.Vector3).set(c.x, 5, c.z); const e = this.u.uExtra!.value as THREE.Vector4, was = e.z; e.z = 6.28 / 256; this.pano!.render(f.renderer, this.env); e.z = was; cloudEnv.value = this.env.texture;
  }

  dispose(): void { cloudEnv.value = noClouds; this.noise?.shape.dispose(); this.noise?.detail.dispose(); this.map?.dispose(); this.low?.dispose(); for (const t of this.full) t.dispose(); this.env.dispose(); this.march?.dispose(); this.pano?.dispose(); this.join.dispose(); this.edges.dispose(); this.shown?.dispose(); }
}

export function create(engine: Engine): Volume { return new Clouds(engine); }
