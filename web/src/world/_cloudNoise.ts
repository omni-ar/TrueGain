import * as THREE from 'three';
import { Pass } from '../engine/pass';
import { renderLayer } from './_cloudPass';

const NOISE3 = /* glsl */ `
uniform float uSlice;
uvec3 pcg3(uvec3 v){ v = v * 1664525u + 1013904223u; v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; v ^= v >> 16u; v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; return v; }
vec3 rnd3(ivec3 c, int n){ return vec3(pcg3(uvec3((c + n * 4) % n) + uint(n * 131)) >> 8u) / 16777216.; }
float grad(vec3 p, int n){
  p *= float(n); vec3 b = floor(p), f = p - b; ivec3 i = ivec3(b); vec3 u = f * f * f * (f * (f * 6. - 15.) + 10.); float s = 0.;
  for (int k = 0; k < 8; k++){ ivec3 c = ivec3(k & 1, (k >> 1) & 1, k >> 2); vec3 w = mix(1. - u, u, vec3(c)); s += w.x * w.y * w.z * dot(normalize(rnd3(i + c, n) - .5), f - vec3(c)); }
  return s; }
/** High and flat-topped in the middle of a cell, low at its walls: round heads with sharp creases between them. */
float lump(vec3 p, int n){
  p *= float(n); vec3 b = floor(p), f = p - b; ivec3 i = ivec3(b); float d = 9.;
  for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++){ ivec3 c = ivec3(x, y, z); vec3 r = vec3(c) + rnd3(i + c, n) - f; d = min(d, dot(r, r)); }
  return .1 + .72 * max(1. - 1.6 * d, 0.); }
float remap(float v, float a, float b, float c, float d){ return c + (v - a) / (b - a) * (d - c); }
`;

const SHAPE = /* glsl */ `${NOISE3}
void main(){
  vec3 p = vec3(vUv, uSlice);
  float pe = 0., a = .5; int n = 4; for (int i = 0; i < 4; i++){ pe += a * grad(p, n); n *= 2; a *= .55; } pe = clamp(pe * 1.05 + .5, 0., 1.);
  float l0 = lump(p, 4), l1 = lump(p, 9), l2 = lump(p, 18), l3 = lump(p, 36);
  float big = l0 * .58 + l1 * .28 + l2 * .14, base = clamp(remap(pe, 0., 1., big * .92, 1.), 0., 1.);
  float fine = l1 * .5 + l2 * .32 + l3 * .18; float s = clamp(remap(base, fine * .62 - .12, 1., 0., 1.), 0., 1.);
  // r: big lumps joined by soft noise. g: the lumps alone, sharper, for solid cauliflower heads.
  o = vec4(s, clamp(l0 * .48 + l1 * .3 + l2 * .15 + l3 * .07, 0., 1.), 0., 1.); }`;

const DETAIL = /* glsl */ `${NOISE3} void main(){ vec3 p = vec3(vUv, uSlice); float a = lump(p, 5), b = lump(p, 11), c = lump(p, 23); o = vec4(clamp(a * .55 + b * .3 + c * .17, 0., 1.), 0., 0., 1.); }`;

/** Two tiling blocks of noise, drawn slice by slice. */
export function cloudNoise(r: THREE.WebGLRenderer, size: number): { shape: THREE.WebGL3DRenderTarget; detail: THREE.WebGL3DRenderTarget } {
  const block = (n: number, code: string, format: THREE.PixelFormat): THREE.WebGL3DRenderTarget => {
    const t = new THREE.WebGL3DRenderTarget(n, n, n, { format, type: THREE.UnsignedByteType, depthBuffer: false, generateMipmaps: true, mipmapsAutoUpdate: false, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping });
    t.texture.wrapR = THREE.RepeatWrapping;
    const p = new Pass(code, { uSlice: { value: 0 } });
    for (let i = 0; i < n; i++) { p.material.uniforms.uSlice!.value = (i + 0.5) / n; t.texture.mipmapsAutoUpdate = i === n - 1; renderLayer(r, p, t, i); }
    p.dispose(); return t;
  };
  return { shape: block(size, SHAPE, THREE.RGFormat), detail: block(size >> 1, DETAIL, THREE.RedFormat) };
}

const NOISE2 = /* glsl */ `
uvec2 pcg2(uvec2 v){ v = v * 1664525u + 1013904223u; v.x += v.y * 1664525u; v.y += v.x * 1664525u; v ^= v >> 16u; v.x += v.y * 1664525u; v.y += v.x * 1664525u; v ^= v >> 16u; return v; }
vec2 rnd2(ivec2 c, int n, int s){ return vec2(pcg2(uvec2((c + n * 4) % n) + uint(n * 71 + s * 1009)) >> 8u) / 16777216.; }
float gn(vec2 p, int n, int s){ p *= float(n); vec2 b = floor(p), f = p - b; ivec2 i = ivec2(b); vec2 u = f * f * f * (f * (f * 6. - 15.) + 10.); float r = 0.;
  for (int k = 0; k < 4; k++){ ivec2 c = ivec2(k & 1, k >> 1); vec2 w = mix(1. - u, u, vec2(c)); float a = rnd2(i + c, n, s).x * 6.2831853; r += w.x * w.y * dot(vec2(cos(a), sin(a)), f - vec2(c)); } return r * 1.5; }
float fbm(vec2 p, int n, int s){ return gn(p, n, s) * .55 + gn(p, n * 2, s) * .28 + gn(p, n * 4, s) * .14 + gn(p, n * 8, s) * .07; }
float smax(float a, float b, float k){ float h = max(k - abs(a - b), 0.) / k; return max(a, b) + h * h * k * .25; }
`;

/**
 * Where the cloud is, seen from above, for one zone: height of its top and of its base in kilometres.
 * Where the top is below the base there is no cloud, and the difference grows with distance, so a ray can take long steps there.
 */
const WEATHER = /* glsl */ `${NOISE2}
uniform int uKind; uniform float uSize; uniform vec2 uCentre;
/** Heaps of cloud: one mound per cell with its own width and height. */
float mounds(vec2 p, int n, int s, float chance, vec2 radius, vec2 tall, float power, float steep){
  vec2 q = p * float(n), b = floor(q); ivec2 i = ivec2(b); float cell = uSize / float(n), r = -1200.;
  for (int y = -2; y <= 2; y++) for (int x = -2; x <= 2; x++){
    ivec2 c = i + ivec2(x, y); vec2 a = rnd2(c, n, s), h = rnd2(c, n, s + 1); vec2 at = b + vec2(x, y) + .15 + .7 * a; vec2 dv = (q - at) * cell; float ang = h.x * 6.28; dv = mat2(cos(ang), sin(ang), -sin(ang), cos(ang)) * dv; dv.x *= .72;
    float big = pow(h.y, power), R = mix(radius.x, radius.y, big), H = mix(tall.x, tall.y, big), d = length(dv) / R, k = 1. - d;
    float v = k > 0. ? H * mix(k * (2. - k), k * (3. - 3. * k + k * k), steep) : max(k * R * .8, -1200.); if (rnd2(c, n, s + 2).x > chance) v = -1200.; r = smax(r, v, 160.); }
  return r; }
void main(){
  vec2 p = vUv, w = (vUv - .5) * uSize + uCentre, q = p + vec2(gn(p, 9, 3), gn(p, 9, 4)) * .012 + vec2(gn(p, 31, 5), gn(p, 31, 6)) * .0025; float top = 0., base = 0.;
  float lane = smoothstep(450., 2300., abs(w.x + 260. * gn(p, 13, 9)));
  // Heaps grow on heaps: wide mounds carry smaller ones, and those carry smaller ones again.
  if (uKind == 0){          // high: an unbroken sea of cloud with towers standing in it
    float swell = 230. * fbm(p, 5, 1) + 170. * gn(q, 17, 2), big = mounds(q, 8, 11, .6, vec2(1300., 3400.), vec2(300., 1900.), 1.6, .3), mid = mounds(q, 23, 21, .8, vec2(600., 1300.), vec2(160., 820.), 1.5, .5), small = mounds(q, 57, 25, .85, vec2(280., 560.), vec2(80., 330.), 1.2, 0.);
    float heap = max(big, 0.) * lane + max(mid, 0.) * (.18 + .82 * smoothstep(0., 700., big)) * mix(.4, 1., lane) + max(small, 0.) * (.35 + .65 * smoothstep(0., 500., max(big, mid)));
    top = 2350. + swell * mix(.55, 1., lane) + heap; base = 300.;
  } else if (uKind == 1){   // sea: a few sunrise cumulus far off, flat below and heaped above
    float herd = gn(p, 5, 8), big = mounds(q, 13, 31, .22 + .8 * herd, vec2(700., 1700.), vec2(260., 900.), 1.6, .6), mid = mounds(q, 43, 41, .42 + .9 * herd, vec2(320., 620.), vec2(130., 380.), 1.3, .6), small = mounds(q, 97, 45, .8, vec2(190., 340.), vec2(60., 200.), 1.2, 0.);
    float body = max(big, mid - 40.); base = 700. + 50. * gn(p, 7, 2) + 25. * gn(q, 61, 3);
    top = base + body + smoothstep(0., 200., body) * (max(mid, 0.) * .8 * step(mid, big) + max(small, 0.)) - 2200. * (1. - smoothstep(3500., 9000., abs(w.x)));
  } else if (uKind == 2){   // ridge: torn banks around the peaks
    float f = fbm(q, 11, 52), body = mounds(q, 17, 51, .46 + .5 * gn(p, 5, 7), vec2(600., 1700.), vec2(160., 620.), 1.2, .6) + 200. * f, small = mounds(q, 53, 55, .8, vec2(260., 520.), vec2(80., 260.), 1.2, 0.);
    base = 1500. + 190. * gn(p, 9, 53) - 160. * f; top = base + body + max(small, 0.) * smoothstep(0., 250., body) - 900. * (1. - smoothstep(250., 1500., abs(w.x)));
  } else if (uKind == 3){   // valley: broken pools of mist on the floor, thinnest over the runway
    float pool = fbm(q, 15, 61) + .55 * gn(q, 41, 62) - .16 - .22 * smoothstep(500., 120., abs(w.x)) * smoothstep(-3600., -2700., w.y);
    base = -300.; top = 20. + 420. * pool;
  } else {                  // city: a heavy layer with a few tears in it
    float f = fbm(q, 7, 71), g = gn(q, 23, 72), r = 1. - abs(gn(q + .1, 15, 73)) * 2.; float thick = 520. + 640. * f + 260. * g + 150. * r;
    base = 1210. - 170. * f - 120. * r + 90. * g; top = base + thick;
  }
  o = vec4(top, base, 0., 0.) * .001; }`;

/** Adds how steep the top is, and up to which height far-off cloud keeps the sun away. */
const FINISH = /* glsl */ `
uniform sampler2D uMapIn; uniform float uSize; uniform vec3 uSunTo;
void main(){
  vec4 c = textureLod(uMapIn, vUv, 0.); float e = 2.5 / 1024., m = uSize * .001 * e * 2.;
  vec2 g = vec2(textureLod(uMapIn, vUv + vec2(e, 0.), 0.).x - textureLod(uMapIn, vUv - vec2(e, 0.), 0.).x, textureLod(uMapIn, vUv + vec2(0., e), 0.).x - textureLod(uMapIn, vUv - vec2(0., e), 0.).x) / m;
  float flatL = max(length(uSunTo.xz), 1e-3), rise = max(uSunTo.y, .01) / flatL; vec2 dir = uSunTo.xz / flatL; float s = .5, high = -9.;
  for (int i = 0; i < 72; i++){ vec4 t = textureLod(uMapIn, vUv + dir * s * 1000. / uSize, 0.); if (t.x > t.y) high = max(high, t.x - s * rise); s *= 1.063; if (s * rise > 5.) break; }
  o = vec4(c.xy, 1. / sqrt(1. + dot(g, g)), high); }`;

/** Thin ice cloud far above, drawn out by the wind. r: thickness */
const CIRRUS = /* glsl */ `${NOISE2}
float gna(vec2 p, ivec2 n, int s){ p *= vec2(n); vec2 b = floor(p), f = p - b; ivec2 i = ivec2(b); vec2 u = f * f * f * (f * (f * 6. - 15.) + 10.); float r = 0.;
  for (int k = 0; k < 4; k++){ ivec2 c = ivec2(k & 1, k >> 1); vec2 w = mix(1. - u, u, vec2(c)); ivec2 q = (i + c + n * 4) % n; float a = vec2(pcg2(uvec2(q) + uint(s * 1009 + n.y)) >> 8u).x / 16777216. * 6.2831853; r += w.x * w.y * dot(vec2(cos(a), sin(a)), f - vec2(c)); } return r * 1.5; }
void main(){
  // Fibres: noise with many cells across and few along, laid over a gently bent sheet.
  vec2 w = vec2(gn(vUv, 2, 1), gn(vUv, 3, 2)), p = vUv + vec2(.02 * w.x, .05 * w.y + .02 * gn(vUv, 7, 5));
  float f = gna(p, ivec2(3, 17), 1) * .5 + gna(p + w * .01, ivec2(6, 43), 2) * .3 + gna(p + w * .012, ivec2(11, 97), 3) * .2 + gna(p + w * .012, ivec2(24, 211), 4) * .13;
  float cover = smoothstep(-.12, .42, fbm(vUv + w * .04, 3, 7) + .25 * gn(p, 9, 8)), grain = .5 + .5 * fbm(p, 23, 12);
  o = vec4(clamp(cover * (.18 + smoothstep(-.12, .5, f) * 1.05) * mix(.75, 1.15, grain), 0., 1.), 0., 0., 1.); }`;

export class WeatherMap {
  readonly map: THREE.WebGLRenderTarget;
  readonly cirrus: THREE.WebGLRenderTarget;
  private readonly raw: THREE.WebGLRenderTarget;
  private readonly draw = new Pass(WEATHER, { uKind: { value: 0 }, uSize: { value: 48000 }, uCentre: { value: new THREE.Vector2(0, -8000) } });
  private readonly finish: Pass;

  constructor(r: THREE.WebGLRenderer) {
    const o = { type: THREE.HalfFloatType, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, depthBuffer: false } as const;
    this.raw = new THREE.WebGLRenderTarget(1024, 1024, o); this.map = new THREE.WebGLRenderTarget(1024, 1024, o);
    this.cirrus = new THREE.WebGLRenderTarget(1024, 1024, { format: THREE.RedFormat, type: THREE.UnsignedByteType, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, depthBuffer: false, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, anisotropy: 4 });
    this.finish = new Pass(FINISH, { uMapIn: { value: this.raw.texture }, uSize: { value: 48000 }, uSunTo: { value: new THREE.Vector3() } });
    const p = new Pass(CIRRUS, {}); p.render(r, this.cirrus); p.dispose();
  }

  bake(r: THREE.WebGLRenderer, kind: number, size: number, sun: THREE.Vector3): void {
    this.draw.material.uniforms.uKind!.value = kind; this.draw.material.uniforms.uSize!.value = this.finish.material.uniforms.uSize!.value = size;
    (this.finish.material.uniforms.uSunTo!.value as THREE.Vector3).copy(sun); this.draw.render(r, this.raw); this.finish.render(r, this.map);
  }

  dispose(): void { this.map.dispose(); this.raw.dispose(); this.cirrus.dispose(); this.draw.dispose(); this.finish.dispose(); }
}
