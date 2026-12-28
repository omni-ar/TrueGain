import * as THREE from 'three';
import { Pass } from '../engine/pass';

/**
 * Close-up surface textures that repeat without a seam. Each layer holds slope in rg, height in b and tone in a.
 * 0 rock, 1 scree, 2 snow, 3 meadow, 4 tree tops from above, 5 four soft noises (no slope).
 */
export const ROCK = 0, SCREE = 1, SNOW = 2, MEADOW = 3, CANOPY = 4, SOFT = 5;
const SIZE = 1024, LAYERS = 6;

const TILE = /* glsl */ `
uvec2 pcg2(uvec2 v){ v = v * 1664525u + 1013904223u; v.x += v.y * 1664525u; v.y += v.x * 1664525u; v ^= v >> 16u; v.x += v.y * 1664525u; v.y += v.x * 1664525u; v ^= v >> 16u; return v; }
vec2 rnd(ivec2 c, int per, int seed){ c = ((c % per) + per) % per; return vec2(pcg2(uvec2(c + ivec2(seed * 71, seed * 113 + 7))) >> 8u) / 16777216.; }
vec2 gv(ivec2 c, int per, int seed){ float a = rnd(c, per, seed).x * 6.2831853; return vec2(cos(a), sin(a)); }
float tn(vec2 uv, int per, int seed){ vec2 p = uv * float(per), b = floor(p), f = p - b; ivec2 i = ivec2(b); vec2 u = f * f * f * (f * (f * 6. - 15.) + 10.);
  return 1.5 * mix(mix(dot(gv(i, per, seed), f), dot(gv(i + ivec2(1, 0), per, seed), f - vec2(1., 0.)), u.x), mix(dot(gv(i + ivec2(0, 1), per, seed), f - vec2(0., 1.)), dot(gv(i + ivec2(1, 1), per, seed), f - vec2(1., 1.)), u.x), u.y); }
float tf(vec2 uv, int per, int oct, int seed, float gain){ float s = 0., a = .5; for (int i = 0; i < 7; i++){ if (i >= oct) break; s += a * tn(uv, per, seed + i); per *= 2; a *= gain; } return s; }
float tr(vec2 uv, int per, int oct, int seed, float gain){ float s = 0., a = .5, w = 1.; for (int i = 0; i < 7; i++){ if (i >= oct) break; float v = 1. - abs(tn(uv, per, seed + i)) * 1.6; v = max(v, 0.); v *= v; s += a * v * w; w = clamp(v * 1.5, 0., 1.); per *= 2; a *= gain; } return s; }
/** nearest distance, second nearest, and a random value of the nearest cell */
vec3 tw(vec2 uv, int per, int seed){ vec2 p = uv * float(per), b = floor(p), f = p - b; ivec2 i = ivec2(b); float a = 9., c = 9., id = 0.;
  for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++){ ivec2 o = ivec2(x, y); vec2 r = rnd(i + o, per, seed), d = vec2(o) + .1 + .8 * r - f; float l = dot(d, d); if (l < a){ c = a; a = l; id = rnd(i + o, per, seed + 31).x; } else c = min(c, l); } return vec3(sqrt(a), sqrt(c), id); }
`;

const HEIGHTS = /* glsl */ `
vec2 surf(vec2 uv, int layer){ vec2 res = vec2(0.);
  if (layer == 0){ // fractured rock: blocks cut by cracks, with finer chipping on top
    vec2 q = uv + .02 * vec2(tf(uv, 6, 4, 1, .5), tf(uv, 6, 4, 9, .5)); float h = 0.;
    vec3 a = tw(q, 7, 3), b = tw(q + .3, 17, 5), c = tw(q + .1, 43, 8);
    h += .55 * a.z + .28 * b.z + .13 * c.z; h -= .32 * smoothstep(.12, .0, a.y - a.x) + .18 * smoothstep(.14, .0, b.y - b.x) + .1 * smoothstep(.18, 0., c.y - c.x);
    h += .55 * tr(q, 5, 7, 20, .52) + .22 * tf(q, 40, 4, 40, .55);
    res = vec2(h * .55 + .1, .5 + .35 * tf(uv, 9, 5, 60, .6) + .3 * (a.z - .5) * .6 + .25 * (b.z - .5)); }
  else if (layer == 1){ // loose stones of several sizes
    float h = 0., t = 0.; vec3 a = tw(uv, 26, 2), b = tw(uv + .37, 61, 4), c = tw(uv + .11, 130, 6);
    float ha = max(0., .62 - a.x) * step(.55, a.z), hb = max(0., .6 - b.x) * step(.3, b.z) * .55, hc = max(0., .6 - c.x) * .3; h = max(max(ha, hb), hc); t = h == ha ? a.z : h == hb ? b.z : c.z;
    res = vec2(h * .9 + .25 * tf(uv, 7, 4, 12, .5) + .2, .5 + .5 * (t - .5) + .25 * tf(uv, 11, 5, 30, .6)); }
  else if (layer == 2){ // wind-carved snow
    vec2 q = uv + .05 * vec2(tn(uv, 4, 1), tn(uv, 4, 2)); vec2 s = vec2(q.x * 1., q.y);
    float r = 0.; for (int i = 0; i < 4; i++){ int per = 5 << i; r += (.5 / float(1 << i)) * (1. - abs(tn(vec2(s.x, s.y * 3.), per, 40 + i) * 1.7)); }
    res = vec2(.35 * r + .35 * tf(uv, 6, 4, 5, .45) + .3, .5 + .3 * tf(uv, 8, 6, 15, .65)); }
  else if (layer == 3){ // meadow: tussocks and worn patches
    vec3 a = tw(uv, 70, 3), b = tw(uv + .2, 150, 7); float g = tf(uv, 6, 7, 5, .62);
    res = vec2(.35 + .3 * (1. - a.x) * a.z + .18 * (1. - b.x) + .3 * g, .5 + .55 * g + .25 * (a.z - .5)); }
  else if (layer == 4){ // crowns seen from above
    float h = 0., t = .5; for (int k = 0; k < 2; k++){ vec3 c = tw(uv + float(k) * .37, k == 0 ? 22 : 31, 2 + k); float v = sqrt(max(0., 1. - c.x * c.x * 1.9)) * (.55 + .45 * c.z); if (v > h){ h = v; t = c.z; } }
    res = vec2(h * .8 + .08 * tf(uv, 60, 4, 9, .6) + .05, .5 + .7 * (t - .5) + .2 * tf(uv, 5, 4, 77, .5)); }
  return res; }
`;

let cached: THREE.WebGLArrayRenderTarget | null = null;

export function detail(r: THREE.WebGLRenderer): THREE.Texture {
  if (cached) return cached.texture;
  const back = r.getRenderTarget();
  const t = cached = new THREE.WebGLArrayRenderTarget(SIZE, SIZE, LAYERS, { format: THREE.RGBAFormat, type: THREE.UnsignedByteType, depthBuffer: false, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter });
  t.texture.wrapS = t.texture.wrapT = THREE.RepeatWrapping; t.texture.anisotropy = 8;
  const tmp = new THREE.WebGLRenderTarget(SIZE, SIZE, { format: THREE.RGBAFormat, type: THREE.FloatType, depthBuffer: false, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
  const u = { uLayer: { value: 0 }, uSrc: { value: tmp.texture }, uAmp: { value: 1 } };
  const a = new Pass(`${TILE}${HEIGHTS} uniform int uLayer; void main(){
    if (uLayer == 5) o = vec4(.5) + vec4(tf(vUv, 4, 7, 1, .55), tf(vUv, 4, 7, 11, .55), tf(vUv, 7, 6, 21, .6), tf(vUv, 13, 6, 31, .6)) * .8; else { vec2 s = surf(vUv, uLayer); o = vec4(s, 0., 1.); } }`, u);
  // Slopes are stored for a tile one unit wide; the reader scales them by its own size.
  const b = new Pass(`uniform sampler2D uSrc; uniform int uLayer; uniform float uAmp; float H(ivec2 p){ return texelFetch(uSrc, (p + ${SIZE}) % ${SIZE}, 0).x; }
    void main(){ ivec2 p = ivec2(gl_FragCoord.xy); vec4 s = texelFetch(uSrc, p, 0); if (uLayer == 5){ o = clamp(s, 0., 1.); return; }
      vec2 g = vec2(H(p + ivec2(1, 0)) - H(p - ivec2(1, 0)), H(p + ivec2(0, 1)) - H(p - ivec2(0, 1))) * ${(SIZE / 2).toFixed(1)} * uAmp; g = g / (1. + length(g) * .35); o = vec4(clamp(g * .25 + .5, 0., 1.), clamp(s.xy, 0., 1.)); }`, u);
  const amp = [0.028, 0.02, 0.05, 0.02, 0.05, 1];
  for (let i = 0; i < LAYERS; i++) { u.uLayer.value = i; u.uAmp.value = amp[i]!; a.render(r, tmp); r.setRenderTarget(t, i); t.texture.mipmapsAutoUpdate = i === LAYERS - 1; r.render(b['scene'], new THREE.Camera()); }
  r.setRenderTarget(back); tmp.dispose(); a.dispose(); b.dispose();
  return t.texture;
}
