import * as THREE from 'three';
import type { Engine } from '../engine/engine';
import { COMMON } from '../engine/glsl';
import { Pass } from '../engine/pass';
import type { Frame, Layer, Zone } from '../engine/types';
import { cloudEnv } from './_cloudEnv';
import { type SeaState, OceanSim } from './_oceanSim';
import { RIP_LEVELS, RipMap } from './_oceanRip';

interface Look { level: number; /** Half the width of the airfield, which lies too close to the water level to share a depth buffer with it. 0 = none. */ field: number; state: SeaState; /** Bends the water over the horizon. */ round: boolean; deep: number[]; glow: number[]; foamAt: number; residue: number; crest: number; /** Slope of all waves together, for waves hiding each other. */ rough: number }

const LOOKS: Partial<Record<Zone, Look>> = {
  sea: { level: 0, field: 0, round: true, state: { wind: 9, windAngle: 168, fetch: 90e3, swell: { height: 1.7, length: 190, angle: 212 }, chop: 1.2 }, deep: [0.008, 0.034, 0.064], glow: [0.006, 0.08, 0.1], foamAt: 0.215, residue: 0.0035, crest: 1.5, rough: 0.31 },
  city: { level: 0, field: 336, round: false, state: { wind: 2.3, windAngle: 115, fetch: 2600, swell: { height: 0.06, length: 26, angle: 60 }, chop: 0.8 }, deep: [0.006, 0.016, 0.018], glow: [0.01, 0.08, 0.06], foamAt: 3, residue: 0.0008, crest: 0.2, rough: 0.2 },
};

const GRID = [[176, 208], [256, 304], [384, 448]] as const; // around, outwards
const FAR = 57500;

const TILES = /* glsl */ `
uniform vec4 uTile; uniform vec4 uTurn;
vec2 tileUv(vec2 p, int c){ float s = sin(uTurn[c]), q = cos(uTurn[c]); return vec2(q * p.x + s * p.y, q * p.y - s * p.x) / uTile[c]; }
`;

const VERT = /* glsl */ `
precision highp float; precision highp sampler2DArray;
${COMMON}
${TILES}
uniform sampler2DArray uDisp; uniform sampler2D uRings; uniform vec4 uFan; uniform vec4 uSea; uniform float uCell;
out vec2 vP; out vec3 vW; out float vH;
void main(){
  // position.x runs around the fan, position.y counts rings.
  vec2 ring = texelFetch(uRings, ivec2(int(position.y), 0), 0).rg; float a = uFan.x + uFan.y * position.x, r = ring.x;
  vP = uCamPos.xz + vec2(sin(a), -cos(a)) * r;
  float cell = max(ring.y, r * uFan.z); vec3 d = vec3(0.);
  for (int c = 0; c < 3; c++){ float lod = log2(max(cell * uCell / uTile[c], 1.)) + .35; float keep = smoothstep(6.5, 4., lod); if (keep > 0.) d += textureLod(uDisp, vec3(tileUv(vP, c), float(c)), lod).xyz * keep; }
  vH = d.y; vW = vec3(vP.x + d.x, uSea.x + d.y - r * r * uSea.y, vP.y + d.z);
  // The last ring is pulled up to eye level so no gap shows under the horizon.
  if (ring.y < 0.){ vec3 e = vW - uCamPos; vW.y = uCamPos.y + min(e.y, 0.) * .02; vH = 0.; }
  gl_Position = projectionMatrix * viewMatrix * vec4(vW, 1.);
}`;

const FRAG = /* glsl */ `
precision highp float; precision highp int; precision highp sampler2DArray;
${COMMON}
${TILES}
uniform sampler2DArray uSlope, uMoment; uniform sampler2D uFoam, uClouds, uRipA, uRipB; uniform vec4 uRip; uniform float uRipOff[${RIP_LEVELS}];
uniform float uPixel; uniform vec4 uSea, uLook; uniform vec3 uDeep, uGlow; uniform vec2 uWindDir;
in vec2 vP; in vec3 vW; in float vH; layout(location = 0) out vec4 o;

vec3 skyAt(vec3 d){ d.y = max(d.y, .002); vec2 q = skyUV(normalize(d)); vec4 c = textureLod(uClouds, q, 0.); return textureLod(uSkyLUT, q, 0.).rgb * c.a + c.rgb; }

vec4 ripRow(vec2 q, int l){ float h = floor(uRip.y / exp2(float(l))), y = (uRipOff[l] + clamp(q.y * h, .5, h - .5)) / uRip.z; return (l & 1) == 0 ? textureLod(uRipA, vec2(q.x, y), 0.) : textureLod(uRipB, vec2(q.x, y), 0.); }
vec4 rip(vec2 q, float l){ l = clamp(l, 0., float(${RIP_LEVELS} - 1) - .001); int a = int(l); return mix(ripRow(q, a), ripRow(q, a + 1), fract(l)); }

#if SSR > 0
/** Distance along the reflected ray to whatever solid thing it meets, or to the last one it passes over. 0 = nothing there. */
float reach(vec3 p, vec3 r, float dist, float jitter){
  vec4 a = uViewProj * vec4(p, 1.), b = uViewProj * vec4(r, 0.); float s = dist * .015 + .5, k = pow(max(16000. / s, 2.), 1. / float(SSR)), alt = 0.; s *= pow(k, jitter);
  for (int i = 0; i < SSR; i++){
    vec4 c = a + b * s; if (c.w < 1.) break; vec2 q = c.xy / c.w * .5 + .5; if (q.x < 0. || q.x > 1. || q.y > 1. || q.y < 0.) break;
    float d = textureLod(uSceneDepth, q, 0.).r;
    if (d < .999999){ float z = viewZ(d); if (z > a.w * .97){ if (z < c.w) return s; if (b.w > 1e-3) alt = (z - a.w) / b.w; } }
    s *= k;
  }
  return min(alt, 20000.);
}
#endif

float gust(vec2 p){ vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f); return mix(mix(hash12(i), hash12(i + vec2(1., 0.)), f.x), mix(hash12(i + vec2(0., 1.)), hash12(i + 1.), f.x), f.y); }

void main(){
  if (uSea.z > 0. && abs(vP.x) < uSea.z && vP.y > -2888.) discard;
  vec3 toCam = uCamPos - vW; float dist = length(toCam); vec3 V = toCam / dist;
  vec2 dp = fwidth(vP); float foot = max(dp.x, dp.y);

  // Mean slope of the water inside this pixel, and how much the slopes vary within it.
  vec4 S = vec4(0.), M = vec4(0.);
  float g1 = gust(vP / 610. + uWindDir * uTime * .012), g2 = gust(vP / 173. - 7. + uWindDir * uTime * .03), wind = mix(1., .55 + .9 * (g1 * .65 + g2 * .35), uLook.w);
  for (int c = 0; c < 4; c++){
    vec3 q = vec3(tileUv(vP, c), float(c)); vec4 s = texture(uSlope, q), m = texture(uMoment, q); float k = c < 2 ? 1. : wind;
    vec3 v = max(m.xyw - vec3(s.x * s.x, s.y * s.y, s.z * s.z), 0.); S += vec4(s.xy * k, s.zw); M += vec4(v.xy, m.z - s.x * s.y, v.z) * vec4(k * k, k * k, k * k, 1.);
  }
  vec2 s0 = S.xy; float vx = M.x + uLook.x * wind, vz = M.y + uLook.x * wind, vxz = M.z;
  vec3 N = normalize(vec3(-s0.x, 1., -s0.y));

  vec2 h = normalize(V.xz + 1e-5); float sv = sqrt(max(vx * h.x * h.x + vz * h.y * h.y + 2. * vxz * h.x * h.y, 1e-5));

  // Something solid above this stretch of water? Only then is the search for reflections worth it.
  float far = 0.; vec2 scr = gl_FragCoord.xy / uResolution; float blue = fract(textureLod(uBlue, gl_FragCoord.xy / 64., 0.).r);
#if SSR > 0
  { float any = 0.; for (int i = 0; i < 4; i++) any += rip(vec2(scr.x, mix(scr.y, 1., (float(i) + .5) / 4.)), 4.).a;
    if (any > .002){ vec2 s1 = s0 - h * sv * .5; vec3 n = normalize(vec3(-s1.x, 1., -s1.y)), r = reflect(-V, n); r.y = max(r.y, .01); far = reach(vW, normalize(r), dist, blue); } }
#endif

  // Walk through the slopes along the line of sight. Facets that lean towards the viewer count for more, which is what lifts the far sea's colour.
  vec3 refl = vec3(0.); float sum = 0.; vec2 last = vec2(-1.);
  for (int j = 0; j < TAPS; j++){
    float t = ((float(j) + .5 + (blue - .5) * (far > 0. ? .7 : 0.)) / float(TAPS) * 2. - 1.) * 2.3; vec2 s = s0 - h * sv * t; vec3 n = vec3(-s.x, 1., -s.y);
    float c = max(dot(V, n), 0.), w = exp(-.5 * t * t) * c; if (w <= 0.) continue;
    float len = length(n); vec3 r = reflect(-V, n / len); float F = .02 + .98 * pow(1. - c / len, 5.);
    // Rays that leave at a low angle run into the next wave and show water instead of sky.
    float low = smoothstep(.0, -.35, r.y), k = abs(r.y) / (uSea.w * sqrt(max(1. - r.y * r.y, 1e-4))), hid = k < 1.6 ? (1. - 1.259 * k + .396 * k * k) / (3.535 * k + 2.181 * k * k + 1e-3) : 0.; r.y = abs(r.y); vec3 L = skyAt(r) * (1. - .75 * low) * mix(.32, 1., 1. / (1. + hid));
#if SSR > 0
    if (far > 0.){
      vec4 p = uViewProj * vec4(vW + r * far, 1.); vec2 q = p.xy / max(p.w, 1e-3) * .5 + .5; float step_ = 2. * sv * 4.6 / float(TAPS) * uRip.x;
      vec2 e = smoothstep(vec2(0., -.02), vec2(.04, .02), q) * smoothstep(vec2(1., 1.02), vec2(.96, .9), q); vec4 hit = rip(q, log2(max(step_, 1.)) + .3) * e.x * e.y * step(0., p.w); L = L * (1. - hit.a) + hit.rgb;
    }
#endif
    refl += L * F * w; sum += w;
  }
  refl /= max(sum, 1e-4);

  // The sun on the same spread of slopes: a wide path far away, single sparks close by.
  vec3 H = normalize(V + uSunDir); vec2 sh = -H.xz / max(H.y, .05) - s0; float det = max(vx * vz - vxz * vxz, 1e-8);
  float ex = (sh.x * sh.x * vz + sh.y * sh.y * vx - 2. * sh.x * sh.y * vxz) / det, pdf = exp(-.5 * min(ex, 80.)) / (6.2831853 * sqrt(det));
  vec2 lh = normalize(uSunDir.xz + 1e-5); float sl = sqrt(max(vx * lh.x * lh.x + vz * lh.y * lh.y + 2. * vxz * lh.x * lh.y, 1e-5));
  float nv = max(dot(N, V), 1e-3), nl = max(dot(N, uSunDir), 1e-3), av = nv / (sqrt(1. - nv * nv) + 1e-3) / (1.4142 * sv), al = nl / (sqrt(1. - nl * nl) + 1e-3) / (1.4142 * sl);
  float lamV = av < 1.6 ? (1. - 1.259 * av + .396 * av * av) / (3.535 * av + 2.181 * av * av) : 0., lamL = al < 1.6 ? (1. - 1.259 * al + .396 * al * al) / (3.535 * al + 2.181 * al * al) : 0.;
  float FH = .02 + .98 * pow(1. - max(dot(V, H), 0.), 5.), h4 = H.y * H.y * H.y * H.y;
  vec3 sun = uSunColor * min(FH * pdf / (4. * nv * h4 * (1. + lamV + lamL)), 60.);

  // Light that comes back out of the water: dark below, and green where the low sun shines through a crest.
  float cl = max(dot(N, uSunDir), 0.), Fv = .02 + .98 * pow(1. - nv, 5.);
  vec3 body = uDeep * (uSkyColor * 1.6 + uSunColor * cl / TG_PI);
  float into = max(dot(-V, uSunDir), 0.), high = smoothstep(-.2, 1.7, vH / uLook.z), away = clamp(.5 + .5 * dot(normalize(vec3(-s0.x, .35, -s0.y)), -normalize(uSunDir + vec3(0., .2, 0.))), 0., 1.);
  body += uGlow * uSunColor * (into * into * into * high * high * away * away * .09 + .0015 * high) + uGlow * uSkyColor * .25 * high * clamp(1. - N.y * .8, 0., 1.);

  // Near the shore the bottom shows through.
  float depth = textureLod(uSceneDepth, scr, 0.).r;
  if (depth < .999999){ float thick = max(viewZ(depth) - 1. / gl_FragCoord.w, 0.) * dist * gl_FragCoord.w; vec3 T = exp(-thick * vec3(.42, .13, .11)); body = body * (1. - T) + textureLod(uSceneColor, scr, 0.).rgb * T; }
  vec3 col = body * (1. - Fv) + refl + sun;

  // Foam: how hard the water was squeezed here lately, then a lace pattern that dissolves as the patch ages.
  float age = clamp((S.z - uLook.y) / (uLook.y * 1.1), -.2, 1.), blur = sqrt(M.w) / (uLook.y * 1.1), cover = mix(max(age - .42 * (1. - texture(uFoam, vec2(dot(vP, uWindDir) / 95., dot(vP, vec2(-uWindDir.y, uWindDir.x)) / 17.)).r * 2.2), 0.), exp(-1.1 * pow(max(-(S.z - uLook.y) / sqrt(M.w + 1e-6), 0.), 2.)) * .35 * blur, clamp(blur * 1.5, 0., 1.) * step(S.z, uLook.y + sqrt(M.w)));
  if (cover > .004){
    vec2 f = tileUv(vP, 2) * uTile.z, g = f + vec2(g1, g2) * 3.; vec4 a = texture(uFoam, g / 7.3), b = texture(uFoam, g.yx / 2.3 + .37);
    float lace = clamp(a.r * .5 + b.g * .42 + a.b * .22 - .04, 0., 1.), near = smoothstep(.7, .1, foot), t = 1. - pow(cover, .55);
    float film = smoothstep(t - .16, t + .4, lace) * (.3 + .7 * cover), foam = mix(cover * .7, film, near);
    vec3 n = normalize(vec3(-s0.x * .8, 1., -s0.y * .8)); float wrap = max((dot(n, uSunDir) + .25) / 1.25, 0.);
    vec3 light = uSkyColor * (.55 + .45 * n.y) + uSunColor * wrap / TG_PI;
    col += uGlow * 1.6 * light * cover * (1. - Fv);                          // bubbles still under the surface
    col = mix(col, (.55 + .3 * b.b) * (light + uSunColor * into * .02), clamp(foam, 0., 1.) * .9);
  }
  col = applyAir(col, vW);
  // The water stage has no multisampling, so the last pixel under a round horizon is softened by hand.
  if (uSea.y > 0.){ float dip = 2. * sqrt(max(uCamPos.y - uSea.x, 1.) * uSea.y), under = clamp((V.y - dip) / uPixel, 0., 1.); if (dist > uCamPos.y / dip) col = mix(skyRadiance(-V), col, under); }
  o = vec4(col, 1.);
}`;

/** A tileable threshold map: bright on the walls between bubbles, dark inside them. */
const FOAM = /* glsl */ `
vec2 rnd(vec2 p){ vec3 q = fract(vec3(p.xyx) * vec3(.1031, .1030, .0973)); q += dot(q, q.yzx + 33.33); return fract((q.xx + q.yz) * q.zy); }
vec2 cells(vec2 p, float n){ p *= n; vec2 i = floor(p), f = fract(p); vec2 d = vec2(9.); for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++){ vec2 g = vec2(x, y), c = g + rnd(mod(i + g, n) + n * 1.7) * .92 - f; float l = dot(c, c); if (l < d.x) d = vec2(l, d.x); else if (l < d.y) d.y = l; } return sqrt(d); }
float value(vec2 p, float n){ p *= n; vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f); return mix(mix(rnd(mod(i, n)).x, rnd(mod(i + vec2(1., 0.), n)).x, f.x), mix(rnd(mod(i + vec2(0., 1.), n)).x, rnd(mod(i + 1., n)).x, f.x), f.y); }
void main(){
  vec2 w = vec2(value(vUv, 5.) + .5 * value(vUv, 11.) + .25 * value(vUv, 23.), value(vUv + .5, 5.) + .5 * value(vUv + .3, 11.) + .25 * value(vUv + .1, 23.)) - .87, p = fract(vUv + w * .075);
  vec2 a = cells(p, 9.), b = cells(p, 21.), c = cells(fract(vUv + w * .03), 47.), d = cells(vUv, 90.);
  float A = 1. - smoothstep(0., .42, a.y - a.x), B = 1. - smoothstep(0., .5, b.y - b.x), C = 1. - smoothstep(0., .6, c.y - c.x), D = 1. - smoothstep(0., .7, d.y - d.x);
  float big = value(vUv, 4.) * .6 + value(vUv, 9.) * .4;
  o = vec4(clamp(max(A * A, B * .7) * .62 + C * .28 + (big - .5) * .3, 0., 1.), clamp(max(B * B, C * .75) * .55 + D * .35 + (big - .5) * .25, 0., 1.), D * .5 + C * .5, 1.);
}`;

class Ocean implements Layer {
  readonly name = 'ocean';
  readonly stage = 'water' as const;
  readonly zones = ['sea', 'city'] as const;
  readonly object = new THREE.Group();
  private sim: OceanSim | null = null;
  private mesh: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial> | null = null;
  private readonly rings: THREE.DataTexture;
  private readonly foam = new THREE.WebGLRenderTarget(512, 512, { wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, anisotropy: 4, depthBuffer: false });
  private readonly rip = new RipMap();
  private zone: Zone | null = null;
  private tier = -1;
  private readonly uniforms: Record<string, THREE.IUniform>;

  constructor(engine: Engine) {
    this.rings = new THREE.DataTexture(new Float32Array(512 * 2), 512, 1, THREE.RGFormat, THREE.FloatType);
    this.uniforms = {
      ...engine.shared, uTile: { value: new THREE.Vector4(...OceanSim.tile) }, uTurn: { value: new THREE.Vector4(...OceanSim.turn) },
      uDisp: { value: null }, uSlope: { value: null }, uMoment: { value: null }, uRings: { value: this.rings }, uFan: { value: new THREE.Vector4() }, uSea: { value: new THREE.Vector4() }, uCell: { value: 128 },
      uFoam: { value: this.foam.texture }, uClouds: cloudEnv, uRipA: { value: null }, uRipB: { value: null }, uRip: { value: this.rip.info }, uRipOff: { value: this.rip.offsets },
      uLook: { value: new THREE.Vector4() }, uDeep: { value: new THREE.Vector3() }, uGlow: { value: new THREE.Vector3() }, uWindDir: { value: new THREE.Vector2() }, uPixel: { value: 1e-3 },
    };
  }

  init(f: Frame): void {
    const p = new Pass(FOAM, {}); p.render(f.renderer, this.foam); p.dispose();
    this.build(f); this.ready(f);
  }

  /** Meshes and shaders depend on the quality tier. */
  private build(f: Frame): void {
    this.tier = f.quality.tier; const [m, k] = GRID[this.tier]!;
    const pos = new Float32Array(m * k * 3), idx = new Uint32Array((m - 1) * (k - 1) * 6); let a = 0;
    for (let j = 0; j < k; j++) for (let i = 0; i < m; i++) { pos[a++] = i / (m - 1); pos[a++] = j; pos[a++] = 0; }
    a = 0; for (let j = 0; j < k - 1; j++) for (let i = 0; i < m - 1; i++) { const v = j * m + i; idx[a++] = v; idx[a++] = v + 1; idx[a++] = v + m; idx[a++] = v + 1; idx[a++] = v + m + 1; idx[a++] = v + m; }
    const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(pos, 3)); geo.setIndex(new THREE.BufferAttribute(idx, 1));
    this.mesh?.geometry.dispose(); this.mesh?.material.dispose(); if (this.mesh) this.object.remove(this.mesh);
    const mat = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: VERT, fragmentShader: FRAG, uniforms: this.uniforms, toneMapped: false, side: THREE.DoubleSide, polygonOffset: true, polygonOffsetFactor: 0, polygonOffsetUnits: 4, defines: { SSR: Math.min(Math.max(f.quality.ssrSteps, 10), 14), TAPS: [4, 6, 7][this.tier]! } });
    const mesh = this.mesh = new THREE.Mesh(geo, mat); mesh.frustumCulled = false; this.object.add(mesh);
    // The lights on the bay are worth their price even on the lowest tier; elsewhere it goes without reflections of solid things.
    mesh.onBeforeRender = (r) => { const on = f.quality.ssrSteps > 0 || f.zone === 'city'; if (on) this.rip.build(r, f); this.uniforms.uRipA!.value = on ? this.rip.a!.texture : null; this.uniforms.uRipB!.value = on ? this.rip.b!.texture : null; };
    if (!this.sim || this.sim.size !== f.quality.oceanSize) { this.sim?.dispose(); this.sim = new OceanSim(f.quality.oceanSize, f.renderer); this.zone = null; }
    this.uniforms.uDisp!.value = this.sim.displacement; this.uniforms.uSlope!.value = this.sim.slope; this.uniforms.uMoment!.value = this.sim.moment; this.uniforms.uCell!.value = this.sim.size;
  }

  private ready(f: Frame): Look {
    if (this.tier !== f.quality.tier) this.build(f);
    const look = LOOKS[f.zone] ?? LOOKS.sea!;
    if (this.zone !== f.zone) {
      this.zone = f.zone; this.sim!.setState(f.renderer, look.state); const u = this.uniforms, a = look.state.windAngle * THREE.MathUtils.DEG2RAD;
      (u.uSea!.value as THREE.Vector4).set(look.level, look.round ? 1 / (2 * 6371e3) : 0, look.field, look.rough);
      (u.uLook!.value as THREE.Vector4).set(look.residue, look.foamAt, look.crest, f.zone === 'city' ? 1 : 0.55);
      (u.uDeep!.value as THREE.Vector3).fromArray(look.deep); (u.uGlow!.value as THREE.Vector3).fromArray(look.glow); (u.uWindDir!.value as THREE.Vector2).set(-Math.sin(a), Math.cos(a));
    }
    return look;
  }

  update(f: Frame): void { const look = this.ready(f); this.uniforms.uPixel!.value = (2 * Math.tan((f.camera.fov * Math.PI) / 360)) / f.height; this.sim!.update(f.renderer, f.time); this.lay(f, look); }

  private readonly ray = new THREE.Vector3();
  /** Spreads the rings and the fan over what the camera can see. */
  private lay(f: Frame, look: Look): void {
    const cam = f.camera, p = cam.position, h = Math.max(p.y - look.level, 3), [m, k] = GRID[this.tier]!; const u = this.uniforms;
    // Which way do the corners of the picture point?
    let lowest = 1, mid = 0, lo = 0, hi = 0; const fw = cam.getWorldDirection(this.ray); const yaw = Math.atan2(fw.x, -fw.z); const pitch = fw.y;
    for (let i = 0; i < 24; i++) {
      const s = i / 6, e = Math.floor(s), t = (s - e) * 2 - 1, x = [t, 1, -t, -1][e]!, y = [-1, t, 1, -t][e]!;
      this.ray.set(x, y, 0.5).unproject(cam).sub(p).normalize(); lowest = Math.min(lowest, this.ray.y); if (this.ray.y > 0.05) continue;
      let a = Math.atan2(this.ray.x, -this.ray.z) - yaw; a = Math.atan2(Math.sin(a), Math.cos(a)); lo = Math.min(lo, a); hi = Math.max(hi, a);
    }
    lowest = Math.min(lowest, pitch);
    const steep = lowest < -0.8; if (steep) { mid = 0; lo = -Math.PI; hi = Math.PI; } else { const pad = 0.06 + 6 / h; lo = Math.max(-Math.PI, lo - pad); hi = Math.min(Math.PI, hi + pad); }
    const near = steep || lowest >= 0 ? (steep ? 0 : h * 2) : Math.max(0, h * Math.sqrt(1 / (lowest * lowest) - 1) * 0.86 - 14);
    const far = look.round ? Math.min(FAR, Math.sqrt(2 * 6371e3 * h) * 1.12 + 1500) : FAR;
    (u.uFan!.value as THREE.Vector4).set(yaw + mid + lo, hi - lo, (hi - lo) / (m - 1), 0);
    // Rings follow equal steps on screen close by, and equal ratios far away.
    const n = 320, a0 = Math.max(near, 0.5), ratio = Math.log(far / a0) / n, g = (r: number): number => Math.min((r * r + h * h) / h, 4 * Math.max(r, h)); const cum = [0], at = [near];
    for (let i = 1; i <= n; i++) { const r = a0 * Math.exp(ratio * i), q = at[i - 1]!; at.push(r); cum.push(cum[i - 1]! + (r - q) / g((r + q) / 2)); }
    const data = this.rings.image.data as Float32Array, all = cum[n]!; let j = 0;
    for (let i = 0; i < k; i++) { const c = (all * i) / (k - 1); while (j < n - 1 && cum[j + 1]! < c) j++; const t = (c - cum[j]!) / Math.max(cum[j + 1]! - cum[j]!, 1e-9); data[i * 2] = at[j]! + (at[j + 1]! - at[j]!) * Math.min(1, t); data[i * 2 + 1] = (g(data[i * 2]!) * all) / k; }
    if (!look.round) { data[k * 2 - 2] = FAR + 1000; data[k * 2 - 1] = -1; }
    this.rings.needsUpdate = true;
  }

  dispose(): void { this.sim?.dispose(); this.mesh?.geometry.dispose(); this.mesh?.material.dispose(); this.foam.dispose(); this.rip.dispose(); this.rings.dispose(); }
}

export function create(engine: Engine): Layer { return new Ocean(engine); }
