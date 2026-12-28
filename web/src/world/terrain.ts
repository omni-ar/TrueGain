import * as THREE from 'three';
import type { Engine } from '../engine/engine';
import { COMMON } from '../engine/glsl';
import type { Frame, Layer, Zone } from '../engine/types';
import { airfield } from './_landairfield';
import { CANOPY, detail, MEADOW, ROCK, SCREE, SNOW, SOFT } from './_landdetail';
import { FAR, FIELD_END, FIELD_SIDE, growSome, heightAt, isLand, land, LAND_GLSL, LAND_ZONES, type LandZone, NEAR, NOISE, STREAM_GLSL, useLand, WOODS } from './_landfield';

/** Height of the ground in metres. Works for ridge, valley and city once init has run; other zones return 0. */
export function groundHeight(zone: Zone, x: number, z: number): number { return isLand(zone) ? heightAt(zone, x, z) : 0; }
/** Grows a zone's ground a step at a time during earlier frames, so that its first use does not pause. Returns true when it is ready. */
export function prepareGround(zone: Zone, steps = 1): boolean { return !isLand(zone) || growSome(zone, steps); }

const GRID = 32, CELL = 4, LEVELS = 9, MAX = 1400;
/** A node is split when it is nearer than REACH times its own size; the last part of that distance blends into the coarser grid. */
const REACH = [2.6, 3.2, 3.7];
/** Keep equal to END in foliage.ts: where the last real trees stand. */
const TREE_END = [3400, 4600, 5600];

const VERT = /* glsl */ `
${LAND_GLSL}
in vec4 aPatch; uniform vec3 uEye; uniform float uReach; uniform vec4 uField, uTown; out vec3 vW;
void main(){
  float cell = aPatch.z / ${GRID.toFixed(1)}; vec2 g = position.xz, p = aPatch.xy + g * cell;
  float d = length(vec3(p - uEye.xz, uEye.y)), k = clamp((d / (uReach * aPatch.z * 2.) - .73) / .25, 0., 1.);
  p -= fract(g * .5) * 2. * cell * k; float y = landHeight(p), sink;
  // Something else draws the airfield and the city streets just above the ground: keep out of their way, more so far off where depth is coarse.
  vec2 f = max(abs(p - uField.xy) - uField.zw, 0.), t = max(abs(p - uTown.xy) - uTown.zw, 0.); if (abs(p.x) < ${FIELD_SIDE.toFixed(1)} && p.y > ${FIELD_END.toFixed(1)}) t = vec2(1e3); sink = max(smoothstep(60., 0., max(f.x, f.y)), smoothstep(60., 0., max(t.x, t.y))) * (.25 + d * .0011);
  vW = vec3(p.x, y, p.y); gl_Position = projectionMatrix * viewMatrix * vec4(p.x, y - sink, p.y, 1.);
}`;

const FRAG = /* glsl */ `
precision highp float; precision highp int; precision highp sampler2DArray;
${COMMON}
uniform sampler2D uNFar, uNNear, uCFar, uCNear, uSFar, uSNear; uniform sampler2D uWoods; uniform sampler2DArray uDet; uniform float uTreeEnd;
in vec3 vW; layout(location = 0) out vec4 o;
const vec4 FAR_R = vec4(${FAR.x.toFixed(1)}, ${FAR.z.toFixed(1)}, ${FAR.w.toFixed(1)}, ${FAR.h.toFixed(1)}), NEAR_R = vec4(${NEAR.x.toFixed(1)}, ${NEAR.z.toFixed(1)}, ${NEAR.w.toFixed(1)}, ${NEAR.h.toFixed(1)});
const mat2 T1 = mat2(.8, .6, -.6, .8), T2 = mat2(.28, .96, -.96, .28);
#if ZONE == 0
${NOISE}${STREAM_GLSL}
#endif
struct S { vec3 g; float h; float t; };                      // slope as a world vector, height, tone

vec2 sl(vec4 v){ return (v.rg - .5) * 4.; }
S flatS(vec2 p, float size, int layer){ vec4 v = texture(uDet, vec3(p / size, float(layer))); vec2 g = sl(v); return S(vec3(g.x, 0., g.y), v.b, v.a); }
/** Three-way projection so steep faces are not stretched. */
S triS(vec3 p, vec3 w, float size, int layer){
  vec3 q = p / size, dx = dFdx(q), dy = dFdy(q); vec4 a = vec4(.5), b = a, c = a; float l = float(layer);
  if (w.y > .02) a = textureGrad(uDet, vec3(q.xz, l), dx.xz, dy.xz);
  if (w.x > .02) b = textureGrad(uDet, vec3(q.zy + .37, l), dx.zy, dy.zy);
  if (w.z > .02) c = textureGrad(uDet, vec3(q.xy + .71, l), dx.xy, dy.xy);
  vec2 A = sl(a) * w.y, B = sl(b) * w.x, C = sl(c) * w.z;
  return S(vec3(A.x + C.x, B.y + C.y, A.y + B.x), a.b * w.y + b.b * w.x + c.b * w.z, a.a * w.y + b.a * w.x + c.a * w.z); }
vec3 bend(vec3 n, vec3 g){ return normalize(n - (g - n * dot(n, g))); }

void main(){
  vec3 wp = vW; vec2 p = wp.xz, un = (p - NEAR_R.xy) / NEAR_R.zw, uf = (p - FAR_R.xy) / FAR_R.zw; vec3 V = normalize(uCamPos - wp); float dist = length(uCamPos - wp);
  vec2 nx = dFdx(un), ny = dFdy(un), fx = dFdx(uf), fy = dFdy(uf); vec2 m; vec4 cov, soil, covB; vec2 nB;
  if (un.x > .002 && un.x < .998 && un.y > .002 && un.y < .998){ m = textureGrad(uNNear, un, nx, ny).rg; cov = textureGrad(uCNear, un, nx, ny); soil = textureGrad(uSNear, un, nx, ny); covB = textureLod(uCNear, un, 6.); nB = textureLod(uNNear, un, 6.).rg; }
  else { m = textureGrad(uNFar, uf, fx, fy).rg; cov = textureGrad(uCFar, uf, fx, fy); soil = textureGrad(uSFar, uf, fx, fy); covB = textureLod(uCFar, uf, 4.); nB = textureLod(uNFar, uf, 4.).rg; }
  vec3 N = normalize(vec3(m.x, sqrt(max(.02, 1. - dot(m, m))), m.y)); float slope = length(m) / N.y;
  vec4 big = texture(uDet, vec3(T1 * p / 9100., ${SOFT})), mid = texture(uDet, vec3(T2 * p / 1370., ${SOFT})), low = texture(uDet, vec3(p / 211., ${SOFT}));
  vec4 bg = (big - .5) * 2., md = (mid - .5) * 2., lw = (low - .5) * 2.;
  vec3 w = pow(abs(N), vec3(5.)); w /= w.x + w.y + w.z;
  float curve = (soil.g - .5) * 2., debris = soil.r, flow = cov.a;
  vec3 alb, n = N; float cav = 1., gloss = 0., wrap = 0., wet = 0.; vec3 mean;

#if ZONE == 0
  // Rock: three scales of the same fractured face, banded by tilted layers.
  float bed = dot(wp, vec3(.21, .97, -.13)) + 70. * bg.x + 26. * md.y + 5. * lw.x;
  S r1 = triS(wp, w, 1450., ${ROCK}), r2 = triS(wp + 31., w, 236., ${ROCK}), r3 = triS(wp, w, 41., ${ROCK});
  float b1 = texture(uDet, vec3(bed / 760., .13, ${SOFT})).b, b2 = texture(uDet, vec3(bed / 131., .57, ${SOFT})).a;
  float ledge = smoothstep(.35, .65, b2);
  vec3 rg = r1.g * .95 + r2.g * .85 + r3.g * .6; rg.y += (ledge - .5) * .3 * smoothstep(.8, 1.4, slope);
  vec3 rn = bend(N, rg); float rh = r1.h * .4 + r2.h * .35 + r3.h * .25;
  vec3 rock = mix(vec3(.105, .1, .1), vec3(.3, .275, .25), clamp(.15 + .55 * b1 + .35 * (b2 - .5) + .5 * (r1.t - .5) + .5 * (r2.t - .5) + .35 * (r3.t - .5) + .15 * bg.y, 0., 1.));
  rock = mix(rock, rock * vec3(1.18, .96, .78), smoothstep(.1, .5, md.z + .4 * bg.z)); rock *= .72 + .5 * rh;
  // Scree under the cliffs, then meadow lower down.
  S s1 = flatS(p, 96., ${SCREE}), s2 = flatS(p * 1.37 + 9., 21., ${SCREE}); vec3 scree = mix(vec3(.15, .145, .14), vec3(.32, .3, .275), clamp(.5 + .8 * (s1.t - .5) + .8 * (s2.t - .5) + .3 * md.x, 0., 1.)); vec3 sn = bend(N, s1.g * .5 + s2.g * .4);
  S g1 = flatS(p, 58., ${MEADOW}), g2 = flatS(T1 * p, 307., ${MEADOW}); float dry = clamp(.5 + .5 * md.w + .35 * lw.y + wp.y / 1900. - .8 * (flow - .35), 0., 1.);
  vec3 grass = mix(vec3(.066, .078, .032), vec3(.2, .165, .085), dry) * (.62 + .5 * g1.t + .32 * g2.t); vec3 gn_ = bend(N, g1.g * .45 + g2.g * .5);
  // The floor: willow scrub in patches, and a stream that splits and joins over its own gravel.
  float bottom = smoothstep(60., 25., wp.y - 250. * smoothstep(-2900., -17000., p.y) - 40. * smoothstep(700., 7000., p.y)) * smoothstep(.4, .2, slope) * max(smoothstep(-2900., -3150., p.y), smoothstep(450., 750., p.y));
  if (bottom > .01){
    vec2 st = stream(p); S b1 = flatS(p, 118., ${CANOPY}), b2 = flatS(T2 * p, 13., ${SCREE}); float edge = abs(st.x) - st.y, bed = smoothstep(5., -5., edge + 10. * (s2.t - .5)) * bottom;
    float scrub = smoothstep(.1, .35, b1.h - .28 + .55 * lw.x + .5 * md.z + .3 * smoothstep(110., 15., edge)) * bottom * (1. - bed); grass = mix(grass, grass * vec3(.8, .95, .75), smoothstep(200., 20., edge) * bottom);
    grass = mix(grass, mix(vec3(.026, .036, .016), vec3(.075, .07, .028), smoothstep(.3, .75, b1.t + .5 * lw.y)) * (.45 + .8 * b1.h), scrub); gn_ = normalize(mix(gn_, bend(N, b1.g * .8), scrub));
    vec3 gravel = mix(vec3(.13, .125, .118), vec3(.27, .257, .24), clamp(.45 + (s2.t - .5) + .6 * (b2.t - .5) + .5 * lw.w, 0., 1.)); grass = mix(grass, gravel, bed); gn_ = normalize(mix(gn_, bend(N, s2.g * .25), bed));
    float px = .5 * fwidth(p.x) + .25 * fwidth(p.y) + .8, run = 0.; for (int i = 0; i < 3; i++){ float k = float(i), mid_ = st.y * (.9 * gn(vec2(p.y / (210. + 60. * k), 13. * k + 5.)) + .35 * gn(vec2(p.y / 66., 7. * k + 31.))), half_ = (i == 0 ? 7. : 3.4) + 2.6 * gn(vec2(p.y / 120., k * 3. + 50.)); run = max(run, smoothstep(half_ + px, half_ - px, abs(st.x - mid_)) * min(1., half_ / px)); }
    wet = run * smoothstep(.5, .95, bed); grass = mix(grass, vec3(.085, .125, .12), wet); gn_ = normalize(mix(gn_, vec3(0., 1., 0.), wet));
  }
  float bare = smoothstep(.62, .98, slope + .35 * (rh - .5) + .16 * md.x - .25 * debris + .12 * curve);
  float loose = smoothstep(.36, .62, slope + .22 * lw.z + .12 * md.y + .3 * debris) * smoothstep(-700., 700., wp.y + 420. * md.w);
  float high = smoothstep(820., 1350., wp.y + 240. * bg.w + 130. * md.x); loose = max(loose, high);
  alb = mix(grass, scree, loose); n = normalize(mix(gn_, sn, loose)); cav = mix(.75 + .3 * g1.h, .7 + .4 * s2.h, loose);
  alb = mix(alb, rock, bare); n = normalize(mix(n, rn, bare)); cav = mix(cav, .55 + .6 * rh, bare);
  // Snow lies where the face is not too steep, thicker in hollows and in the lee of the wind.
  S w1 = flatS(T2 * p, 173., ${SNOW}), w2 = flatS(p, 31., ${SNOW});
  float cold = smoothstep(420., 1250., wp.y + 210. * bg.y + 170. * md.z + 60. * lw.y + 240. * (.5 - cov.r) + 260. * debris);
  float lee = dot(m, vec2(.83, -.55));
  float hold = mix(N.y, rn.y, .5) + .16 * lee - .26 * curve + .26 * debris - .16 * (rh - .5) + .05 * lw.w;
  float snow = smoothstep(.0, .13, hold - mix(1.02, .56, cold)) * smoothstep(.02, .3, cold);
  vec3 sna = bend(N, w1.g * .22 + w2.g * .1 + rg * .1); alb = mix(alb, vec3(.83, .855, .88) * (.93 + .1 * w1.t), snow); n = normalize(mix(n, sna, snow)); cav = mix(cav, 1., snow); gloss = snow; wrap = .12 * snow;
  // Night frost stays wherever the sun has not reached yet.
  float frost = (1. - cov.r) * (1. - snow) * smoothstep(.1, .7, .5 + .5 * md.y + .3 * lw.x + .4 * (g1.h - .5)) * (1. - bare * .75); alb = mix(alb, vec3(.42, .45, .49), .42 * frost);
  mean = mix(vec3(.12, .11, .09), vec3(.6, .62, .65), cold);
#elif ZONE == 1
  S r2 = triS(wp + 31., w, 190., ${ROCK}), r3 = triS(wp, w, 37., ${ROCK}); vec3 rn = bend(N, r2.g * .8 + r3.g * .5); float rh = .5 * r2.h + .5 * r3.h;
  vec3 rock = mix(vec3(.09, .085, .075), vec3(.27, .24, .2), clamp(.5 + .7 * (r2.t - .5) + .6 * (r3.t - .5) + .3 * bg.y, 0., 1.)) * (.7 + .5 * rh);
  S g1 = flatS(p, 47., ${MEADOW}), g2 = flatS(T1 * p, 283., ${MEADOW}), g3 = flatS(T2 * p, 1900., ${MEADOW}); float dry = clamp(.45 + .6 * md.w + .35 * lw.y + .4 * bg.x - 1.1 * (flow - .3), 0., 1.);
  vec3 grass = mix(vec3(.05, .078, .022), vec3(.2, .155, .06), dry) * (.55 + .5 * g1.t + .4 * g2.t + .2 * g3.t); alb = grass; n = bend(N, g1.g * .3 + g2.g * .22 + g3.g * .1); cav = .72 + .35 * g1.h;
  S s2 = flatS(p, 19., ${SCREE}); float shore = smoothstep(-.8, -1.8, wp.y + .5 * lw.x + .4 * md.y); vec3 mud = mix(vec3(.07, .06, .045), vec3(.21, .185, .15), clamp(.4 + (s2.t - .5) + .5 * lw.z, 0., 1.)) * mix(.45, 1., smoothstep(-2.6, -1.4, wp.y));
  alb = mix(alb, mud, shore); n = normalize(mix(n, bend(N, s2.g * .4), shore));
  float bare = smoothstep(.75, 1.05, slope + .4 * (rh - .5) + .15 * md.x); alb = mix(alb, rock, bare); n = normalize(mix(n, rn, bare)); cav = mix(cav, .55 + .6 * rh, bare);
  mean = vec3(.08, .08, .04);
#else
  S g1 = flatS(p, 61., ${MEADOW}), g2 = flatS(T1 * p, 337., ${MEADOW}); alb = mix(vec3(.052, .07, .028), vec3(.15, .13, .066), clamp(.5 + .6 * md.w + .4 * lw.y, 0., 1.)) * (.6 + .5 * g1.t + .4 * g2.t); n = bend(N, g1.g * .4 + g2.g * .5);
  float shore = smoothstep(4., 1., wp.y); alb = mix(alb, vec3(.09, .085, .08), shore); mean = vec3(.05);
#endif

  // Woods. Real trees stand here up to uTreeEnd; past it the ground itself takes their colour and relief.
  float wood = cov.b, tk = dist / uTreeEnd, away = max(smoothstep(0., .6, 1. - mix(1., .42, smoothstep(.3, .85, tk)) * smoothstep(1., .82, tk)), .85 * smoothstep(1400., 1650., abs(p.x)));   // follows the thinning in foliage.ts
  if (wood > .01){
    S c1 = flatS(p, 190., ${CANOPY}), c2 = flatS(T1 * p, 610., ${CANOPY}); float tone = clamp(.5 + .7 * (c1.t - .5) + .5 * md.x + .3 * lw.y, 0., 1.);
    vec3 crown = mix(vec3(.013, .021, .011), vec3(.034, .042, .019), tone) * (.35 + .9 * c1.h), litter = mix(vec3(.042, .037, .022), vec3(.085, .07, .04), low.x);
    float full = smoothstep(.12, .55, wood + .35 * (c1.h - .5)); vec3 cn = bend(N, c1.g * 1.1 + c2.g * .5);
    alb = mix(alb, mix(litter, crown, away), full * mix(.8, 1., away)); n = normalize(mix(n, cn, full * away)); cav = mix(cav, mix(.8, .35 + .75 * c1.h, away), full); gloss *= 1. - full; wrap *= 1. - full;
  }

  // Shadows of single trees near the corridor; elsewhere a wood simply lets little sun through.
  vec2 uw = (p - vec2(${WOODS[0].toFixed(1)}, ${WOODS[1].toFixed(1)})) / vec2(${WOODS[2].toFixed(1)}, ${WOODS[3].toFixed(1)}); float inWoods = step(max(abs(uw.x - .5), abs(uw.y - .5)), .499), shade = mix(1., texture(uWoods, uw).r, inWoods); shade = mix(shade, 1. - .8 * smoothstep(.1, .5, wood) * (1. - away), 1. - inWoods); shade = mix(shade, 1., away);
  float sun = cov.r * shade, open = cov.g * mix(1., .45, smoothstep(.15, .7, wood) * (1. - away)); vec3 L = uSunDir;
  float nl = max((dot(n, L) + wrap) / (1. + wrap), 0.) * smoothstep(-.12, .1, dot(N, L));
  vec3 side = skyRadiance(normalize(n + vec3(0., .55, 0.))), amb = mix(uSkyColor, side, .5);
  float lit = covB.r * max(dot(normalize(vec3(nB.x, .8, nB.y)), L), 0.);
  vec3 bounce = mean * (uSunColor / TG_PI * lit + uSkyColor * covB.g) * (1. - .72 * open) * .9;
  vec3 c = alb * (uSunColor / TG_PI * nl * sun * mix(1., cav, .35) + (amb * open + bounce) * cav);
  if (gloss > .01){ vec3 H = normalize(L + V); float f = .02 + .98 * pow(clamp(1. - dot(V, H), 0., 1.), 5.); c += gloss * uSunColor * sun * nl * f * pow(max(dot(n, H), 0.), 18.) * .55; }
  if (wet > .01) c += wet * (.02 + .98 * pow(clamp(1. - V.y, 0., 1.), 5.)) * skyRadiance(reflect(-V, vec3(0., 1., 0.)));
  o = vec4(applyAir(c, wp), 1.);
}`;

class Terrain implements Layer {
  readonly name = 'terrain'; readonly stage = 'opaque' as const; readonly zones: readonly Zone[] = LAND_ZONES; readonly object = new THREE.Group();
  private readonly data = new Float32Array(MAX * 4);
  private readonly attr = new THREE.InstancedBufferAttribute(this.data, 4).setUsage(THREE.DynamicDrawUsage);
  private readonly geo = new THREE.InstancedBufferGeometry();
  private readonly white = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
  private readonly mats = new Map<LandZone, THREE.ShaderMaterial>();
  private readonly mesh: THREE.Mesh;
  private readonly bounds = new Map<LandZone, { lo: Float32Array[]; hi: Float32Array[] }>();
  private readonly eye = new THREE.Vector3(); private readonly frustum = new THREE.Frustum(); private readonly box = new THREE.Box3();
  private readonly list: number[][] = [];
  private readonly mat4 = new THREE.Matrix4();

  constructor(private readonly engine: Engine) {
    const v: number[] = [], ix: number[] = [], n = GRID + 1;
    for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) v.push(i, 0, j);
    for (let j = 0; j < GRID; j++) for (let i = 0; i < GRID; i++) { const a = j * n + i, b = a + 1, c = a + n, d = c + 1; if ((i + j) & 1) ix.push(a, c, b, b, c, d); else ix.push(a, c, d, a, d, b); }
    this.white.needsUpdate = true;
    this.geo.setAttribute('position', new THREE.Float32BufferAttribute(v, 3)); this.geo.setIndex(ix); this.geo.setAttribute('aPatch', this.attr); this.geo.instanceCount = 0;
    this.mesh = new THREE.Mesh(this.geo, new THREE.MeshBasicMaterial()); this.mesh.frustumCulled = false; this.object.add(this.mesh);
  }

  async init(f: Frame): Promise<void> {
    await useLand(f); this.field = airfield(this.engine.shared, f.renderer); this.object.add(this.field.object);
    const cam = new THREE.Camera();
    await Promise.all(LAND_ZONES.map((z) => { const s = new THREE.Scene(), m = new THREE.Mesh(this.geo, this.material(z)); m.frustumCulled = false; s.add(m); return f.renderer.compileAsync(s, cam); }));
  }

  private material(zone: LandZone): THREE.ShaderMaterial {
    let m = this.mats.get(zone);
    if (!m) {
      const u: Record<string, THREE.IUniform> = { ...this.engine.shared, uDet: { value: detail(this.engine.renderer) }, uEye: { value: this.eye }, uReach: { value: 3.7 }, uField: { value: new THREE.Vector4(0, -1200, 200, 1640) }, uTown: { value: zone === 'city' ? new THREE.Vector4(-2700, -6950, 3560, 8650) : new THREE.Vector4(0, 1e6, 1, 1) }, uTreeEnd: { value: 5000 }, uWoods: { value: this.white } };
      for (const k of ['uHFar', 'uHNear', 'uNFar', 'uNNear', 'uCFar', 'uCNear', 'uSFar', 'uSNear']) u[k] = { value: null };
      m = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: VERT, fragmentShader: FRAG, toneMapped: false, defines: { ZONE: LAND_ZONES.indexOf(zone) }, uniforms: u });
      this.mats.set(zone, m);
    }
    return m;
  }

  /** Lowest and highest ground per square, halved again and again, for leaving out what the camera cannot see. */
  private settle(zone: LandZone): { lo: Float32Array[]; hi: Float32Array[] } {
    let r = this.bounds.get(zone); if (r) return r;
    const g = land(zone), u = this.material(zone).uniforms, lo = [g.cpu.far], hi = [g.cpu.far];
    ['H', 'N', 'C', 'S'].forEach((k, i) => { const t = [g.height, g.normal, g.cover, g.soil][i]!; u[`u${k}Far`]!.value = t[0]; u[`u${k}Near`]!.value = t[1]; });
    for (let s = 256; s >= 1; s >>= 1) {
      const a = lo[lo.length - 1]!, b = hi[hi.length - 1]!, p = s * 2, x = new Float32Array(s * s), y = new Float32Array(s * s);
      for (let j = 0; j < s; j++) for (let i = 0; i < s; i++) { const k = 2 * j * p + 2 * i; x[j * s + i] = Math.min(a[k]!, a[k + 1]!, a[k + p]!, a[k + p + 1]!); y[j * s + i] = Math.max(b[k]!, b[k + 1]!, b[k + p]!, b[k + p + 1]!); }
      lo.push(x); hi.push(y);
    }
    r = { lo, hi }; this.bounds.set(zone, r); return r;
  }

  private field!: ReturnType<typeof airfield>;

  private distance(x: number, z: number, s: number): number {
    const dx = Math.max(x - this.eye.x, this.eye.x - x - s, 0), dz = Math.max(z - this.eye.z, this.eye.z - z - s, 0); return Math.hypot(dx, dz, this.eye.y);
  }
  private emit(x: number, z: number, s: number, b: { lo: Float32Array[]; hi: Float32Array[] }): void {
    const l = Math.max(0, Math.min(9, Math.ceil(Math.log2(s / 128)))), n = 512 >> l, c = 128 << l; let lo = 1e9, hi = -1e9;
    const i0 = Math.floor((x - FAR.x) / c), j0 = Math.floor((z - FAR.z) / c);
    for (let j = j0 - 1; j <= j0 + 1; j++) for (let i = i0 - 1; i <= i0 + 1; i++) { const k = Math.min(Math.max(j, 0), n - 1) * n + Math.min(Math.max(i, 0), n - 1); lo = Math.min(lo, b.lo[l]![k]!); hi = Math.max(hi, b.hi[l]![k]!); }
    this.box.min.set(x, lo - 80, z); this.box.max.set(x + s, hi + 80, z + s);
    if (this.frustum.intersectsBox(this.box)) this.list.push([x, z, s, this.distance(x, z, s)]);
  }
  private visit(x: number, z: number, level: number, reach: number, b: { lo: Float32Array[]; hi: Float32Array[] }): void {
    const s = CELL * GRID * 2 * 2 ** level, h = s / 2;
    for (const [i, j] of [[0, 0], [1, 0], [0, 1], [1, 1]] as const) {
      const cx = x + i * h, cz = z + j * h;
      if (level > 0 && this.distance(cx, cz, h) < reach * h) this.visit(cx, cz, level - 1, reach, b); else this.emit(cx, cz, h, b);
    }
  }

  update(f: Frame): void {
    if (!isLand(f.zone)) return;
    land(f.zone); const m = this.material(f.zone), b = this.settle(f.zone), c = f.camera.position, reach = REACH[f.quality.tier]!;
    this.mesh.material = m; this.eye.set(c.x, Math.max(0, c.y - heightAt(f.zone, c.x, c.z)), c.z); m.uniforms.uReach!.value = reach; m.uniforms.uWoods!.value = land(f.zone).woods ?? this.white; m.uniforms.uTreeEnd!.value = TREE_END[f.quality.tier]!;
    this.frustum.setFromProjectionMatrix(this.mat4.multiplyMatrices(f.camera.projectionMatrix, f.camera.matrixWorldInverse));
    this.field.uniforms.uCNear!.value = land(f.zone).cover[1]; this.field.uniforms.uNight!.value = 1 - THREE.MathUtils.smoothstep(f.light.sunDir.y, 0.02, 0.16);
    this.list.length = 0; this.visit(FAR.x, FAR.z, LEVELS - 1, reach, b);
    this.list.sort((p, q) => p[3]! - q[3]!); const n = Math.min(this.list.length, MAX);
    for (let i = 0; i < n; i++) this.data.set(this.list[i]!.slice(0, 3), i * 4);
    this.attr.clearUpdateRanges(); this.attr.addUpdateRange(0, n * 4); this.attr.needsUpdate = true; this.geo.instanceCount = n;
  }
}

export const create = (engine: Engine): Layer => new Terrain(engine);
