import * as THREE from 'three';
import type { Engine } from '../engine/engine';
import { COMMON } from '../engine/glsl';
import { Pass } from '../engine/pass';
import type { Frame, Layer, Zone } from '../engine/types';
import { land, LAND_GLSL, type LandZone, NOISE, useLand, WOODS } from './_landfield';
import { cards, picture, SPAN, STEP, treeGeometry, TURNS, VARIANTS, VIEWS } from './_landtrees';

type Wooded = 'ridge' | 'valley';
/** Trees stand in squares. Inside a square they are in random order, so drawing only the first part of the list thins a wood evenly. */
interface Square { x0: number; z0: number; x1: number; z1: number; lo: number; hi: number; at: number; n: number; d: number }
interface Wood { trees: Float32Array; squares: Square[]; inner: number; shade: THREE.WebGLRenderTarget | null; sun: string }

const MAX = [36000, 90000, 150000], END = [3400, 4600, 5600], MESH = [90, 170, 230], NEAR_MAX = 900;
const COLS = VARIANTS * TURNS;

const PLACE = (zone: Wooded): string => `${NOISE}${LAND_GLSL} uniform sampler2D uCNear; uniform vec4 uGrid; uniform float uHole;
void main(){
  ivec2 c = ivec2(gl_FragCoord.xy); int s = int(uGrid.w); vec2 r = cellRand(c + s), q = cellRand(c * 3 + 911 + s), t = cellRand(c.yx * 5 - 377 + s); vec2 p = uGrid.xy + (vec2(c) + .04 + .92 * r) * uGrid.z; o = vec4(0., 0., 0., -1.);
  if (abs(p.x) < uHole || (abs(p.x) < 330. && p.y > -1850. && p.y < 60.)) return;            // hangars stand here
  float g = bilin(uCNear, (p - NEAR_R.xy) / NEAR_R.zw).b, age = .5 + .5 * gn(p / 260. + 3.), h = landHeight(p), h2 = landHeight(p + vec2(6., 0.)), h3 = landHeight(p + vec2(0., 6.)), steep = length(vec2(h2 - h, h3 - h)) / 6.;
  float lone = step(230., abs(p.x)) * smoothstep(.1, .5, gn(p / 330. + 40.)) * .035 * smoothstep(1.2, .5, steep);
  ${zone === 'valley' ? 'lone *= smoothstep(1.2, 2.2, h) * 1.6;' : 'lone *= smoothstep(1000., 700., h);'}
  if (q.x > max(smoothstep(.06, .7, g) * .95, lone) || steep > 1.35) return;
  float tall = mix(12., 27., pow(t.x, .8)) * mix(.7, 1.15, age) * mix(.62, 1., smoothstep(.1, .8, g)), v;
  ${zone === 'valley'
    ? 'float leaf = clamp(.42 + 1.1 * gn(p / 540. + 8.) + .5 * gn(p / 130.) - (h - 70.) / 420., .03, .93); if (q.y < leaf){ v = t.y < .6 ? 4. : 5.; tall *= mix(.62, .85, t.y); } else v = t.y < .36 ? 0. : t.y < .7 ? 1. : t.y < .88 ? 2. : 3.;'
    : 'v = t.y < .4 ? 0. : t.y < .66 ? 1. : t.y < .93 ? 2. : 3.; tall *= mix(1., .55, smoothstep(520., 900., h));'}
  o = vec4(p.x, h - .015 * tall - .25 * steep, p.y, v + floor(tall * 4.) * 8.);
}`;

const UNPACK = /* glsl */ `
in vec4 aTree; uniform float uEnd, uMesh; uniform sampler2D uCNear;
const vec4 NEAR_Q = vec4(-6144., -26624., 12288., 32768.);
/** Share of the trees still standing at a distance. The rest hand over to the ground's own tree-top colour. */
float keep(float d){ float k = d / uEnd; return mix(1., .42, smoothstep(.3, .85, k)) * smoothstep(1., .82, k); }
/** Neighbours share a colour: one soil, one week of autumn. */
float drift(vec2 p, float r){ float n = .5 + .28 * sin(p.x * .021 + 1.7 * sin(p.y * .013)) + .22 * sin(p.y * .027 + 2.1 * sin(p.x * .009 + 2.)); return clamp(mix(n, r, .42), 0., .999); }
float near(float rank){ return uMesh * (.82 + .3 * rank); }
`;
const SHADE = /* glsl */ `
/** y: height within the tree. deep: 0 inside the crown, 1 at its skin. thick: how closely the neighbours stand. */
vec3 treeShade(vec3 alb, vec3 n, float deep, float y, vec2 light, float thick, vec3 V, float leaf){
  float among = mix(1., smoothstep(.12, .95, y), thick * .92), skin = smoothstep(.05, .75, deep), nl = max((dot(n, uSunDir) + .22) / 1.22, 0.);
  float through = pow(max(dot(-V, uSunDir), 0.), 3.) * (.35 + .65 * skin);
  vec3 c = uSunColor / TG_PI * light.x * among * (alb * nl * skin + alb * vec3(1.5, 1.35, .5) * through * mix(.55, 1.1, leaf));
  vec3 amb = mix(uSkyColor, skyRadiance(normalize(n + vec3(0., .7, 0.))), .5) * (.35 + .65 * clamp(n.y * .5 + .6, 0., 1.));
  return c + alb * amb * light.y * mix(.3, 1., deep) * mix(1., .25 + .75 * y, thick); }
vec3 treeColour(float variant, float rnd, float tone, float bark, float zone){
  vec3 dark = vec3(.018, .031, .015), light = vec3(.042, .06, .024); if (variant > .5 && variant < 1.5) light = vec3(.036, .058, .036); if (variant > 1.5 && variant < 2.5){ if (zone < .5){ dark = vec3(.05, .042, .013); light = vec3(.105, .075, .02); } } if (variant > 2.5) light = vec3(.05, .066, .03);
  if (variant > 3.5){ dark = vec3(.03, .046, .01); light = mix(vec3(.055, .085, .02), vec3(.13, .098, .02), smoothstep(.55, .95, rnd)); }
  vec3 c = mix(dark, light, clamp(rnd * .9 + .1, 0., 1.)) * mix(.55, 1.45, tone); return mix(c, vec3(.075, .06, .048), bark); }
`;

const FAR_VERT = /* glsl */ `${COMMON}${UNPACK}
uniform float uZone; out vec4 vUv; out vec3 vR, vU, vF; out vec4 vAir; out vec3 vLight; flat out vec3 vKind; out float vY; out vec3 vTo;
void main(){
  float rank = fract(aTree.w), code = floor(aTree.w), variant = mod(code, 8.), tall = floor(code / 8.) * .25; vec3 mid = aTree.xyz + vec3(0., .5 * tall, 0.), to = uCamPos - mid; float d = length(to); to /= d;
  float k = keep(d), size = clamp((k - rank) * 9., 0., 1.); if (d < near(rank)) size = 0.;
  vec3 r = normalize(cross(vec3(0., 1., 0.), to)), u = cross(to, r); vec2 q = position.xy; float slim = variant > 3.5 ? .64 : .44, rnd = fract(rank * 37.7 + aTree.x * .137);
  float broad = 1. + .28 * (1. - k), e = clamp(degrees(asin(clamp(to.y, 0., 1.))) / ${STEP.toFixed(1)}, 0., ${(VIEWS - 1).toFixed(1)}), top = mix(1., .72, smoothstep(2., 5., e));
  vec3 wp = mid + (r * q.x * slim * broad + u * q.y * top) * tall * ${SPAN.toFixed(3)} * size; wp += r * sin(uTime * 1.3 + aTree.x * .11 + aTree.z * .07) * (q.y + .5) * tall * .006;
  float col = variant * ${TURNS.toFixed(1)} + floor(rnd * ${TURNS.toFixed(1)}), flip = fract(rnd * 13.) < .5 ? -1. : 1.; vec2 cell = vec2((col + .5 + q.x * slim * flip) / ${COLS.toFixed(1)}, .5 + q.y * top);
  float e0 = min(floor(e), ${(VIEWS - 2).toFixed(1)}); vUv = vec4(cell.x, (e0 + cell.y) / ${VIEWS.toFixed(1)}, 1. / ${VIEWS.toFixed(1)}, clamp((e - e0 - .25) * 2., 0., 1.));
  vR = r * flip; vU = u; vF = to; vTo = to; vec4 cv = textureLod(uCNear, (aTree.xz - NEAR_Q.xy) / NEAR_Q.zw, 0.); vLight = vec3(cv.rg, cv.b * smoothstep(0., .5, cv.b)); vKind = vec3(variant, drift(aTree.xz, fract(rnd * 7.3)), uZone); vY = .5 + q.y * top * ${SPAN.toFixed(3)} * u.y + .0;
  vAir = airlight(wp); gl_Position = projectionMatrix * viewMatrix * vec4(wp, 1.); if (size <= 0.) gl_Position = vec4(2., 2., 2., 1.);
}`;
const FAR_FRAG = /* glsl */ `precision highp float; precision highp int;
${COMMON}${SHADE}
uniform sampler2D uLook, uNorm; uniform float uSoft; in vec4 vUv; in vec3 vR, vU, vF; in vec4 vAir; in vec3 vLight; flat in vec3 vKind; in float vY; in vec3 vTo; layout(location = 0) out vec4 o;
void main(){
  vec4 a = texture(uLook, vUv.xy), b = texture(uLook, vUv.xy + vec2(0., vUv.z)); vec4 t = mix(a, b, vUv.w); if (t.a < .06) discard;
  vec4 n = texture(uNorm, vUv.xy + vec2(0., vUv.w > .5 ? vUv.z : 0.)); t.rgb /= t.a; vec3 nn = n.xyz / max(n.a, .02) * 2. - 1.; nn = normalize(vR * nn.x + vU * nn.y + vF * nn.z);
  vec2 px = fwidth(vUv.xy) * vec2(${(COLS * 160).toFixed(1)}, ${(VIEWS * 160).toFixed(1)}); float small = clamp(max(px.x, px.y) - .6, 0., 1.), hard = clamp((t.a - .42) / max(fwidth(t.a), .02) + .5, 0., 1.);
  float cover = mix(hard, min(t.a * 1.25, 1.), small); if (cover < mix(.25 + .5 * textureLod(uBlue, gl_FragCoord.xy / 64., 0.).r, .04, uSoft)) discard;
  vec3 c = treeShade(treeColour(vKind.x, vKind.y, t.r, t.g, vKind.z), nn, t.b, clamp(vY, 0., 1.), vLight.xy, vLight.z, vTo, step(3.5, vKind.x));
  o = vec4(c * vAir.a + vAir.rgb, cover);
}`;

/** One dark strip per tree on the ground, cut out with the tree's own outline as the sun sees it. */
const SHADOW_VERT = /* glsl */ `${LAND_GLSL} in vec4 aTree; uniform vec3 uSun; out vec2 vUv;
void main(){
  float rank = fract(aTree.w), code = floor(aTree.w), variant = mod(code, 8.), tall = floor(code / 8.) * .25, rnd = fract(rank * 37.7 + aTree.x * .137), flat_ = length(uSun.xz), t = uSun.y / flat_; vec2 d = -uSun.xz / flat_, side = vec2(-d.y, d.x), b = aTree.xz;
  float s0 = min(.6 * tall / t, 60.), rise = (landHeight(b + d * s0) - landHeight(b)) / s0, len = min(tall / max(t + rise, .07), 190.), slim = variant > 3.5 ? .64 : .44, e = clamp(degrees(asin(uSun.y)) / ${STEP.toFixed(1)}, 0., ${(VIEWS - 1).toFixed(1)});
  vec2 p = b + d * (position.y + .46) * len * ${SPAN.toFixed(3)} + side * position.x * max(slim * tall * ${SPAN.toFixed(3)}, 3.5);
  float col = variant * ${TURNS.toFixed(1)} + floor(rnd * ${TURNS.toFixed(1)}); vUv = vec2((col + .5 + position.x * slim) / ${COLS.toFixed(1)}, (floor(e + .5) + .5 + position.y) / ${VIEWS.toFixed(1)});
  gl_Position = vec4((p - vec2(${WOODS[0].toFixed(1)}, ${WOODS[1].toFixed(1)})) / vec2(${WOODS[2].toFixed(1)}, ${WOODS[3].toFixed(1)}) * 2. - 1., 0., 1.);
}`;
const SHADOW_FRAG = 'precision highp float; uniform sampler2D uLook; in vec2 vUv; layout(location = 0) out vec4 o; void main(){ o = vec4(vec3(1. - .93 * clamp(textureLod(uLook, vUv, 2.).a * 1.3, 0., 1.)), 1.); }';

const MESH_VERT = /* glsl */ `${COMMON}${UNPACK}
in vec3 aInfo; uniform float uZone; out vec3 vN, vW, vLight; out vec2 vUv; out vec4 vInfo; flat out vec3 vKind;
void main(){
  float rank = fract(aTree.w), code = floor(aTree.w), variant = mod(code, 8.), tall = floor(code / 8.) * .25, rnd = fract(rank * 37.7 + aTree.x * .137), a = rnd * 6.2831853, c = cos(a), s = sin(a);
  vec3 p = position * tall; p.xz = mat2(c, s, -s, c) * p.xz; vec3 n = normal; n.xz = mat2(c, s, -s, c) * n.xz;
  float ph = uTime * 1.3 + aTree.x * .11 + aTree.z * .07; p.xz += vec2(sin(ph), cos(ph * .83)) * position.y * position.y * tall * .012 + vec2(.0, sin(uTime * 4.1 + position.x * 40. + rnd * 9.)) * aInfo.z * tall * .004;
  vW = aTree.xyz + p; vN = n; vUv = uv; vInfo = vec4(aInfo, position.y); vKind = vec3(variant, drift(aTree.xz, fract(rnd * 7.3)), uZone); vec4 cv = textureLod(uCNear, (aTree.xz - NEAR_Q.xy) / NEAR_Q.zw, 0.); vLight = vec3(cv.rg, cv.b * smoothstep(0., .5, cv.b));
  gl_Position = projectionMatrix * viewMatrix * vec4(vW, 1.); if (length(uCamPos - aTree.xyz - vec3(0., .5 * tall, 0.)) >= near(rank)) gl_Position = vec4(2., 2., 2., 1.);
}`;
const MESH_FRAG = /* glsl */ `precision highp float; precision highp int;
${COMMON}${SHADE}
uniform sampler2D uCards; uniform float uSoft; in vec3 vN, vW, vLight; in vec2 vUv; in vec4 vInfo; flat in vec3 vKind; layout(location = 0) out vec4 o;
void main(){
  vec4 t = vec4(.5, 0., 0., 1.); if (vInfo.y < .5) t = texture(uCards, vUv); if (t.a < .08) discard; float cover = clamp((t.a - .4) / max(fwidth(t.a), .02) + .5, 0., 1.); if (cover < mix(.5, .05, uSoft)) discard;
  vec3 V = normalize(uCamPos - vW); vec3 c = treeShade(treeColour(vKind.x, vKind.y, t.r / t.a, vInfo.y, vKind.z), normalize(vN), vInfo.x, vInfo.w, vLight.xy, vLight.z, V, step(3.5, vKind.x)); o = vec4(applyAir(c, vW), cover);
}`;

class Foliage implements Layer {
  readonly name = 'foliage'; readonly stage = 'opaque' as const; readonly zones: readonly Zone[] = ['ridge', 'valley']; readonly object = new THREE.Group();
  private readonly woods = new Map<Wooded, Wood>();
  private readonly place = new Map<Wooded, Pass>();
  private readonly pu: Record<string, THREE.IUniform> = { uHFar: { value: null }, uHNear: { value: null }, uCNear: { value: null }, uGrid: { value: new THREE.Vector4() }, uHole: { value: 0 } };
  private readonly u: Record<string, THREE.IUniform> = { uEnd: { value: 5000 }, uMesh: { value: 200 }, uCNear: { value: null }, uZone: { value: 0 }, uSoft: { value: 1 }, uLook: { value: null }, uNorm: { value: null }, uCards: { value: null } };
  private far!: THREE.InstancedBufferAttribute; private farGeo!: THREE.InstancedBufferGeometry;
  private readonly near: { attr: THREE.InstancedBufferAttribute; geo: THREE.InstancedBufferGeometry }[] = [];
  private last = ''; private readonly frustum = new THREE.Frustum(); private readonly box = new THREE.Box3(); private readonly m = new THREE.Matrix4();

  constructor(private readonly engine: Engine) {}

  async init(f: Frame): Promise<void> {
    const r = f.renderer; await useLand(f);
    const sheet = cards(), geos = Array.from({ length: VARIANTS }, (_, i) => treeGeometry(i)), pics = picture(r, geos, sheet);
    this.u.uLook!.value = pics.look; this.u.uNorm!.value = pics.normal; this.u.uCards!.value = sheet;
    const uniforms = { ...this.engine.shared, ...this.u };
    const quad = this.farGeo = new THREE.InstancedBufferGeometry(); quad.setAttribute('position', new THREE.Float32BufferAttribute([-0.5, -0.5, 0, 0.5, -0.5, 0, -0.5, 0.5, 0, 0.5, 0.5, 0], 3)); quad.setIndex([0, 1, 2, 2, 1, 3]);
    this.far = new THREE.InstancedBufferAttribute(new Float32Array(MAX[2]! * 4), 4).setUsage(THREE.DynamicDrawUsage); quad.setAttribute('aTree', this.far); quad.instanceCount = 0;
    const farMat = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: FAR_VERT, fragmentShader: FAR_FRAG, uniforms, toneMapped: false });
    const nearMat = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: MESH_VERT, fragmentShader: MESH_FRAG, uniforms, toneMapped: false, side: THREE.DoubleSide }); this.leaves = [farMat, nearMat];
    this.shadowMat = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: SHADOW_VERT, fragmentShader: SHADOW_FRAG, uniforms: { uHFar: { value: null }, uHNear: { value: null }, uSun: { value: new THREE.Vector3(0, 1, 0) }, uLook: this.u.uLook! }, depthTest: false, depthWrite: false, transparent: true, blending: THREE.CustomBlending, blendSrc: THREE.DstColorFactor, blendDst: THREE.ZeroFactor, toneMapped: false, side: THREE.DoubleSide });
    geos.forEach((g) => {
      const geo = new THREE.InstancedBufferGeometry(); for (const k of ['position', 'normal', 'uv', 'aInfo']) geo.setAttribute(k, g.getAttribute(k)); geo.setIndex(g.getIndex());
      const attr = new THREE.InstancedBufferAttribute(new Float32Array(NEAR_MAX * 4), 4).setUsage(THREE.DynamicDrawUsage); geo.setAttribute('aTree', attr); geo.instanceCount = 0; this.near.push({ attr, geo });
      const mesh = new THREE.Mesh(geo, nearMat); mesh.frustumCulled = false; this.object.add(mesh);
    });
    const mesh = new THREE.Mesh(quad, farMat); mesh.frustumCulled = false; mesh.renderOrder = 1; this.object.add(mesh);
    for (const z of ['ridge', 'valley'] as const) this.place.set(z, new Pass(PLACE(z), this.pu));
    const cam = new THREE.Camera(); await Promise.all([...this.place.values()].map((p) => r.compileAsync(p['scene'], cam)).concat(r.compileAsync(this.object, cam)));
  }

  /** The graphics card decides where trees stand; the list is read back once and sorted into squares. */
  private plant(zone: Wooded): Wood {
    const g = land(zone), r = this.engine.renderer, back = r.getRenderTarget(), u = this.pu, squares: Square[] = [], S = 32; let total = 0, inner = 0;
    u.uHFar!.value = g.height[0]; u.uHNear!.value = g.height[1]; u.uCNear!.value = g.cover[1];
    const parts: Float32Array[] = [];
    for (const [x0, cell, nx, nz, hole, seed] of [[-1536, 8, 384, 3360, 0, 3], [-4608, 14.4, 640, 1856, 1536, 77]] as const) {
      const t = new THREE.WebGLRenderTarget(nx, nz, { format: THREE.RGBAFormat, type: THREE.FloatType, depthBuffer: false, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter }), z0 = -21700;
      (u.uGrid!.value as THREE.Vector4).set(x0, z0, cell, seed); u.uHole!.value = hole; this.place.get(zone)!.render(r, t);
      const px = new Float32Array(nx * nz * 4); r.readRenderTargetPixels(t, 0, 0, nx, nz, px); t.dispose();
      for (let cz = 0; cz < nz; cz += S) for (let cx = 0; cx < nx; cx += S) {
        const mine: number[] = []; let lo = 1e9, hi = -1e9;
        for (let j = cz; j < cz + S; j++) for (let i = cx; i < cx + S; i++) { const k = (j * nx + i) * 4; if (px[k + 3]! >= 0) { mine.push(k); lo = Math.min(lo, px[k + 1]!); hi = Math.max(hi, px[k + 1]!); } }
        if (!mine.length) continue;
        let s = (cz * 7919 + cx * 104729 + 1) | 0; for (let i = mine.length - 1; i > 0; i--) { s = (Math.imul(s, 1103515245) + 12345) & 0x7fffffff; const j = s % (i + 1); [mine[i], mine[j]] = [mine[j]!, mine[i]!]; }
        const a = new Float32Array(mine.length * 4); mine.forEach((k, i) => { a.set(px.subarray(k, k + 4), i * 4); a[i * 4 + 3]! += ((i + 0.5) / mine.length) * 0.98 + 0.01; });
        parts.push(a); squares.push({ x0: x0 + cx * cell, z0: z0 + cz * cell, x1: x0 + (cx + S) * cell, z1: z0 + (cz + S) * cell, lo, hi: hi + 32, at: total, n: mine.length, d: 0 }); total += mine.length;
      }
      if (!hole) inner = total;
    }
    r.setRenderTarget(back);
    const trees = new Float32Array(total * 4); let at = 0; for (const a of parts) { trees.set(a, at); at += a.length; }
    return { trees, squares, inner, shade: null, sun: '' };
  }

  /** Draws every tree's shadow into one long map that the ground reads. Repeated only when the sun moves. */
  private shadows(zone: Wooded, w: Wood, f: Frame): void {
    const g = land(zone), key = g.sunKey, r = f.renderer; if (w.sun === key && g.woods) return;
    w.sun = key; const k = f.quality.tier === 2 ? 2.7 : f.quality.tier === 1 ? 3.6 : 6, max = r.capabilities.maxTextureSize;
    w.shade ??= new THREE.WebGLRenderTarget(Math.round(WOODS[2] / k), Math.min(max, Math.round(WOODS[3] / k)), { format: THREE.RedFormat, type: THREE.UnsignedByteType, depthBuffer: false, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: true });
    w.shade.texture.anisotropy = 8; const u = this.shadowMat.uniforms; u.uHFar!.value = g.height[0]; u.uHNear!.value = g.height[1]; u.uSun!.value.copy(f.light.sunDir);
    const geo = new THREE.InstancedBufferGeometry(); geo.setAttribute('position', this.farGeo.getAttribute('position')); geo.setIndex(this.farGeo.getIndex()); geo.setAttribute('aTree', new THREE.InstancedBufferAttribute(w.trees.subarray(0, w.inner * 4), 4)); geo.instanceCount = w.inner;
    const mesh = new THREE.Mesh(geo, this.shadowMat), scene = new THREE.Scene(), back = r.getRenderTarget(); mesh.frustumCulled = false; scene.add(mesh); r.setClearColor(0xffffff, 1); r.setRenderTarget(w.shade); r.clear(); r.render(scene, new THREE.Camera()); r.setRenderTarget(back); r.setClearColor(0, 1); geo.dispose(); g.woods = w.shade.texture;
  }
  private shadowMat!: THREE.ShaderMaterial; private leaves: THREE.ShaderMaterial[] = [];

  /** Plants a zone ahead of time. Its ground must be ready. */
  prepare(zone: Wooded): void { if (!this.woods.has(zone)) { this.woods.set(zone, this.plant(zone)); this.last = ''; } }

  update(f: Frame): void {
    const zone = f.zone as LandZone as Wooded, tier = f.quality.tier; this.prepare(zone); const w = this.woods.get(zone)!;
    this.shadows(zone, w, f);
    for (const m of this.leaves) m.alphaToCoverage = f.quality.msaa > 0; this.u.uSoft!.value = f.quality.msaa > 0 ? 1 : 0;
    const u = this.u, c = f.camera.position, end = END[tier]!, mesh = MESH[tier]!, max = MAX[tier]!;
    u.uCNear!.value = land(zone).cover[1]; u.uZone!.value = zone === 'ridge' ? 0 : 1; u.uEnd!.value = end; u.uMesh!.value = mesh;
    this.frustum.setFromProjectionMatrix(this.m.multiplyMatrices(f.camera.projectionMatrix, f.camera.matrixWorldInverse));
    const seen: Square[] = [];
    for (const s of w.squares) {
      const dx = Math.max(s.x0 - c.x, c.x - s.x1, 0), dz = Math.max(s.z0 - c.z, c.z - s.z1, 0), dy = Math.max(c.y - s.hi, s.lo - c.y, 0); s.d = Math.hypot(dx, dy, dz); if (s.d > end) continue;
      this.box.min.set(s.x0 - 8, s.lo - 5, s.z0 - 8); this.box.max.set(s.x1 + 8, s.hi, s.z1 + 8); if (this.frustum.intersectsBox(this.box)) seen.push(s);
    }
    seen.sort((a, b) => a.d - b.d);
    const smooth = THREE.MathUtils.smoothstep, keep = (d: number): number => { const k = d / end; return THREE.MathUtils.lerp(1, 0.42, smooth(k, 0.3, 0.85)) * (1 - smooth(k, 0.82, 1)); };
    let key: string = zone, n = 0; const take: [number, number][] = [];
    for (const s of seen) { const q = Math.min(max - n, Math.ceil(s.n * Math.min(1, keep(s.d) + 0.01))); if (q <= 0) continue; take.push([s.at, q]); n += q; key += `${s.at}:${q}`; }
    if (key !== this.last) {
      this.last = key; const a = this.far.array as Float32Array; let k = 0;
      for (const [at, q] of take) { a.set(w.trees.subarray(at * 4, (at + q) * 4), k); k += q * 4; }
      this.far.clearUpdateRanges(); this.far.addUpdateRange(0, n * 4); this.far.needsUpdate = true; this.farGeo.instanceCount = n;
    }
    const fill = this.near.map(() => 0);
    for (const s of seen) {
      if (s.d > mesh * 1.15) break;
      for (let i = s.at * 4, e = (s.at + s.n) * 4; i < e; i += 4) {
        const t = w.trees, dx = t[i]! - c.x, dy = t[i + 1]! + 8 - c.y, dz = t[i + 2]! - c.z, r = mesh * 1.15 + 12; if (dx * dx + dy * dy + dz * dz > r * r) continue;
        const v = Math.floor(t[i + 3]!) % 8, k = fill[v]!; if (k >= NEAR_MAX) continue; (this.near[v]!.attr.array as Float32Array).set(t.subarray(i, i + 4), k * 4); fill[v] = k + 1;
      }
    }
    this.near.forEach((g, v) => { const k = fill[v]!; g.geo.instanceCount = k; if (k) { g.attr.clearUpdateRanges(); g.attr.addUpdateRange(0, k * 4); g.attr.needsUpdate = true; } });
  }
}

let live: Foliage | undefined;
export const create = (engine: Engine): Layer => (live = new Foliage(engine));
/** Used by _landready.ts. */
export const prepareTrees = (zone: Zone): void => { if (zone === 'ridge' || zone === 'valley') live?.prepare(zone); };
