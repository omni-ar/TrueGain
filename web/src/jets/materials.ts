import * as THREE from 'three';
import type { Engine } from '../engine/engine';
import { hazed } from '../engine/engine';
import { COMMON } from '../engine/glsl';
import { hdrTarget, Pass } from '../engine/pass';
import type { Shared } from '../engine/types';
import type { V3 } from './geo';
import { REACH, type Sheet } from './sheet';

export const BONES = 28;

/** How one aircraft's skin looks. Lengths in metres, colours linear or as CSS strings. */
export interface Style {
  /** Bare metal: two shades that panels vary between, and the odd panel of another alloy. */
  metal: [string, string, string]; metalRough: [number, number];
  /** Second camouflage colour and the size of its patches (0 = none), and how far it may cover the belly. */
  camo?: string; camoSize?: number; camoBelly?: string; camoLine?: number;
  paintRough: [number, number]; paintMetal?: number; clearcoat?: number;
  /** 0..1 amounts. */
  wear: number; grime: number; oil: number; wavy: number; tape?: number; joint?: number; fade?: number; panelTone?: number;
  /** Where the skin has been cooked: from station a to b, within `r` metres of (|x|, y). */
  heat?: { x: number; y: number; r: number; a: number; b: number };
}

const col = (c: string): THREE.Color => new THREE.Color(c);

/** One tiling noise texture for all skins: r broad blotches, g finer blotches, b streaks along u, a scratches and specks. */
let noise: THREE.Texture | undefined;
function noiseTexture(engine: Engine): THREE.Texture {
  if (noise) return noise;
  const t = new THREE.WebGLRenderTarget(512, 512, { type: THREE.UnsignedByteType, format: THREE.RGBAFormat, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false, anisotropy: 4 });
  const p = new Pass(`
    float h(vec2 p, vec2 n, float s){ p = mod(p, n); vec3 q = fract(vec3(p.xyx + s) * .1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
    float v(vec2 p, vec2 n, float s){ vec2 i = floor(p), f = fract(p); f = f * f * f * (f * (f * 6. - 15.) + 10.); return mix(mix(h(i, n, s), h(i + vec2(1, 0), n, s), f.x), mix(h(i + vec2(0, 1), n, s), h(i + vec2(1), n, s), f.x), f.y); }
    float fb(vec2 u, vec2 n, float s, float g){ float a = .5, r = 0., w = 0.; for (int i = 0; i < 6; i++){ r += a * v(u * n, n, s + float(i) * 17.); w += a; a *= g; n *= 2.; } return r / w; }
    void main(){ vec2 u = vUv; float a = fb(u, vec2(4.), 3., .55), b = fb(u, vec2(16.), 31., .6), c = fb(u, vec2(3., 48.), 57., .62), d = 0.;
      for (int k = 0; k < 3; k++){ float s = float(k) * 9.; vec2 w = u * vec2(10., 90.) + float(k) * vec2(0., 0.); float l = v(u * vec2(7., 160.), vec2(7., 160.), 90. + s); d = max(d, smoothstep(.93, .99, l) * v(u * vec2(24., 8.), vec2(24., 8.), 5. + s)); }
      d = max(d * .8, smoothstep(.9, 1., v(u * 170., vec2(170.), 11.)));
      o = vec4(smoothstep(.2, .8, a), smoothstep(.2, .8, b), smoothstep(.22, .78, c), d); }`, {});
  p.render(engine.renderer, t); engine.renderer.setRenderTarget(null); p.dispose(); noise = t.texture; return noise;
}

/** Openings in the skin: the cockpit (always) and the wheel wells (while the gear is out). Only for skin that does not move. */
const HOLES = /* glsl */ `uniform vec4 uPit, uWells[4]; uniform float uWellY[4]; uniform float uGear, uNose;
bool tgHole(vec3 p, float bone){ if (bone > .5) return false; float s = p.z + uNose, x = abs(p.x);
  vec2 q = abs(vec2((s - uPit.x) / uPit.y, x / uPit.z)); if (p.y > uPit.w && q.x < 1. && q.y < 1. && pow(q.x, 2.6) + pow(q.y, 2.6) < 1.) return true;
  if (uGear > .001) for (int i = 0; i < 4; i++){ vec4 w = uWells[i]; if (p.y < uWellY[i] && x > w.x && x < w.y && s > w.z && s < w.w) return true; } return false; }`;

const VERT_PARS = /* glsl */ `#include <common>
attribute vec2 aBone; attribute vec3 aData; attribute vec4 aOcc; uniform mat4 uBones[${BONES}];
varying vec3 vRest; varying vec3 vRestN; varying vec4 vData; varying vec4 vOcc;`;
const VERT_NORMAL = /* glsl */ `#include <beginnormal_vertex>
mat4 tgB = uBones[int(aBone.x + .5)]; vRestN = objectNormal; objectNormal = normalize(mix(objectNormal, mat3(tgB) * objectNormal, aBone.y));
{ vec3 q = aOcc.xyz * 2. - 1.; vOcc = vec4(normalMatrix * mix(q, mat3(tgB) * q, aBone.y), aOcc.w); } vData = vec4(aData, aBone.x);`;
const VERT_POS = /* glsl */ `#include <begin_vertex>
vRest = transformed; transformed = mix(transformed, (tgB * vec4(transformed, 1.)).xyz, aBone.y);`;

/** Light from the surroundings, dimmed by what the aircraft itself hides, with its own colour bounced back in crevices. */
const AMBIENT = /* glsl */ `
{ float ao = clamp(vOcc.w * tgCavity, 0., 1.); vec3 bent = normalize(vOcc.xyz + normal * .001), refl = reflect(-normalize(vViewPosition), normal);
  reflectedLight.indirectDiffuse *= computeMultiBounceOcclusion(ao, material.diffuseContribution);
  float open = sqrt(max(0., 1. - ao)), wide = .22 + material.roughness * .5, so = smoothstep(open - wide, open + wide, dot(refl, bent) + .04) * mix(1., ao, .35);
  so = mix(so, 1., smoothstep(.75, 1., ao));
  vec3 self = tgBounce * material.specularColorBlended * material.specularColorBlended * ao; reflectedLight.indirectSpecular = mix(self, reflectedLight.indirectSpecular, so);
#ifdef USE_CLEARCOAT
  clearcoatSpecularIndirect *= so;
#endif
}`;
const IBL = THREE.ShaderChunk.lights_fragment_maps.replace('irradiance += getIBLIrradiance( geometryNormal );', 'vec3 tgBounce = getIBLIrradiance( normalize( mix( normalize( vOcc.xyz + geometryNormal * .001 ), geometryNormal, vOcc.w ) ) ); irradiance += tgBounce; tgBounce *= RECIPROCAL_PI;');

/** The uniforms that pose one aircraft. */
export interface Rig { uBones: { value: THREE.Matrix4[] }; uGear: { value: number }; uGlow: { value: number }; /** Follows the exposure, as all fire does. */ uHot: { value: number }; uWells: { value: THREE.Vector4[] }; uWellY: { value: number[] }; uPit: { value: THREE.Vector4 }; uNose: { value: number } }
export const rig = (cg: number): Rig => ({
  uBones: { value: Array.from({ length: BONES }, () => new THREE.Matrix4()) }, uGear: { value: 1 }, uGlow: { value: 0 }, uHot: { value: 1 }, uWells: { value: Array.from({ length: 4 }, () => new THREE.Vector4(99, 99, 99, 99)) }, uWellY: { value: [0, 0, 0, 0] }, uPit: { value: new THREE.Vector4(0, 1, 1, 99) }, uNose: { value: cg },
});

export function skinMaterial(engine: Engine, st: Style, sheet: Sheet, cg: number, r: Rig): THREE.MeshPhysicalMaterial {
  const t = sheet.finish(Math.min(8, engine.renderer.capabilities.getMaxAnisotropy())), m = new THREE.MeshPhysicalMaterial({ clearcoat: st.clearcoat ?? 0, clearcoatRoughness: 0.28 }), h = st.heat;
  const own = {
    ...r, uData: { value: t.data }, uPaint: { value: t.paint }, uNoise: { value: noiseTexture(engine) },
    uRows: { value: new THREE.Vector4(...sheet.rows) }, uMap: { value: new THREE.Vector4(sheet.k / sheet.size, cg + 0.12, 1 / sheet.size, REACH / sheet.k) },
    uMetalA: { value: col(st.metal[0]) }, uMetalB: { value: col(st.metal[1]) }, uMetalC: { value: col(st.metal[2]) },
    uCamo: { value: col(st.camo ?? '#000') }, uCamoBelly: { value: col(st.camoBelly ?? '#888') }, uCamoK: { value: new THREE.Vector4(st.camoSize ?? 0, st.camoLine ?? -99, st.camoBelly ? 1 : 0, st.panelTone ?? 0.5) },
    uRough: { value: new THREE.Vector4(...st.metalRough, ...st.paintRough) }, uDirt: { value: new THREE.Vector4(st.wear, st.grime, st.oil, st.wavy) }, uMore: { value: new THREE.Vector4(st.tape ?? 0, st.joint ?? 1, st.fade ?? 0, st.paintMetal ?? 0) },
    uCook: { value: new THREE.Vector4(h?.x ?? 0, h?.y ?? 0, h?.r ?? 0, 0) }, uCook2: { value: new THREE.Vector2(h?.a ?? 1e3, h?.b ?? 1e4) },
  };
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, own);
    sh.vertexShader = sh.vertexShader.replace('#include <common>', VERT_PARS).replace('#include <beginnormal_vertex>', VERT_NORMAL).replace('#include <begin_vertex>', VERT_POS);
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', /* glsl */ `#include <common>
      varying vec3 vRest; varying vec3 vRestN; varying vec4 vData; varying vec4 vOcc; uniform mat3 normalMatrix;
      uniform sampler2D uData, uPaint, uNoise; uniform vec4 uRows, uMap, uCamoK, uRough, uDirt, uMore, uCook; uniform vec2 uCook2; uniform vec3 uMetalA, uMetalB, uMetalC, uCamo, uCamoBelly;
      ${HOLES}
      vec4 tgD, tgP; vec2 tgG, tgF;
      // One reading of the paint sheet. e is in metres, gx and gy its screen derivatives.
      void sheetAt(vec2 e, vec2 gx, vec2 gy, float foot){
        vec2 u = e * uMap.x; gx *= uMap.x; gy *= uMap.x; float s = max(uMap.z * 1.1, foot * uMap.x * .7);
        tgD = textureGrad(uData, u, gx, gy); tgP = textureGrad(uPaint, u, gx, gy);
        vec2 a = textureGrad(uData, u + vec2(s, 0.), gx, gy).rg - textureGrad(uData, u - vec2(s, 0.), gx, gy).rg, b = textureGrad(uData, u + vec2(0., s), gx, gy).rg - textureGrad(uData, u - vec2(0., s), gx, gy).rg;
        tgG = vec2(a.x, b.x); tgF = vec2(a.y, b.y);
      }`)
      .replace('#include <map_fragment>', /* glsl */ `
      vec3 p = vRest, n0 = normalize(vRestN); float chart = floor(vData.x + .5), st = p.z + uMap.y, sx = p.x < 0. ? -1. : 1.;
      if (tgHole(p, vData.w)) discard;
      vec3 px = dFdx(p), py = dFdy(p); float foot = max(length(px), length(py)), dx = dFdx(vData.y), dy = dFdy(vData.y);
      vec4 D, P; vec3 gl, gf; vec2 q;
      float flat01 = chart > 1.5 ? 0. : chart > .5 ? 1. : smoothstep(.52, .66, abs(n0.y));
      { // from above or below
        sheetAt(vec2(st, (n0.y > 0. ? uRows.x : uRows.y) + abs(p.x)), vec2(px.z, sx * px.x), vec2(py.z, sx * py.x), foot);
        D = tgD; P = tgP; gl = vec3(sx * tgG.y, 0., tgG.x); gf = vec3(sx * tgF.y, 0., tgF.x); q = vec2(p.z, p.x + (n0.y > 0. ? 0. : 31.7));
      }
      if (flat01 < .999){
        bool fin = chart > 1.5; vec2 e = fin ? vec2(st, uRows.w + vData.y) : vec2(st, uRows.z - p.y);
        sheetAt(e, fin ? vec2(px.z, dx) : vec2(px.z, -px.y), fin ? vec2(py.z, dy) : vec2(py.z, -py.y), foot); float w = flat01, s = fin ? 1. : -1.;
        D = mix(tgD, D, w); P = mix(tgP, P, w); gl = mix(vec3(0., s * tgG.y, tgG.x), gl, w); gf = mix(vec3(0., s * tgF.y, tgF.x), gf, w); if (w < .5) q = vec2(p.z, p.y + sx * 11.3 + 5.);
      }
      vec4 N1 = texture2D(uNoise, q * .11), N2 = texture2D(uNoise, q * .47 + .31), N3 = texture2D(uNoise, q * 1.9);
      float dist = (1. - D.r) * uMap.w, aa = max(foot, .0012), hw = .0024;
      float joint = (1. - smoothstep(hw - aa * .4, hw + aa * .9, dist)) * mix(.34, 1., min(1., hw * 2.4 / aa)) * uMore.y;
      float near = 1. - smoothstep(.004, .035, dist);
      float cover = smoothstep(.02, .48, P.a), camo = smoothstep(.55, .95, P.a), topside = smoothstep(-.25, .15, n0.y);
      // chipped paint and rubbed metal close to the joints
      float chip = smoothstep(.0, .12, N3.g * .55 + N2.g * .55 + near * .16 + N2.a * .3 - mix(1.12, .74, uDirt.x)); chip *= mix(.25, 1., smoothstep(.3, .75, N1.g)); cover *= 1. - chip * min(1., uDirt.x * 2.);
      vec3 paint = P.rgb;
      if (uCamoK.x > 0.){
        vec2 c = p.xz / uCamoK.x; float big = texture2D(uNoise, vec2(c.y * .13 + .02 * p.y, c.x * .19) + .13).r + .32 * texture2D(uNoise, c * .37 + .7).r - .16; float edge = .012 + foot * .06;
        paint = mix(paint, mix(paint, uCamo, smoothstep(.5 - edge, .5 + edge, big)), camo);
        // The light belly ends in a wavy line on the body and at the edges of the wings.
        float level = chart > 1.5 ? 99. : chart > .5 ? (n0.y > 0. ? 99. : -99.) : p.y + (N1.r - .5) * .22; paint = mix(paint, uCamoBelly, camo * uCamoK.z * (1. - smoothstep(uCamoK.y - .02, uCamoK.y + .02, level)));
      }
      float shade = D.b - .5; paint *= 1. + shade * .22 * uCamoK.w + (N1.r - .5) * .16 * (.4 + uMore.z) + (N2.g - .5) * .07;
      paint = mix(paint, vec3(dot(paint, vec3(.33))) * 1.25 + .02, uMore.z * topside * (.25 + .5 * N1.g));
      paint *= 1. + uMore.x * (smoothstep(.12, .2, D.r) - .25) * (1. - joint);
      vec3 metal = mix(uMetalA, uMetalB, D.b); metal = mix(metal, uMetalC, step(.9, D.b) * .8); metal *= .93 + .1 * N2.r;
      float mr = mix(uRough.x, uRough.y, clamp(.5 + shade * .7 + (N2.b - .5) * .5 + (N1.g - .5) * .5, 0., 1.)) + N3.a * .08, pr = mix(uRough.z, uRough.w, clamp(.35 + N2.g * .5 + shade * .4, 0., 1.));
      // straw, bronze, violet and blue bands where the skin has been hot
      float cook = 0.;
      if (uCook.z > 0.){ float d = length(vec2(abs(p.x) - uCook.x, p.y - uCook.y)); cook = clamp((st - .12 - uCook2.x + (N1.r - .5) * .5 + shade * .25) / (uCook2.y - uCook2.x), 0., 1.) * (1. - smoothstep(uCook.z, uCook.z * 1.25, d));
        vec3 heat = cook < .33 ? mix(vec3(1.), vec3(.95, .82, .58), cook * 3.) : cook < .62 ? mix(vec3(.95, .82, .58), vec3(.6, .44, .42), (cook - .33) / .29) : mix(vec3(.6, .44, .42), vec3(.34, .36, .42), (cook - .62) / .38); metal *= heat; mr = mix(mr, .46, cook * .7); }
      vec3 base = mix(metal, paint, cover); float rough = mix(mr, pr, cover), met = mix(1., uMore.w, cover);
      // grime: along joints, streaming aft, and oil on the belly
      float run = D.a * (.45 + .75 * N2.b) + near * .16 * N1.g, low = smoothstep(.1, -.6, n0.y) * step(chart, .5);
      float grime = clamp(run * uDirt.y * 1.3 + uDirt.y * .3 * smoothstep(.45, .95, N1.r * .5 + N2.b * .5) + low * uDirt.z * smoothstep(.3, .9, N1.b * .6 + N2.b * .45), 0., .93);
      base = mix(base, base * vec3(.2, .175, .15) + vec3(.004, .0035, .003), grime); rough = mix(rough, .62, grime * .8); met *= 1. - grime * .55;
      float cove = chart > .5 && chart < 2.5 ? step(.5, vData.z) : 0.;
      base *= 1. - joint * .9; base *= 1. - .85 * cove; rough = mix(rough, .7, joint);
      float dot01 = D.g * min(1., .012 / aa); base *= 1. - dot01 * mix(.3, .16, cover);
      float slope = smoothstep(0., hw, dist) * (1. - smoothstep(hw, hw * 2.2 + aa, dist)) * min(1., hw * 2. / aa);
      // sheet metal is never quite flat: every panel leans a little and sags between its frames
      vec3 wave = vec3(N1.r - .5, N1.g - .5, N2.r - .5) * .045 + vec3(fract(D.b * 7.3) - .5, fract(D.b * 13.1) - .5, fract(D.b * 23.7) - .5) * .028 + (vec3(N2.g, N3.r, N3.g) - .5) * .018;
      vec3 lean = normalize(gl + 1e-6) * min(1., length(gl) * 9.) * slope * .55 * uMore.y - gf * .3 * min(1., .012 / aa) + wave * uDirt.w; lean -= n0 * dot(n0, lean);
      float tgCavity = 1. - joint * .5 - cove * .5; diffuseColor.rgb = base;`)
      .replace('#include <roughnessmap_fragment>', 'float roughnessFactor = rough;').replace('#include <metalnessmap_fragment>', 'float metalnessFactor = met;')
      .replace('#include <normal_fragment_maps>', 'normal = normalize(normal + normalMatrix * lean);')
      .replace('#include <lights_fragment_maps>', IBL).replace('#include <aomap_fragment>', AMBIENT);
  };
  m.customProgramCacheKey = () => 'tg-skin'; return hazed(m, engine.shared);
}

/** Everything that is not painted skin: gear, cockpit, ducts, nozzles, missiles. Colour and surface come from the vertices. */
export function partsMaterial(engine: Engine, r: Rig, lamps = false): THREE.MeshStandardMaterial {
  const m = new THREE.MeshStandardMaterial({ vertexColors: true, side: THREE.DoubleSide });
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, { ...r, uNoise: { value: noiseTexture(engine) } });
    sh.vertexShader = sh.vertexShader.replace('#include <common>', VERT_PARS).replace('#include <beginnormal_vertex>', VERT_NORMAL).replace('#include <begin_vertex>', VERT_POS);
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', '#include <common>\nvarying vec3 vRest; varying vec3 vRestN; varying vec4 vData; varying vec4 vOcc; uniform float uGlow, uHot; uniform sampler2D uNoise;' + (lamps ? LAMPS : ''))
      .replace('#include <map_fragment>', /* glsl */ `vec3 n0 = abs(normalize(vRestN)); vec2 q = n0.x > n0.y && n0.x > n0.z ? vRest.zy : n0.y > n0.z ? vRest.zx : vRest.xy; vec4 N = texture2D(uNoise, q * 1.3), M = texture2D(uNoise, q * .31);
        float tgCavity = 1.; diffuseColor.rgb *= .82 + .3 * N.g * M.r + .1 * N.r;`)
      .replace('#include <roughnessmap_fragment>', 'float roughnessFactor = vData.x < 0. ? .3 : clamp(vData.x + (N.g - .5) * .07, .05, 1.);').replace('#include <metalnessmap_fragment>', 'float metalnessFactor = vData.y;')
      .replace('#include <emissivemap_fragment>', /* glsl */ `if (vData.x < 0.) totalEmissiveRadiance += vColor.rgb * -vData.x; // lamps and screens
        if (vData.z > .001){ // hot metal: colour and strength follow the temperature
          float T = clamp(vData.z * (.28 + .20 * min(uGlow, 1.) + .64 * max(uGlow - 1., 0.)) * (.96 + .08 * N.g), 0., 1.6); vec3 hot = vec3(1., clamp(.13 + T * T * .42, 0., .8), clamp(.02 + T * T * T * .14, 0., .55)); totalEmissiveRadiance += hot * pow(T, 5.) * 16. * uHot * mix(.1, 1.3, smoothstep(.004, .09, vColor.g)); }${lamps ? '\ntotalEmissiveRadiance += diffuseColor.rgb * tgLamp(vRest, normalize((vec4(normal, 0.) * viewMatrix).xyz), vec2(smoothstep(.05, .5, vOcc.w)));' : ''}`)
      .replace('#include <lights_fragment_maps>', IBL).replace('#include <aomap_fragment>', AMBIENT);
  };
  m.customProgramCacheKey = () => (lamps ? 'tg-parts-lit' : 'tg-parts'); return hazed(m, engine.shared);
}

/** Two work lamps in the hangar: one behind and above for the outline, a weak one in front. The sky there is nearly dark. */
export const LAMP = [new THREE.Vector3(15, 10.5, 9.5), new THREE.Vector3(-13, 7, -11)] as const;
const LAMPS = /* glsl */ `
  const vec3 TG_L0 = vec3(${LAMP[0].toArray().map((v) => v.toFixed(2)).join()}), TG_L1 = vec3(${LAMP[1].toArray().map((v) => v.toFixed(2)).join()}), TG_C0 = vec3(1., .80, .56) * 230., TG_C1 = vec3(.62, .78, 1.) * 34.;
  // wide lamps: the light wraps a little round the edge
  vec3 tgLamp(vec3 p, vec3 n, vec2 open){ vec3 a = TG_L0 - p, b = TG_L1 - p; float da = dot(a, a), db = dot(b, b); return TG_C0 * open.x * max(0., (dot(n, a) / sqrt(da) + .12) / 1.12) / da + TG_C1 * open.y * max(0., (dot(n, b) / sqrt(db) + .2) / 1.2) / db; }`;

/** Heavy cotton sheet sewn from strips. uv is metres on the flat cloth. */
export function clothMaterial(engine: Engine): THREE.MeshPhysicalMaterial {
  const m = new THREE.MeshPhysicalMaterial({ color: '#99958d', roughness: 0.9, metalness: 0, side: THREE.DoubleSide, sheen: 0.6, sheenRoughness: 0.5, sheenColor: new THREE.Color('#b5afa4') });
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, { uNoise: { value: noiseTexture(engine) } });
    sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nattribute vec4 aOcc; varying vec4 vOcc; varying vec3 vRest; varying vec2 vCloth;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvOcc = vec4(normalMatrix * (aOcc.xyz * 2. - 1.), aOcc.w); vCloth = uv; vRest = position;');
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', `#include <common>
      varying vec4 vOcc; varying vec3 vRest; varying vec2 vCloth; uniform sampler2D uNoise; ${LAMPS}
      float tgLift(vec2 u){ float s = abs(fract(u.x / 1.52 + .5) - .5) * 1.52; return texture2D(uNoise, u * vec2(.21, .13)).r * .045 + texture2D(uNoise, u.yx * .55 + .3).g * .005 + (1. - smoothstep(.01, .045, s)) * .004 - (1. - smoothstep(.0, .008, s)) * .004; }`)
      .replace('#include <map_fragment>', /* glsl */ `vec2 u = vCloth, ux = dFdx(u), uy = dFdy(u); float foot = max(length(ux), length(uy)), seam = abs(fract(u.x / 1.52 + .5) - .5) * 1.52, sewn = 1. - smoothstep(.003, .009 + foot, seam); vec4 N = texture2D(uNoise, u * .09), M = texture2D(uNoise, u * vec2(.9, .7));
        float strip = fract(sin(floor(u.x / 1.52 + .5) * 12.9898) * 43758.5453), thread = (sin(u.x * 2100.) * sin(u.y * 2100.)) * (1. - smoothstep(.0004, .0016, foot)); float tgCavity = 1. - sewn * .3;
        diffuseColor.rgb *= (.88 + .08 * strip + .14 * (N.r - .5) + .08 * (M.g - .5)) * (1. - sewn * .3) * (1. + thread * .12); diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(.62, .56, .48), smoothstep(.62, .95, N.b * .5 + N.g * .5) * .4);`)
      .replace('#include <normal_fragment_maps>', /* glsl */ `{ // small creases: lean the surface where the cloth is raised
        vec3 px = dFdx(-vViewPosition), py = dFdy(-vViewPosition); float det = ux.x * uy.y - ux.y * uy.x;
        if (abs(det) > 1e-12){ vec3 tu = (px * uy.y - py * ux.y) / det, tv = (py * ux.x - px * uy.x) / det; float e = max(.012, foot); tu /= max(dot(tu, tu), .25); tv /= max(dot(tv, tv), .25);
          vec2 d = vec2(tgLift(u + vec2(e, 0.)) - tgLift(u - vec2(e, 0.)), tgLift(u + vec2(0., e)) - tgLift(u - vec2(0., e))) / (2. * e); normal = normalize(normal - (tu * d.x + tv * d.y) * .8); } }`)
      .replace('#include <emissivemap_fragment>', /* glsl */ `{ vec3 n = normalize((vec4(normal, 0.) * viewMatrix).xyz), bent = normalize((vec4(vOcc.xyz + normal * .001, 0.) * viewMatrix).xyz), eye = normalize(cameraPosition - vRest); float shut = 1. - vOcc.w;
        vec2 open = vec2(smoothstep(shut * 1.1 - .55, shut * 1.1 + .1, dot(bent, normalize(TG_L0 - vRest))), smoothstep(shut * 1.1 - .55, shut * 1.1 + .1, dot(bent, normalize(TG_L1 - vRest)))) * smoothstep(.0, .35, vOcc.w);
        // cotton fibres catch the light at the rim
        float rim = 1. + 1.4 * pow(1. - clamp(dot(n, eye), 0., 1.), 3.); totalEmissiveRadiance += diffuseColor.rgb * tgLamp(vRest, n, open) * tgCavity * rim; }`)
      .replace('#include <lights_fragment_maps>', IBL).replace('#include <aomap_fragment>', AMBIENT);
  };
  m.customProgramCacheKey = () => 'tg-cloth'; return hazed(m, engine.shared);
}

/** Painted concrete under the covered aircraft. `pool` holds how much of each lamp and of the sky arrives, over 40 m. */
export function floorMaterial(engine: Engine, pool: THREE.Texture): THREE.MeshStandardMaterial {
  const m = new THREE.MeshStandardMaterial({ color: '#5d5d5a', roughness: 0.5 });
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, { uNoise: { value: noiseTexture(engine) }, uPool: { value: pool } });
    sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vRest;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvRest = position;');
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', `#include <common>\nvarying vec3 vRest; uniform sampler2D uNoise, uPool; ${LAMPS}`)
      .replace('#include <map_fragment>', /* glsl */ `vec2 u = vRest.xz; float foot = max(length(dFdx(u)), length(dFdy(u))); vec4 N = texture2D(uNoise, u * .037), M = texture2D(uNoise, u * .31); vec2 j = abs(fract(u / 6. + .5) - .5) * 6.; float joint = (1. - smoothstep(.006, .014 + foot, min(j.x, j.y))) * min(1., .02 / foot + .2); vec4 lit = texture2D(uPool, clamp(u / 40. + .5, 0., 1.));
        diffuseColor.rgb *= (.86 + .14 * N.r + .1 * (M.g - .5)) * (1. - joint * .5); diffuseColor.rgb *= 1. - .14 * smoothstep(.55, .9, N.g * .6 + M.r * .4);`)
      .replace('#include <roughnessmap_fragment>', 'float roughnessFactor = clamp(.52 + .1 * N.g + .08 * (M.g - .5), .2, .9);')
      .replace('#include <emissivemap_fragment>', 'totalEmissiveRadiance += diffuseColor.rgb * tgLamp(vRest, vec3(0., 1., 0.), lit.rg);')
      .replace('#include <aomap_fragment>', 'reflectedLight.indirectDiffuse *= lit.b; reflectedLight.indirectSpecular *= lit.b;');
  };
  m.customProgramCacheKey = () => 'tg-floor'; return hazed(m, engine.shared);
}

/** Canopy glass: light reflected off it is added in full, what is behind shines through a thin tint. It has depth, or the clouds would be painted over it. */
export function glassMaterial(engine: Engine, tint: string, amount: number, f0: string): THREE.MeshPhysicalMaterial {
  const m = new THREE.MeshPhysicalMaterial({ color: tint, roughness: 0.03, metalness: 0, transparent: true, premultipliedAlpha: true, depthWrite: true, specularColor: new THREE.Color(f0), ior: 2.33, side: THREE.FrontSide });
  const shared: Shared = engine.shared;
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, shared, { uAmount: { value: amount } });
    sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vTgWorld;').replace('#include <project_vertex>', '#include <project_vertex>\nvTgWorld = (modelMatrix * vec4(transformed, 1.)).xyz;');
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', `#include <common>\nvarying vec3 vTgWorld; uniform float uAmount;\n${COMMON}`)
      .replace('#include <premultiplied_alpha_fragment>', /* glsl */ `{ float nv = clamp(dot(normal, normalize(vViewPosition)), 0., 1.), fr = pow(1. - nv, 5.); float a = clamp(uAmount / max(nv, .3) + fr, 0., 1.);
        vec4 air = airlight(vTgWorld); gl_FragColor = vec4((totalSpecular + totalDiffuse * a) * air.a + air.rgb * a, a); }`);
  };
  m.customProgramCacheKey = () => 'tg-glass'; return m;
}

export function depthMaterial(r: Rig, holes: boolean): THREE.MeshDepthMaterial {
  const m = new THREE.MeshDepthMaterial({ side: THREE.DoubleSide }); m.defines = { SOLID: holes ? '0.' : '99.' };
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, r);
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', `#include <common>\nvarying vec4 vHole;\n${HOLES}`).replace('#include <map_fragment>', 'if (vHole.w < 98. && tgHole(vHole.xyz, vHole.w)) discard;');
    sh.vertexShader = sh.vertexShader.replace('#include <common>', `#include <common>\nattribute vec2 aBone; varying vec4 vHole; uniform mat4 uBones[${BONES}];`).replace('#include <begin_vertex>', '#include <begin_vertex>\nvHole = vec4(transformed, aBone.x + SOLID);\ntransformed = mix(transformed, (uBones[int(aBone.x + .5)] * vec4(transformed, 1.)).xyz, aBone.y);');
  };
  m.customProgramCacheKey = () => `tg-depth${holes}`; return m;
}

/**
 * How much sky every vertex sees, and from which side, measured by drawing the aircraft from many directions and testing each vertex against the depth.
 * The answer is stored as an attribute: direction in rgb, open share in a.
 */
let bake: { depth: THREE.RawShaderMaterial; dots: THREE.RawShaderMaterial; out: Pass } | undefined;
/** The first geometry is the skin, the only one with openings. All of them cast, `only` receives. */
export function occlusion(engine: Engine, geos: readonly THREE.BufferGeometry[], r: Rig, views: number, only: number): void {
  const gl = engine.renderer, W = 512, counts = geos.map((g, i) => (i === only ? g.getAttribute('position').count : 0)), H = Math.ceil(counts.reduce((a, b) => a + b, 0) / W), N = 512;
  const vs = `precision highp float; in vec3 position, normal; in vec2 aBone; uniform mat4 uBones[${BONES}], uView; vec3 place(vec3 p){ return mix(p, (uBones[int(aBone.x + .5)] * vec4(p, 1.)).xyz, aBone.y); }`;
  bake ??= {
    depth: new THREE.RawShaderMaterial({ glslVersion: THREE.GLSL3, side: THREE.DoubleSide, uniforms: { uSkin: { value: 1 }, uView: { value: new THREE.Matrix4() } }, vertexShader: `${vs} out vec4 vHole; void main(){ vHole = vec4(position, aBone.x); gl_Position = uView * vec4(place(position), 1.); }`, fragmentShader: `precision highp float; uniform float uSkin; in vec4 vHole; ${HOLES} out vec4 o; void main(){ if (uSkin > .5 && tgHole(vHole.xyz, vHole.w)) discard; o = vec4(1.); }` }),
    dots: new THREE.RawShaderMaterial({
      glslVersion: THREE.GLSL3, depthTest: false, depthWrite: false, transparent: true, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneFactor,
      uniforms: { uBones: { value: [] }, uView: { value: new THREE.Matrix4() }, uDir: { value: new THREE.Vector3() }, uFirst: { value: 0 }, uSize: { value: new THREE.Vector2() } },
      vertexShader: `${vs} uniform vec3 uDir; uniform float uFirst; uniform vec2 uSize; out vec4 vP; out float vW; void main(){ vec3 p = place(position), n = normalize(mix(normal, mat3(uBones[int(aBone.x + .5)]) * normal, aBone.y)); vW = max(dot(n, uDir), 0.); vP = uView * vec4(p + n * .025 + uDir * .012, 1.); float i = float(gl_VertexID) + uFirst; gl_Position = vec4((mod(i, uSize.x) + .5) / uSize.x * 2. - 1., (floor(i / uSize.x) + .5) / uSize.y * 2. - 1., 0., 1.); gl_PointSize = 1.; }`,
      fragmentShader: 'precision highp float; precision highp sampler2DShadow; uniform sampler2DShadow uDepth; uniform vec3 uDir; in vec4 vP; in float vW; out vec4 o; void main(){ vec3 q = vP.xyz * .5 + .5; float s = 0.; for (int i = 0; i < 4; i++) s += texture(uDepth, vec3(q.xy + (vec2(i & 1, i >> 1) - .5) / 512., q.z)); o = vec4(uDir, 1.) * vW * s * .25; }',
    }),
    out: new Pass('uniform sampler2D uSum; uniform float uAll; void main(){ vec4 s = texelFetch(uSum, ivec2(gl_FragCoord.xy), 0); o = vec4(s.rgb / max(length(s.rgb), 1e-4) * .5 + .5, clamp(s.a / uAll, 0., 1.)); }', { uSum: { value: null }, uAll: { value: 1 } }),
  };
  const { depth, dots, out } = bake, sceneD = new THREE.Scene(), sceneP = new THREE.Scene(), cam = new THREE.Camera(), box = new THREE.Sphere(); let first = 0;
  const target = hdrTarget(N, N, { type: THREE.UnsignedByteType, depthBuffer: true, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter }); target.depthTexture = new THREE.DepthTexture(N, N, THREE.UnsignedIntType); target.depthTexture.compareFunction = THREE.LessEqualCompare; target.depthTexture.minFilter = target.depthTexture.magFilter = THREE.LinearFilter;
  const sum = hdrTarget(W, H, { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter }), bytes = hdrTarget(W, H, { type: THREE.UnsignedByteType });
  Object.assign(depth.uniforms, r); Object.assign(dots.uniforms, r); dots.uniforms.uSize!.value.set(W, H); dots.uniforms.uDepth = { value: target.depthTexture };
  for (const [i, g] of geos.entries()) {
    const a = new THREE.Mesh(g, depth); a.frustumCulled = false; a.onBeforeRender = () => { depth.uniforms.uSkin!.value = i === 0 ? 1 : 0; depth.uniformsNeedUpdate = true; }; sceneD.add(a); box.union(g.boundingSphere!);
    if (i !== only) continue; const bare = new THREE.BufferGeometry(); for (const k of ['position', 'normal', 'aBone']) bare.setAttribute(k, g.getAttribute(k)); const b = new THREE.Points(bare, dots), at = first; b.frustumCulled = false; b.onBeforeRender = () => { dots.uniforms.uFirst!.value = at; dots.uniformsNeedUpdate = true; }; sceneP.add(b); first += counts[i]!;
  }
  const R = box.radius * 1.02, C = box.center, up = new THREE.Vector3(), d = new THREE.Vector3(), v = new THREE.Matrix4(), old = gl.getRenderTarget(), oldClear = gl.getClearColor(new THREE.Color()), oldA = gl.getClearAlpha(), auto = gl.shadowMap.autoUpdate; let all = 0;
  gl.shadowMap.autoUpdate = false; gl.setClearColor(0, 0); gl.setRenderTarget(sum); gl.clear(true, false, false);
  for (let i = 0; i < views; i++) {
    const y = 1 - (2 * (i + 0.5)) / views, a = i * 2.399963, c = Math.sqrt(1 - y * y); d.set(Math.cos(a) * c, y, Math.sin(a) * c); up.set(0, 1, 0); if (Math.abs(d.y) > 0.9) up.set(1, 0, 0); all += Math.max(0, d.y);
    // Look along minus d with depth growing away from the light.
    const x = new THREE.Vector3().crossVectors(up, d).normalize(), z = new THREE.Vector3().crossVectors(d, x);
    v.set(x.x / R, x.y / R, x.z / R, -x.dot(C) / R, z.x / R, z.y / R, z.z / R, -z.dot(C) / R, -d.x / R, -d.y / R, -d.z / R, d.dot(C) / R, 0, 0, 0, 1);
    depth.uniforms.uView!.value.copy(v); dots.uniforms.uView!.value.copy(v); dots.uniforms.uDir!.value.copy(d);
    gl.setRenderTarget(target); gl.clear(true, true, false); gl.render(sceneD, cam); gl.setRenderTarget(sum); gl.render(sceneP, cam);
  }
  out.material.uniforms.uSum!.value = sum.texture; out.material.uniforms.uAll!.value = all; out.render(gl, bytes);
  const px = new Uint8Array(W * H * 4); gl.readRenderTargetPixels(bytes, 0, 0, W, H, px);
  geos[only]!.setAttribute('aOcc', new THREE.BufferAttribute(px.slice(0, counts[only]! * 4), 4, true));
  gl.shadowMap.autoUpdate = auto; gl.setRenderTarget(old); gl.setClearColor(oldClear, oldA); target.depthTexture.dispose(); for (const t of [target, sum, bytes]) t.dispose();
}

export const flat = (hex: string): V3 => { const c = new THREE.Color(hex); return [c.r, c.g, c.b]; };
