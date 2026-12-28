import * as THREE from 'three';
import { COMMON } from '../engine/glsl';
import type { Shared } from '../engine/types';
import { detail, SOFT } from './_landdetail';

/** Low hangars, a small control room and light masts beside the runway. Solid things, so they are drawn with the ground. */
export const APRON = { x0: 146, x1: 214, z0: -1640, z1: -360 };

const VERT = 'in vec3 aKind; out vec3 vW, vN, vK; out vec2 vF; void main(){ vW = position; vN = normal; vK = aKind; vF = uv; gl_Position = projectionMatrix * viewMatrix * vec4(position, 1.); }';
// aKind: x material (0 sheet metal, 1 door, 2 roof, 3 concrete, 4 window, 5 steel pole, 6 lamp head, 7 road deck), y random value, z height above its foot
const FRAG = /* glsl */ `precision highp float; precision highp int; precision highp sampler2DArray;
${COMMON}
uniform sampler2D uCNear; uniform sampler2DArray uDet; uniform float uNight; in vec3 vW, vN, vK; in vec2 vF; layout(location = 0) out vec4 o;
float rib(float x, float w){ return mix(sin(x * 6.2832), 0., smoothstep(.3, .9, w)); }
void main(){
  vec3 N = normalize(vN), V = normalize(uCamPos - vW), alb; float sun = textureLod(uCNear, (vW.xz + vec2(6144., 26624.)) / vec2(12288., 32768.), 0.).r, k = vK.x; vec4 g = texture(uDet, vec3(vec2(vF.x * .9, vF.y) / 23. + vK.y * 3., ${SOFT}.)), streak = texture(uDet, vec3(vF.x / 7., vF.y / 90. + vK.y, ${SOFT}.)); vec3 em = vec3(0.); float gloss = .03;
  if (k < .5){ alb = mix(vec3(.24, .25, .26), vec3(.36, .355, .34), vK.y) * (.68 + .5 * g.r); alb = mix(alb, vec3(.17, .095, .05), .5 * smoothstep(.56, .78, streak.g) * smoothstep(.45, .7, g.b)); N = normalize(N + .28 * rib(vF.x / .33, fwidth(vF.x) / .33) * vec3(N.z, 0., -N.x)); alb *= mix(.55, 1., smoothstep(0., 1.4, vK.z)); }
  else if (k < 1.5){ float leaf = abs(fract(vF.x / 7.) - .5) * 14.; alb = mix(vec3(.2, .215, .225), vec3(.29, .3, .3), step(.5, vK.y)) * (.7 + .45 * g.g) * mix(.35, 1., smoothstep(0., .12 + fwidth(vF.x), 7. - leaf - .0)); alb *= mix(.6, 1., smoothstep(0., 2., vK.z)); em = vec3(1., .72, .42) * .9 * uNight * smoothstep(.1 + fwidth(vF.y), .0, abs(vF.y - 5.4)) * step(.5, vK.y); }
  else if (k < 2.5){ alb = vec3(.2, .205, .21) * (.6 + .55 * g.r); alb = mix(alb, vec3(.16, .1, .06), .4 * smoothstep(.5, .8, streak.r)); N = normalize(N + .16 * rib(vF.x / .5, fwidth(vF.x) / .5) * vec3(0., 0., 1.)); gloss = .06; }
  else if (k < 3.5) alb = vec3(.3, .29, .275) * (.65 + .55 * g.r) * mix(.6, 1., smoothstep(0., 1.5, vK.z));
  else if (k < 4.5){ alb = vec3(.02); em = vec3(1., .78, .5) * mix(.12, 1.4, uNight) * (.5 + .8 * step(.4, hash12(floor(vF / vec2(2.2, 2.8)) + vK.y))) * step(.08, fract(vF.x / 2.2)); gloss = .2; }
  else if (k < 5.5) alb = vec3(.2, .2, .2); else if (k > 6.5){ alb = vec3(.035) * (.7 + .6 * g.r); alb = mix(alb, vec3(.35), .6 * smoothstep(.35, .2, abs(abs(vF.y - 11.5) - 10.6)) * step(vF.y, 23.)); em = vec3(1., .82, .58) * .09 * uNight; } else { alb = vec3(.3); em = vec3(1., .86, .62) * mix(0., 42., uNight); }
  float nl = max(dot(N, uSunDir), 0.); vec3 amb = mix(uSkyColor, skyRadiance(normalize(N + vec3(0., .5, 0.))), .5) * (.55 + .45 * N.y + .12);
  vec3 c = alb * (uSunColor / TG_PI * nl * sun + amb) + em, R = reflect(-V, N); c += (gloss + (1. - gloss) * pow(clamp(1. - dot(N, V), 0., 1.), 5.) * .4) * skyRadiance(R) * .6; c += alb * vec3(1., .8, .55) * uNight * 1.6 * exp(-vK.z / 6.);
  o = vec4(applyAir(c, vW), 1.);
}`;

/** Collects plain faces and boxes into one mesh. y0 is the level its height shading starts from. */
export class Kit {
  private readonly P: number[] = []; private readonly N: number[] = []; private readonly U: number[] = []; private readonly K: number[] = []; private readonly I: number[] = []; private s = 77;
  constructor(readonly y0: number) {}
  readonly rnd = (): number => { this.s = (this.s * 16807) % 2147483647; return this.s / 2147483647; };
  readonly face = (a: number[], b: number[], c: number[], d: number[], kind: number, id: number): void => {
    const { P, N, U, K, I } = this, A = new THREE.Vector3(...a), B = new THREE.Vector3(...b), C = new THREE.Vector3(...c), n = B.clone().sub(A).cross(C.clone().sub(A)).normalize(), w = A.distanceTo(B), h = A.distanceTo(C), o = P.length / 3;
    for (const [p, u, v] of [[a, 0, 0], [b, w, 0], [c, 0, h], [d, w, h]] as const) { P.push(...p); N.push(n.x, n.y, n.z); U.push(u, v); K.push(kind, id, p[1]! - this.y0); } I.push(o, o + 1, o + 2, o + 2, o + 1, o + 3);
  };
  readonly box = (x0: number, y: number, z0: number, x1: number, y1: number, z1: number, kind: number, id = this.rnd(), top = kind): void => {
    const f = this.face; f([x0, y, z1], [x1, y, z1], [x0, y1, z1], [x1, y1, z1], kind, id); f([x1, y, z0], [x0, y, z0], [x1, y1, z0], [x0, y1, z0], kind, id); f([x1, y, z1], [x1, y, z0], [x1, y1, z1], [x1, y1, z0], kind, id); f([x0, y, z0], [x0, y, z1], [x0, y1, z0], [x0, y1, z1], kind, id); f([x0, y1, z1], [x1, y1, z1], [x0, y1, z0], [x1, y1, z0], top, id);
  };
  build(shared: Shared, r: THREE.WebGLRenderer): { object: THREE.Mesh; uniforms: Record<string, THREE.IUniform> } {
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(this.P, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(this.N, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(this.U, 2)); g.setAttribute('aKind', new THREE.Float32BufferAttribute(this.K, 3)); g.setIndex(this.I);
    const uniforms: Record<string, THREE.IUniform> = { ...shared, uCNear: { value: null }, uDet: { value: detail(r) }, uNight: { value: 0 } };
    return { object: new THREE.Mesh(g, new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: VERT, fragmentShader: FRAG, uniforms, toneMapped: false, side: THREE.DoubleSide })), uniforms };
  }
}

export function airfield(shared: Shared, r: THREE.WebGLRenderer, y0 = -0.55): { object: THREE.Mesh; uniforms: Record<string, THREE.IUniform>; lamps: Float32Array } {
  const kit = new Kit(y0), { face, box, rnd } = kit, lamps: number[] = [];
  /** A shed with a shallow curved roof; the doors face the runway. */
  const hangar = (x: number, z: number, deep: number, wide: number, wall: number, rise: number, side: number): void => {
    const id = rnd(), x0 = x, x1 = x + side * deep, n = 14, arc = (i: number): [number, number] => { const t = (i / n) * 2 - 1; return [z + (t * wide) / 2, y0 + wall + rise * (1 - t * t)]; };
    for (let i = 0; i < n; i++) { const [za, ya] = arc(i), [zb, yb] = arc(i + 1);
      if (side > 0) { face([x1, ya, za], [x0, ya, za], [x1, yb, zb], [x0, yb, zb], 2, id); face([x0, y0, za], [x0, y0, zb], [x0, ya, za], [x0, yb, zb], i > 0 && i < n - 1 ? 1 : 0, id); face([x1, y0, zb], [x1, y0, za], [x1, yb, zb], [x1, ya, za], 0, id); }
      else { face([x0, ya, za], [x1, ya, za], [x0, yb, zb], [x1, yb, zb], 2, id); face([x0, y0, zb], [x0, y0, za], [x0, yb, zb], [x0, ya, za], i > 0 && i < n - 1 ? 1 : 0, id); face([x1, y0, za], [x1, y0, zb], [x1, ya, za], [x1, yb, zb], 0, id); } }
    const a = Math.min(x0, x1), b = Math.max(x0, x1); face([a, y0, z + wide / 2], [b, y0, z + wide / 2], [a, y0 + wall, z + wide / 2], [b, y0 + wall, z + wide / 2], 0, id); face([b, y0, z - wide / 2], [a, y0, z - wide / 2], [b, y0 + wall, z - wide / 2], [a, y0 + wall, z - wide / 2], 0, id);
    for (let i = 0; i < 3; i++) box(x - side * 0.5, y0 + wall - 0.4, z + (i - 1) * wide * 0.3 - 0.4, x - side * 0.1, y0 + wall - 0.1, z + (i - 1) * wide * 0.3 + 0.4, 6);
  };
  hangar(222, -470, 46, 58, 9, 6, 1); hangar(222, -560, 46, 58, 9, 6, 1); hangar(224, -668, 58, 74, 11, 7.5, 1); hangar(222, -1010, 46, 58, 9, 6, 1); hangar(222, -1100, 46, 58, 9, 6, 1); hangar(-236, -820, 40, 48, 8, 5, -1); hangar(-236, -890, 40, 48, 8, 5, -1);
  // Offices, and a control room on a stalk.
  box(228, y0, -792, 262, y0 + 7, -748, 3); box(227.8, y0 + 1, -790, 228, y0 + 2.8, -750, 4); box(227.8, y0 + 4, -790, 228, y0 + 5.8, -750, 4);
  box(236, y0, -860, 244, y0 + 17, -852, 3); box(233.5, y0 + 17, -862.5, 246.5, y0 + 18, -849.5, 3); box(234.2, y0 + 18, -861.8, 245.8, y0 + 21, -850.2, 4); box(233.2, y0 + 21, -862.8, 246.8, y0 + 21.7, -849.2, 3); box(239.8, y0 + 21.7, -856.2, 240.2, y0 + 28, -855.8, 5);
  for (let i = 0; i < 5; i++) box(230 + i * 7, y0, -905 - (i % 2) * 5, 234 + i * 7, y0 + 2.6, -896 - (i % 2) * 5, 0);
  for (const [x, z] of [[219, -420], [219, -615], [219, -735], [219, -930], [219, -1055], [219, -1180], [219, -1400], [219, -1600], [-232, -760], [-232, -950]] as const) {
    box(x - 0.16, y0, z - 0.16, x + 0.16, y0 + 19, z + 0.16, 5); box(x - 0.35, y0 + 18.4, z - 2.4, x + 0.35, y0 + 19, z + 2.4, 5); for (let i = 0; i < 4; i++) { const q = z - 1.9 + i * 1.27; box(x - 0.55, y0 + 18.1, q - 0.36, x + 0.2, y0 + 18.45, q + 0.36, 6); } lamps.push(x, y0 + 18.2, z, 1);
  }
  return { ...kit.build(shared, r), lamps: new Float32Array(lamps) };
}
