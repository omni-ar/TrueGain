import * as THREE from 'three';
import type { Engine } from '../engine/engine';
import { COMMON } from '../engine/glsl';
import { veil } from './veil';

const quad = (): THREE.InstancedBufferGeometry => { const g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3)); g.setIndex([0, 1, 2, 0, 2, 3]); g.instanceCount = 0; return g; };
const additive = { transparent: true, depthWrite: false, toneMapped: false, side: THREE.DoubleSide, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneFactor, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor } as const;

/** Things that shine: burning flares, motors, flashes. Filled in fresh every frame. */
export class Glows {
  readonly mesh: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial>;
  private readonly at: THREE.InstancedBufferAttribute; private readonly along: THREE.InstancedBufferAttribute; private readonly color: THREE.InstancedBufferAttribute; private n = 0; private gain = 1;
  constructor(engine: Engine, noise: THREE.Texture, private readonly max = 384) {
    const g = quad(), a = (k: string, s: number): THREE.InstancedBufferAttribute => { const b = new THREE.InstancedBufferAttribute(new Float32Array(max * s), s); b.setUsage(THREE.DynamicDrawUsage); g.setAttribute(k, b); return b; };
    this.at = a('aAt', 4); this.along = a('aAlong', 4); this.color = a('aColor', 4);
    this.mesh = new THREE.Mesh(g, new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, ...additive, uniforms: { ...engine.shared, uN: { value: noise }, uTau: { value: 0 } },
      vertexShader: /* glsl */ `in vec4 aAt, aAlong, aColor; uniform vec3 uCamPos; flat out vec4 vC; flat out vec2 vK; out vec2 vQ; out vec3 vW;
        void main(){ // the body of the flame may be drawn out along the wind: xyz direction times length
          vec3 p = aAt.xyz, F = normalize(uCamPos - p), d = aAlong.xyz; float r = aAt.w; vec3 flatd = d - F * dot(d, F); float L = length(flatd); vec3 y = L > 1e-3 ? flatd / L : normalize(cross(F, vec3(.3, .1, .9))), x = cross(y, F);
          vQ = position.xy; vec3 w = p + x * position.x * r + y * (position.y * (r + L * .5) + L * .5); vW = w; vC = aColor; vK = vec2(aAlong.w, (r + L * .5) / r); gl_Position = projectionMatrix * viewMatrix * vec4(w, 1.); }`,
      fragmentShader: /* glsl */ `precision highp float; precision highp int; precision highp sampler3D;\n${COMMON}
        uniform sampler3D uN; uniform float uTau; flat in vec4 vC; flat in vec2 vK; in vec2 vQ; in vec3 vW; out vec4 o;
        void main(){ float z = viewZ(gl_FragCoord.z), back = viewZ(texelFetch(uSceneDepth, ivec2(gl_FragCoord.xy), 0).r); float r = length(vQ), g;
#ifdef VEIL
          if (vK.x < .5) discard; // wide halos would tear holes into the clouds; the lens adds its own
#endif
          if (vK.x < .5) g = max(0., 1. / (r * r * 26. + .16) - .0382 * 26. / 26.) * .16 * smoothstep(1., .5, r); // halo
          else { // flame: teardrop with a ragged tail
            float s = vQ.y * .5 + .5, wide = vK.y; float n = texture(uN, vec3(vQ.x * .4, vQ.y * wide * .28 - uTau * 3.1, vC.w * 7.3 + uTau * .9)).r - .5, head = 1. / wide; float q = s / (.5 * head + 1e-3), body = q < 1. ? sqrt(max(0., 1. - (1. - q) * (1. - q))) : pow(max(0., 1. - (s - .5 * head) / (1. - .5 * head)), 1.3);
            float e = abs(vQ.x + n * .5 * smoothstep(.1, .9, s)) / max(body * (.72 + n * .9), 1e-3); g = smoothstep(1., .25, e) * mix(1., .2, s); }
          float soft = vK.x < .5 ? clamp((back - z) / 4. + .5, 0., 1.) : step(z, back + .3); vec4 air = airlight(vW); o = vec4(vC.rgb * g * soft * air.a * smoothstep(.3, 1.5, z), 0.); }`,
    })); this.mesh.frustumCulled = false; this.mesh.renderOrder = 8; veil(this.mesh, 'vC.w', 0.8, 0.95);
  }
  begin(tau: number, gain = 1): void { this.n = 0; this.gain = gain; this.mesh.material.uniforms.uTau!.value = tau % 1000; }
  halo(p: THREE.Vector3, r: number, c: readonly [number, number, number], k: number): void { this.put(p, r, 0, 0, 0, 0, c, k, 0); }
  flame(p: THREE.Vector3, r: number, along: THREE.Vector3, c: readonly [number, number, number], k: number, seed: number): void { this.put(p, r, along.x, along.y, along.z, 1, c, k, seed); }
  private put(p: THREE.Vector3, r: number, x: number, y: number, z: number, kind: number, c: readonly [number, number, number], k: number, seed: number): void {
    if (this.n >= this.max || k <= 0) return; k *= this.gain; const i = this.n++; this.at.setXYZW(i, p.x, p.y, p.z, r); this.along.setXYZW(i, x, y, z, kind); this.color.setXYZW(i, c[0] * k, c[1] * k, c[2] * k, seed);
  }
  end(): void { this.mesh.geometry.instanceCount = this.n; this.mesh.visible = this.n > 0; for (const a of [this.at, this.along, this.color]) { a.clearUpdateRanges(); a.addUpdateRange(0, this.n * 4); a.needsUpdate = true; } }
}

export interface Spark { p: THREE.Vector3; v: THREE.Vector3; born: number; life: number; heat: number; size: number }

/** Thin streaks, as a camera with a slow shutter sees burning grains. */
export class Sparks {
  readonly mesh: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial>; private born: number[] = []; private longest = 1;
  constructor(engine: Engine) {
    this.mesh = new THREE.Mesh(quad(), new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, ...additive, uniforms: { ...engine.shared, uTau: { value: 0 }, uP: { value: null }, uFirst: { value: 0 }, uFire: { value: 1 } },
      vertexShader: /* glsl */ `precision highp float; precision highp int; precision highp sampler2D; uniform sampler2D uP; uniform float uTau, uFire; uniform int uFirst; uniform vec3 uCamPos; uniform vec2 uResolution; flat out vec3 vC; out vec2 vQ; out vec3 vW;
        vec3 at(vec4 a, vec4 b, float t){ float k = 1.7; vec3 g = vec3(0., -5.8, 0.); return a.xyz + g * t + (b.xyz - g) * (1. - exp(-k * t)) / k; }
        void main(){ int n = (gl_InstanceID + uFirst) * 3; vec4 a = texelFetch(uP, ivec2(n % 1023, n / 1023), 0), b = texelFetch(uP, ivec2((n + 1) % 1023, (n + 1) / 1023), 0), c = texelFetch(uP, ivec2((n + 2) % 1023, (n + 2) / 1023), 0);
          float t = uTau - a.w, k = t / b.w; if (t < 0. || k > 1.){ gl_Position = vec4(2., 2., 2., 1.); vC = vec3(0.); vQ = vec2(0.); vW = vec3(0.); return; }
          vec3 p = at(a, b, t), q = at(a, b, max(0., t - .022)), F = normalize(uCamPos - p), d = p - q; vec3 x = normalize(cross(d + 1e-5, F)); float dist = length(uCamPos - p), w = max(c.y * (1. - k * .6), dist * 1.1 / (uResolution.y * projectionMatrix[1][1])), thin = c.y / w;
          vW = mix(q, p, position.y * .5 + .5) + x * position.x * w; vQ = position.xy; float T = c.x * (1. - k); vC = vec3(1., .25 + .55 * T, .05 + .45 * T * T) * (6. + 170. * T * T) * uFire * min(1., thin * 1.4) * (.6 + .4 * sin(a.w * 91. + t * 160.)); gl_Position = projectionMatrix * viewMatrix * vec4(vW, 1.); }`,
      fragmentShader: `precision highp float; precision highp int;\n${COMMON} flat in vec3 vC; in vec2 vQ; in vec3 vW; out vec4 o; void main(){ float g = (1. - vQ.x * vQ.x) * smoothstep(-1., .6, vQ.y) * smoothstep(1., .8, vQ.y); o = vec4(vC * g * airlight(vW).a, 0.); }`,
    })); this.mesh.frustumCulled = false; this.mesh.renderOrder = 7; veil(this.mesh, '0.', 0.6, 0.9);
  }
  load(list: Spark[]): void {
    list.sort((a, b) => a.born - b.born); this.born = list.map((s) => s.born); this.longest = list.reduce((m, s) => Math.max(m, s.life), 0.01); const h = Math.max(1, Math.ceil((list.length * 3) / 1023)), d = new Float32Array(1023 * h * 4);
    list.forEach((s, i) => d.set([s.p.x, s.p.y, s.p.z, s.born, s.v.x, s.v.y, s.v.z, s.life, s.heat, s.size, 0, 0], i * 12)); const u = this.mesh.material.uniforms; (u.uP!.value as THREE.Texture | null)?.dispose(); const t = new THREE.DataTexture(d, 1023, h, THREE.RGBAFormat, THREE.FloatType); t.needsUpdate = true; u.uP!.value = t;
  }
  update(tau: number, gain = 1): void {
    this.mesh.material.uniforms.uFire!.value = gain; const find = (x: number): number => { let a = 0, b = this.born.length; while (a < b) { const m = (a + b) >> 1; if (this.born[m]! <= x) a = m + 1; else b = m; } return a; }, i = find(tau - this.longest), n = find(tau) - i;
    this.mesh.material.uniforms.uTau!.value = tau; this.mesh.material.uniforms.uFirst!.value = i; this.mesh.geometry.instanceCount = n; this.mesh.visible = n > 0;
  }
}
