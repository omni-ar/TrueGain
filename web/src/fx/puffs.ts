import * as THREE from 'three';
import type { Engine } from '../engine/engine';
import { COMMON } from '../engine/glsl';
import { veil } from './veil';

/** One puff of smoke or fire, for its whole life. Where it is at any moment follows from these numbers alone. */
export interface Puff {
  p: THREE.Vector3; born: number; life: number;
  /** Starting speed; the air stops it at rate `drag`. */ v: THREE.Vector3; drag: number;
  /** Radius at birth and at the end, and how fast it opens up. */ r0: number; r1: number; grow: number;
  /** 0 soot black .. 1 white. */ white: number; opacity: number;
  /** Starting temperature (1 = bright flame) and cooling rate. `metal` 1 burns white like magnesium. */ heat: number; cool: number; metal: number;
  /** Rising speed it settles at, and how much the air tears at it. */ rise: number; curl: number; billow: boolean;
  /** Extra half length along its starting speed, so that puffs in a fast trail reach each other. */ stretch?: number;
  /** Middle of the cloud it belongs to, for shading the cloud as a whole. */ core?: THREE.Vector3; coreR?: number;
}

const COLS = 1024, TEXELS = 6, ORDER = 128;
export const WIND = new THREE.Vector3(2.2, 0.15, 1.1);

export class Puffs {
  readonly mesh: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial>;
  private data = new Float32Array(4); private count = 0; private born = new Float32Array(0); private tau = -1e9;
  private readonly order = new THREE.DataTexture(new Float32Array(ORDER * ORDER), ORDER, ORDER, THREE.RedFormat, THREE.FloatType);
  private readonly key = new Float32Array(ORDER * ORDER); private readonly ids = new Uint32Array(ORDER * ORDER); private readonly sorted = new Float32Array(ORDER * ORDER); private readonly bins = new Uint32Array(4097);

  constructor(engine: Engine, noise: THREE.Texture, atlas: readonly [THREE.Texture, THREE.Texture]) {
    const g = new THREE.InstancedBufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), 3)); g.setIndex([0, 1, 2, 0, 2, 3]); g.instanceCount = 0; this.order.needsUpdate = true;
    const m = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, transparent: true, depthWrite: false, toneMapped: false, side: THREE.DoubleSide, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
      uniforms: { ...engine.shared, uTau: { value: 0 }, uFire: { value: 1 }, uP: { value: null }, uOrder: { value: this.order }, uN: { value: noise }, uA: { value: atlas[0] }, uB: { value: atlas[1] }, uWind: { value: WIND } },
      vertexShader: /* glsl */ `precision highp float; precision highp int; precision highp sampler2D; uniform sampler2D uP, uOrder; uniform float uTau; uniform vec3 uWind, uSunDir, uCamPos;
        flat out vec4 vS; flat out vec4 vH; flat out vec3 vL; flat out vec4 vC; out vec2 vQ; out vec3 vW; out vec2 vTile;
        vec4 T(int i, int k){ int n = i * ${TEXELS} + k; return texelFetch(uP, ivec2(n % ${COLS}, n / ${COLS}), 0); }
        float R(float s){ return fract(sin(s * 78.233) * 43758.5453); }
        void main(){
          int i = int(texelFetch(uOrder, ivec2(gl_InstanceID % ${ORDER}, gl_InstanceID / ${ORDER}), 0).r + .5); vec4 a = T(i, 0), b = T(i, 1), c = T(i, 2), d = T(i, 3), e = T(i, 4), f = T(i, 5);
          float age = max(0., uTau - a.w), life = b.w, t = clamp(age / life, 0., 1.), seed = c.w, k = c.z; float s1 = R(seed), s2 = R(seed + 1.7), s3 = R(seed + 3.1);
          vec3 p = a.xyz + b.xyz * (1. - exp(-k * age)) / k + uWind * age + vec3(0., e.x, 0.) * (age - (1. - exp(-1.2 * age)) / 1.2);
          // the air folds the trail: slow swirls that grow with age, the same for neighbours
          vec3 q = a.xyz * .045 + vec3(0., 0., a.w * .4); float amp = e.y * (1. - exp(-age * .55)); vec3 sw = vec3(sin(q.z * 1.9 + q.y + age * .5) + .5 * sin(q.z * 4.3 + age * .9 + 1.), sin(q.x * 1.7 + q.z * 2.3 + age * .4 + 2.) + .5 * sin(q.z * 5.1 - age * .7), sin(q.y * 2.1 + q.x + age * .45 + 4.));
          p += sw * amp * 1.6 + (vec3(s1, s2, s3) - .5) * amp * 1.4;
          float r = mix(c.x, c.y, 1. - exp(-d.x * age)) * mix(.8, 1.2, s3);
          vec3 F = normalize(uCamPos - p), U = abs(F.y) > .99 ? vec3(1., 0., 0.) : vec3(0., 1., 0.), X = normalize(cross(U, F)), Y = cross(F, X); float an = (s1 - .5) * 6.283 + (s2 - .5) * age * .5 / (.6 + r * .3), ca = cos(an), sa = sin(an), ext = abs(e.w) - 1.; vec3 x = X * ca + Y * sa, y = Y * ca - X * sa, w = b.xyz - F * dot(b.xyz, F);
          if (ext > .001 && dot(w, w) > 1e-6){ y = normalize(w); x = cross(y, F); ext *= length(w) / length(b.xyz); if (s1 > .5) y = -y; } else ext = 0.;
          if (s3 > .5) x = -x; vQ = position.xy; vW = p + x * position.x * r + y * position.y * (r + ext); gl_Position = projectionMatrix * viewMatrix * vec4(vW, 1.);
          float tile = floor(s2 * 7.99) + (e.w > 0. ? 8. : 0.); vTile = vec2(mod(tile, 4.), floor(tile / 4.));
          vL = vec3(dot(uSunDir, x), dot(uSunDir, y), dot(uSunDir, F));
          float cl = f.w > 0. ? mix(.12, 1., smoothstep(-.6, .8, dot(normalize(p - f.xyz - uWind * age), uSunDir))) : 1.;
          vS = vec4(t, r, seed, age); // smoke thins out as it spreads
          vH = vec4(d.w * exp(-e.z * age), fract(d.z) * 2., floor(d.z), d.y * 1.9 * mix(sqrt(c.x / r), c.x / r * 1.5, smoothstep(2., 5., r)) * (1. - smoothstep(.4, 1., t)) * smoothstep(0., .04, age + .012)); vC = vec4(cl, y.y, x.y, 0.);
        }`,
      fragmentShader: /* glsl */ `precision highp float; precision highp int; precision highp sampler3D;\n${COMMON}
        uniform sampler3D uN; uniform sampler2D uA, uB; uniform float uFire; flat in vec4 vS; flat in vec4 vH; flat in vec3 vL; flat in vec4 vC; in vec2 vQ; in vec3 vW; in vec2 vTile; out vec4 o;
        void main(){
          float r2 = dot(vQ, vQ); if (r2 > 1.) discard; vec2 uv = (vTile + clamp(vQ * .5 + .5, .004, .996)) * .25; vec4 a = texture(uA, uv), b = texture(uB, uv); float t = vS.x, age = vS.w;
          vec4 n = texture(uN, vec3(vQ * .24 + vS.z * .61, vS.z * .37 + age * .07)), n2 = texture(uN, vec3(vQ * .5 - vS.z * .23, vS.z * .71 - age * .05));
          // how much smoke lies along this ray; holes open as it gets old
          float deep = -log(max(1. - a.a, .004)), al = 1. - exp(-max(0., deep - (1.15 - n.g) * mix(.25, 2.6, sqrt(t))) * (.55 + .9 * n2.g) * vH.w);
          float z = viewZ(gl_FragCoord.z), back = viewZ(texelFetch(uSceneDepth, ivec2(gl_FragCoord.xy), 0).r); al *= clamp((back - z) / (vS.y * .6 + .05), 0., 1.) * smoothstep(.6, 1.6 + vS.y * .55, z); if (al < .003) discard;
#ifdef VEIL
          o = vec4(0., 0., 0., al); return;
#endif
          vec3 l2 = vL * vL; float lit = l2.x * (vL.x > 0. ? a.r : a.g) + l2.y * (vL.y > 0. ? a.b : b.r) + l2.z * (vL.z > 0. ? b.b : b.g);
          lit *= .62 + .7 * n2.g; float up2 = vC.y * vC.y, top = up2 * (vC.y > 0. ? a.b : b.r) + (1. - up2) * (vC.z > 0. ? a.r : a.g); vec3 dir = normalize(vW - uCamPos); float mu = dot(dir, uSunDir), white = vH.y;
          vec3 alb = mix(vec3(.014, .013, .012), vec3(.93, .93, .94), white); float fwd = phaseHG(mu, .55) * 4. * TG_PI, thin = 1. - al;
          vec3 c = alb * (uSunColor / TG_PI * lit * vC.x * mix(1., .75 + .55 * fwd * (.45 + .35 * thin), white) + uSkyColor * mix(.45, 1.15, top));
          // fire: hot in the middle, black where it has already cooled
          float T = vH.x; if (T > .015){ float h = max(0., T * (.20 + .55 * b.a + 1.9 * (n.g - .42) + .9 * (n2.g - .5))); vec3 fire = vec3(1., mix(.16, .70, smoothstep(.25, 1.35, h)), mix(.012, .34, smoothstep(.6, 1.6, h))) * pow(min(h, 1.35), 3.) * 9.5; vec3 mg = vec3(1., .84, .68) * T * T * (.4 + b.a) * 46.; c = c * mix(1., .4, clamp(T, 0., 1.) * (1. - vH.z)) + mix(fire, mg, vH.z) * uFire; }
          vec4 air = airlight(vW); o = vec4((c * air.a + air.rgb) * al, al); }`,
    });
    this.mesh = new THREE.Mesh(g, m); this.mesh.frustumCulled = false; this.mesh.renderOrder = 4; veil(this.mesh, 'vS.z');
    // Sorted here because the camera is only final when drawing starts.
    this.mesh.onBeforeRender = (_r, _s, camera) => { this.sort(camera); m.uniformsNeedUpdate = true; };
  }

  load(list: Puff[]): void {
    list.sort((a, b) => a.born - b.born); this.count = list.length; const h = Math.max(1, Math.ceil((list.length * TEXELS) / COLS)), d = this.data = new Float32Array(COLS * h * 4); this.born = new Float32Array(list.length);
    list.forEach((q, i) => {
      const seed = (i * 0.6180339 + q.born * 3.7) % 97; this.born[i] = q.born;
      d.set([q.p.x, q.p.y, q.p.z, q.born, q.v.x, q.v.y, q.v.z, q.life, q.r0, q.r1, Math.max(q.drag, 0.01), Math.abs(seed), q.grow, q.opacity, Math.min(0.499, q.white * 0.499) + (q.metal > 0.5 ? 1 : 0), q.heat, q.rise, q.curl, q.cool, (q.billow ? 1 : -1) * (1 + (q.stretch ?? 0)), q.core?.x ?? 0, q.core?.y ?? 0, q.core?.z ?? 0, q.core ? (q.coreR ?? 1) : 0], i * TEXELS * 4);
    });
    const u = this.mesh.material.uniforms; (u.uP!.value as THREE.Texture | null)?.dispose(); const t = new THREE.DataTexture(d, COLS, h, THREE.RGBAFormat, THREE.FloatType); t.needsUpdate = true; u.uP!.value = t; this.mesh.visible = this.count > 0;
  }
  update(tau: number, gain = 1): void { this.tau = tau; this.mesh.material.uniforms.uFire!.value = gain; this.mesh.material.uniforms.uTau!.value = tau; }

  private sort(camera: THREE.Camera): void {
    const d = this.data, e = camera.matrixWorld.elements, cx = e[12]!, cy = e[13]!, cz = e[14]!, fx = -e[8]!, fy = -e[9]!, fz = -e[10]!, tau = this.tau, max = ORDER * ORDER; let n = 0, lo = 1e9, hi = -1e9, end = this.count;
    { let a = 0; while (a < end) { const m = (a + end) >> 1; if (this.born[m]! <= tau) a = m + 1; else end = m; } }
    for (let i = end - 1; i >= 0 && n < max; i--) {
      const o = i * TEXELS * 4, age = tau - d[o + 3]!; if (age > d[o + 7]!) continue;
      const k = d[o + 10]!, m = (1 - Math.exp(-k * age)) / k, z = (d[o]! + d[o + 4]! * m + WIND.x * age - cx) * fx + (d[o + 1]! + d[o + 5]! * m + (WIND.y + d[o + 16]!) * age - cy) * fy + (d[o + 2]! + d[o + 6]! * m + WIND.z * age - cz) * fz; if (z < -d[o + 9]!) continue;
      this.key[n] = z; this.ids[n++] = i; if (z < lo) lo = z; if (z > hi) hi = z;
    }
    // Counting sort, far to near. The depth is spread by its square root to keep precision close to the camera.
    const b = this.bins.fill(0), f = 4095 / Math.sqrt(Math.max(1e-3, hi - lo)); for (let i = 0; i < n; i++) b[4095 - ((Math.sqrt(this.key[i]! - lo) * f) | 0) + 1]!++; for (let i = 0; i < 4096; i++) b[i + 1]! += b[i]!;
    for (let i = 0; i < n; i++) this.sorted[b[4095 - ((Math.sqrt(this.key[i]! - lo) * f) | 0)]!++] = this.ids[i]!;
    (this.order.image.data as unknown as Float32Array).set(this.sorted); this.order.needsUpdate = true; this.mesh.geometry.instanceCount = n;
  }
}
