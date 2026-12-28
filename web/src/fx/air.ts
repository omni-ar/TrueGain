import * as THREE from 'three';
import type { Engine } from '../engine/engine';
import { COMMON } from '../engine/glsl';
import type { PathFn, TurnFn } from './index';
import { veil } from './veil';

const over = { transparent: true, depthWrite: false, toneMapped: false, side: THREE.DoubleSide, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor } as const;
const N = 72;

export interface Trail { path: PathFn; turn: TurnFn; offsets: THREE.Vector3[]; start: number; end: number; life: number }

/** Vapour pulled off the wingtips: ribbons rebuilt every frame from the flight path, so they meet the wing exactly. */
export class Ribbons {
  readonly mesh: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>; private trails: Trail[] = []; private readonly max = 16;
  /** Place; direction and strength; side, half width, metres along, age as a share of life. */
  private readonly pos: THREE.BufferAttribute; private readonly dir: THREE.BufferAttribute; private readonly inf: THREE.BufferAttribute;
  constructor(engine: Engine, noise: THREE.Texture) {
    const g = new THREE.BufferGeometry(), n = this.max * N * 2, idx: number[] = []; for (let r = 0; r < this.max; r++) for (let i = 0; i < N - 1; i++) { const a = (r * N + i) * 2; idx.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
    const f = (k: string, s: number): THREE.BufferAttribute => { const b = new THREE.BufferAttribute(new Float32Array(n * s), s); b.setUsage(THREE.DynamicDrawUsage); g.setAttribute(k, b); return b; }; this.pos = f('position', 3); this.dir = f('aDir', 4); this.inf = f('aInf', 4); g.setIndex(idx);
    this.mesh = new THREE.Mesh(g, new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3, ...over, uniforms: { ...engine.shared, uN: { value: noise } },
      vertexShader: /* glsl */ `in vec4 aDir; in vec4 aInf; uniform vec3 uCamPos; out vec4 vI; out vec3 vW; void main(){ vec3 F = normalize(uCamPos - position), x = cross(aDir.xyz, F); x /= max(length(x), .05); vW = position + x * aInf.x * aInf.y; vI = vec4(aInf.x, aDir.w, aInf.zw); gl_Position = projectionMatrix * viewMatrix * vec4(vW, 1.); }`,
      fragmentShader: /* glsl */ `precision highp float; precision highp int; precision highp sampler3D;\n${COMMON} uniform sampler3D uN; in vec4 vI; in vec3 vW; out vec4 o;
      void main(){ float x = vI.x, t = vI.w, n = texture(uN, vec3(vI.z * .11, x * .22 + t * .3, t * .4)).r, m = texture(uN, vec3(vI.z * .45, x * .5, t)).r, w = 1. - x * x, d = w * w * mix(1., smoothstep(.32, .72, n * .7 + m * .3) * 1.5, smoothstep(.05, .7, t));
        float z = viewZ(gl_FragCoord.z), back = viewZ(texelFetch(uSceneDepth, ivec2(gl_FragCoord.xy), 0).r), a = clamp(d * vI.y, 0., .85) * smoothstep(.5, 3., z) * clamp((back - z) * 4., 0., 1.);
        float mu = dot(normalize(vW - uCamPos), uSunDir); vec3 c = vec3(.95) * (uSunColor / TG_PI * (.55 + 2.2 * TG_PI * phaseHG(mu, .6)) + uSkyColor); vec4 air = airlight(vW); o = vec4((c * air.a + air.rgb) * a, a); }`,
    })); this.mesh.frustumCulled = false; this.mesh.renderOrder = 2; veil(this.mesh);
  }
  load(t: Trail[]): void { this.trails = t; }
  update(tau: number): void {
    const p = new THREE.Vector3(), q = new THREE.Quaternion(), a = new THREE.Vector3(), b = new THREE.Vector3(), w = new THREE.Vector3(), P = this.pos.array as Float32Array, D = this.dir.array as Float32Array, I = this.inf.array as Float32Array; let r = 0;
    for (const t of this.trails) {
      if (tau < t.start || tau > t.end + t.life) continue; const step = t.life / (N - 3), first = Math.min(tau, t.end), grid = Math.floor(first / step) * step, k = Math.min(t.offsets.length, this.max - r); if (k <= 0) break;
      for (let i = 0; i < N; i++) {
        // Fixed moments, so that the vapour does not swim along the ribbon; only the first point rides on the wing.
        const at = Math.max(t.start, i ? grid - (i - 1) * step : first), age = tau - at, e = Math.min(1, age / t.life); t.path(at, p); t.turn(at, q); t.path(at - 0.15, a); t.path(at + 0.15, b); const load = a.add(b).addScaledVector(p, -2).divideScalar(0.0225).length() / 9.81;
        const wide = 0.045 + 0.42 * Math.pow(age, 0.7), s = at <= t.start ? 0 : (Math.min(1, 0.3 + 0.16 * load) * (1 - e) ** 1.4 * Math.min(1, age * 40 + 0.35)) / (1 + 2.2 * wide);
        for (let j = 0; j < k; j++) { w.copy(t.offsets[j]!).applyQuaternion(q).add(p); w.y += Math.sin(at * 9 + j * 3) * age * 0.12 - age * 0.35; for (let u = 0; u < 2; u++) { const v = ((r + j) * N + i) * 2 + u; P[v * 3] = w.x; P[v * 3 + 1] = w.y; P[v * 3 + 2] = w.z; D[v * 4 + 3] = s; I[v * 4] = u * 2 - 1; I[v * 4 + 1] = wide; I[v * 4 + 2] = at * 60 + j * 17; I[v * 4 + 3] = e; } }
      }
      for (let j = 0; j < k; j++) for (let i = 0; i < N; i++) { const o = (r + j) * N, u = (o + Math.max(0, i - 1)) * 6, v = (o + Math.min(N - 1, i + 1)) * 6; b.set(P[u]! - P[v]!, P[u + 1]! - P[v + 1]!, P[u + 2]! - P[v + 2]!).normalize(); for (let e = 0; e < 2; e++) { const c = ((o + i) * 2 + e) * 4; D[c] = b.x; D[c + 1] = b.y; D[c + 2] = b.z; } }
      r += k;
    }
    this.mesh.visible = r > 0; this.mesh.geometry.setDrawRange(0, r * (N - 1) * 6); for (const x of [this.pos, this.dir, this.inf]) { x.clearUpdateRanges(); x.addUpdateRange(0, r * N * 2 * x.itemSize); x.needsUpdate = true; }
  }
}

export interface Burner { path: PathFn; turn: TurnFn; nozzles: THREE.Vector3[]; power: (t: number) => number; flat?: boolean; radius: number }
const MARCH = /* glsl */ `precision highp float; precision highp int; precision highp sampler3D;\n${COMMON} uniform sampler3D uN; uniform mat4 uBack; uniform float uTau; in vec3 vW; out vec4 o;
  bool hit(vec3 e, vec3 d, vec3 lo, vec3 hi, out vec2 t){ vec3 a = (lo - e) / d, b = (hi - e) / d, m = min(a, b), n = max(a, b); t = vec2(max(max(m.x, m.y), max(m.z, 0.)), min(n.x, min(n.y, n.z))); return t.y > t.x; }`;

/** Afterburner: a burning jet with standing shock waves, marched in the space of its nozzle. Behind it the air shimmers. */
export class Burners {
  readonly group = new THREE.Group(); private list: { b: Burner; flames: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>[]; haze: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>[] }[] = [];
  private readonly box = new THREE.BoxGeometry(1, 1, 1).translate(0, 0, 0.5); private readonly flame: THREE.ShaderMaterialParameters; private readonly shimmer: THREE.ShaderMaterialParameters; private readonly sheet = new THREE.PlaneGeometry(2, 1, 1, 24).translate(0, 0.5, 0);
  constructor(private readonly engine: Engine, private readonly noise: THREE.Texture) {
    this.flame = { glslVersion: THREE.GLSL3, ...over, side: THREE.BackSide, depthTest: false,
      vertexShader: 'out vec3 vW; void main(){ vec4 w = modelMatrix * vec4(position, 1.); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }',
      fragmentShader: /* glsl */ `${MARCH} uniform vec4 uK; // radius, length, strength, flat
        void main(){ vec3 e = (uBack * vec4(uCamPos, 1.)).xyz, wd = normalize(vW - uCamPos), d = (uBack * vec4(wd, 0.)).xyz; float R = uK.x, L = uK.y, S = uK.z; vec2 t; bool sq = uK.w > .5; vec3 half3 = sq ? vec3(R * 1.7, R * .95, 0.) : vec3(R * 1.35, R * 1.35, 0.);
          if (!hit(e, d, vec3(-half3.xy, 0.), vec3(half3.xy, L), t)) discard; float back = viewZ(texelFetch(uSceneDepth, ivec2(gl_FragCoord.xy), 0).r) / max(dot(wd, -vec3(viewMatrix[0].z, viewMatrix[1].z, viewMatrix[2].z)), .05); t.y = min(t.y, back); if (t.y <= t.x) discard;
          const int N = 34; float dt = (t.y - t.x) / float(N), j = texelFetch(uBlue, ivec2(gl_FragCoord.xy) & 63, 0).r; vec3 c = vec3(0.); float cell = R * (sq ? 1.75 : 2.05);
          for (int i = 0; i < N; i++){ vec3 p = e + d * (t.x + dt * (float(i) + j)); float z = clamp(p.z / L, 0., 1.), r = sq ? pow(pow(abs(p.x / (R * 1.28)), 4.) + pow(abs(p.y / (R * .55)), 4.), .25) : length(p.xy) / R;
            float n = texture(uN, vec3(p.xy / R * .16, p.z / R * .07 - uTau * 5.7)).r, m = texture(uN, vec3(p.xy / R * .42, p.z / R * .2 - uTau * 9.3)).b; r += (n - .5) * (.12 + .95 * z) + (m - .5) * .3 * z;
            float edge = mix(.93, .55, smoothstep(0., 1., z)) + .05 * cos(p.z / cell * 6.2832), f = fract(p.z / cell + .08) - .5, k = floor(p.z / cell + .08);
            float body = smoothstep(edge, edge * .45, r) * pow(1. - z, 1.5) * smoothstep(0., .02, z), skin = smoothstep(.34, .0, abs(r - edge * .86)) * pow(1. - z, 1.15), core = smoothstep(edge * .62, 0., r) * pow(1. - z, 1.1);
            float dia = pow(smoothstep(1.15, .0, r / (edge * .6) + abs(f) * 2.5), 1.6) * exp(-k * .42) * smoothstep(0., .4, p.z / cell) * smoothstep(1., .55, z), cone = smoothstep(.2, 0., abs(r - edge * .85 * (1. - 1.7 * abs(f)))) * exp(-k * .4) * .3 * step(abs(f), .5) * smoothstep(1., .5, z);
            c += dt / R * (vec3(1., .27, .05) * skin * 2.3 + vec3(1., .40, .12) * body * 1.7 + vec3(.42, .46, 1.) * core * exp(-z * 6.) * 2.6 + vec3(1., .52, .22) * core * 1.1 + vec3(1., .70, .42) * dia * 10. + vec3(1., .5, .24) * cone * 3.6) * (.75 + .5 * n); }
          o = vec4(c * S * airlight(vW).a, 0.); }` };
    this.shimmer = { glslVersion: THREE.GLSL3, ...over, depthTest: true,
      vertexShader: 'uniform vec3 uCamPos; out vec2 vQ; out vec3 vW; uniform vec4 uK; void main(){ vec3 a = (modelMatrix * vec4(0., 0., 0., 1.)).xyz, z = normalize((modelMatrix * vec4(0., 0., 1., 0.)).xyz); vec3 p = a + z * (position.y * uK.y), x = normalize(cross(z, uCamPos - p)); vQ = position.xy; vW = p + x * position.x * uK.x * (1.1 + 2.2 * position.y); gl_Position = projectionMatrix * viewMatrix * vec4(vW, 1.); }',
      fragmentShader: /* glsl */ `precision highp float; precision highp int; precision highp sampler3D;\n${COMMON} uniform sampler3D uN; uniform vec4 uK; uniform float uTau; in vec2 vQ; in vec3 vW; out vec4 o;
        void main(){ float a = smoothstep(1., .35, abs(vQ.x)) * smoothstep(0., .03, vQ.y) * pow(clamp(1. - vQ.y, 0., 1.), 1.4) * uK.z; vec3 q = vec3(vQ.x * .5, vQ.y * uK.y * .16 - uTau * 6., uTau * 1.3); vec2 n = vec2(texture(uN, q).r, texture(uN, q + .37).a) - .5; float z = viewZ(gl_FragCoord.z);
          vec2 uv = gl_FragCoord.xy / uResolution + n * a * .5 / z; if (viewZ(textureLod(uSceneDepth, uv, 0.).r) < z - .5) discard; o = vec4(textureLod(uSceneColor, uv, 0.).rgb, 1.) * smoothstep(0., .12, a); }` };
  }
  /** Flames are used again from script to script: a new material would have to be compiled in the middle of the film. */
  private readonly spare: Record<'flame' | 'haze', THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>[]> = { flame: [], haze: [] };
  load(list: Burner[]): void {
    for (const l of this.list) { this.spare.flame.push(...l.flames); this.spare.haze.push(...l.haze); } for (const m of [...this.spare.flame, ...this.spare.haze]) m.visible = false;
    const make = (g: THREE.BufferGeometry, m: THREE.ShaderMaterialParameters, order: number): THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial> => { const c = new THREE.ShaderMaterial({ ...m, uniforms: { ...this.engine.shared, uN: { value: this.noise }, uBack: { value: new THREE.Matrix4() }, uTau: { value: 0 }, uK: { value: new THREE.Vector4() } } }), e = new THREE.Mesh(g, c); e.frustumCulled = false; e.renderOrder = order; e.matrixAutoUpdate = false; this.group.add(e); return e; };
    this.list = list.map((b) => ({ b, flames: b.nozzles.map(() => { const old = this.spare.flame.pop(); if (old) return old; const m = make(this.box, this.flame, 6); veil(m); return m; }), haze: b.nozzles.map(() => this.spare.haze.pop() ?? make(this.sheet, this.shimmer, -5)) }));
  }
  update(tau: number, gain = 1): void {
    const p = new THREE.Vector3(), q = new THREE.Quaternion(), m = new THREE.Matrix4(), one = new THREE.Vector3(1, 1, 1), v = new THREE.Vector3(), a = new THREE.Vector3();
    for (const { b, flames, haze } of this.list) {
      const x = b.power(tau), on = Math.min(1, Math.max(0, x - 1)), flick = 1 + 0.05 * Math.sin(tau * 71) + 0.04 * Math.sin(tau * 117 + 1); b.path(tau, p); b.turn(tau, q); b.path(tau - 0.05, a); const speed = a.sub(p).length() / 0.05;
      b.nozzles.forEach((n, i) => {
        v.copy(n).applyQuaternion(q).add(p); m.compose(v, q, one); const R = b.radius, L = R * (5 + 11 * on) * flick, f = flames[i]!, h = haze[i]!; f.visible = on > 0.02; h.visible = x > 0.05;
        if (f.visible) { const wide = b.flat ? [R * 3.4, R * 1.9] as const : [R * 2.7, R * 2.7] as const; f.matrix.copy(m).scale(one.set(wide[0], wide[1], L)); one.set(1, 1, 1); f.matrixWorldNeedsUpdate = true; const u = f.material.uniforms; (u.uBack!.value as THREE.Matrix4).copy(m).invert(); (u.uK!.value as THREE.Vector4).set(R, L, (0.35 + 0.65 * on) * 2.1 * gain * flick, b.flat ? 1 : 0); u.uTau!.value = tau % 97; }
        if (h.visible) { h.matrix.copy(m); h.matrixWorldNeedsUpdate = true; const u = h.material.uniforms; (u.uK!.value as THREE.Vector4).set(R, 14 + Math.min(26, speed * 0.12), Math.min(1, 0.35 + x * 0.4), 0); u.uTau!.value = tau % 97; }
      });
    }
  }
}

export interface Cone { path: PathFn; turn: TurnFn; start: number; end: number; radius: number }

/** The cloud that forms around an aircraft near the speed of sound. Too thin for a veil: over clouds it only shows once the engine draws the clouds first. */
export class Cones {
  readonly group = new THREE.Group(); private list: { c: Cone; m: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial> }[] = []; private readonly box = new THREE.BoxGeometry(2, 2, 2);
  constructor(private readonly engine: Engine, private readonly noise: THREE.Texture) {}
  private readonly spare: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>[] = [];
  load(list: Cone[]): void {
    for (const l of this.list) { l.m.visible = false; this.spare.push(l.m); }
    this.list = list.map((c) => {
      const old = this.spare.pop(); if (old) return { c, m: old };
      const m = new THREE.Mesh(this.box, new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, ...over, side: THREE.BackSide, depthTest: false, uniforms: { ...this.engine.shared, uN: { value: this.noise }, uBack: { value: new THREE.Matrix4() }, uSun: { value: new THREE.Vector3() }, uTau: { value: 0 }, uK: { value: new THREE.Vector4() } },
        vertexShader: 'out vec3 vW; void main(){ vec4 w = modelMatrix * vec4(position, 1.); vW = w.xyz; gl_Position = projectionMatrix * viewMatrix * w; }',
        fragmentShader: /* glsl */ `${MARCH} uniform vec4 uK; uniform vec3 uSun; // strength, time
          float dens(vec3 p){ float r = length(p.xy), z = p.z; float s = (z + .42) / .62; if (s < 0. || z > .26) return 0.; float a = atan(p.x, p.y), out1 = mix(.14, .90, pow(clamp(s, 0., 1.), .66));
            vec3 dirc = vec3(p.xy / max(r, .05) * .55, z * .35 - uTau * 1.7); float n = texture(uN, dirc).r, f = texture(uN, vec3(p.xy * .5, z * .8 - uTau * 3.)).b, rim = out1 * (1. + (n - .5) * .22);
            float shell = smoothstep(rim, rim - .34 * clamp(s, .25, 1.), r) * smoothstep(rim - .62 * clamp(s, .25, 1.), rim - .26 * clamp(s, .25, 1.), r) * mix(1.7, .35, smoothstep(.12, .85, r)), end = smoothstep(.20 + (n - .5) * .10 - r * r * .1, .13 - r * r * .1, z), front = smoothstep(.0, .55, s);
            float ray = texture(uN, vec3(p.xy / max(r, .05) * .9, uTau * .35 + z * .12)).b; return shell * end * front * (.12 + 1.5 * f * smoothstep(.25, .75, n)) * mix(.45, 1.35, smoothstep(.2, .8, ray)) * mix(.35, 1.6, smoothstep(-.16, .12, z)); }
          void main(){ vec3 e = (uBack * vec4(uCamPos, 1.)).xyz, wd = normalize(vW - uCamPos), d = (uBack * vec4(wd, 0.)).xyz; vec2 t; if (!hit(e, d, vec3(-1., -1., -.45), vec3(1., 1., .3), t)) discard;
            float back = viewZ(texelFetch(uSceneDepth, ivec2(gl_FragCoord.xy), 0).r) / max(dot(wd, -vec3(viewMatrix[0].z, viewMatrix[1].z, viewMatrix[2].z)), .05); t.y = min(t.y, back); if (t.y <= t.x) discard;
            const int N = 44; float dt = (t.y - t.x) / float(N), j = texelFetch(uBlue, ivec2(gl_FragCoord.xy) & 63, 0).r, T = 1.; vec3 c = vec3(0.); float mu = dot(wd, uSunDir), ph = .6 + .8 * phaseHG(mu, .6) * 4. * TG_PI * .5; float R = uK.z;
            for (int i = 0; i < N; i++){ vec3 p = e + d * (t.x + dt * (float(i) + j)); float k = dens(p); if (k < .004) continue; float s = dens(p + uSun * .08) + dens(p + uSun * .2) * 1.5, a = 1. - exp(-k * dt * R * .13 * uK.x); c += T * a * (uSunColor / TG_PI * exp(-s * .9) * ph + uSkyColor * .95); T *= 1. - a; if (T < .02) break; }
            float al = 1. - T; if (al < .003) discard; vec4 air = airlight(vW); o = vec4(c * .93 * air.a + air.rgb * al, al); }` }));
      m.frustumCulled = false; m.renderOrder = 5; m.matrixAutoUpdate = false; this.group.add(m); return { c, m };
    });
  }
  update(tau: number): void {
    const p = new THREE.Vector3(), q = new THREE.Quaternion(), s = new THREE.Vector3();
    for (const { c, m } of this.list) {
      const k = THREE.MathUtils.smoothstep(tau, c.start, c.start + 0.7) * (1 - THREE.MathUtils.smoothstep(tau, c.end - 0.7, c.end)) * (0.8 + 0.2 * Math.sin(tau * 5.3) * Math.sin(tau * 3.1 + 1)); m.visible = k > 0.01; if (!m.visible) continue;
      c.path(tau, p); c.turn(tau, q); m.matrix.compose(p, q, s.setScalar(c.radius)); m.matrixWorldNeedsUpdate = true; const u = m.material.uniforms; (u.uBack!.value as THREE.Matrix4).copy(m.matrix).invert(); (u.uSun!.value as THREE.Vector3).copy(this.engine.frame.light.sunDir).transformDirection(u.uBack!.value as THREE.Matrix4); (u.uK!.value as THREE.Vector4).set(k, 0, c.radius, 0); u.uTau!.value = tau % 97;
    }
  }
}
