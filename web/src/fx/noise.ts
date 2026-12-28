import * as THREE from 'three';
import type { Engine } from '../engine/engine';
import { FULLSCREEN_VERT } from '../engine/glsl';

/** Runs a fragment shader over a target without going through Pass, which cannot reach layers or tiles. */
function painter(fragment: string, uniforms: Record<string, THREE.IUniform>): { scene: THREE.Scene; material: THREE.ShaderMaterial } {
  const material = new THREE.ShaderMaterial({ glslVersion: THREE.GLSL3, vertexShader: FULLSCREEN_VERT, fragmentShader: `precision highp float; precision highp int; precision highp sampler3D; in vec2 vUv;\n${fragment}`, uniforms, depthTest: false, depthWrite: false, toneMapped: false });
  const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(9), 3)); const m = new THREE.Mesh(g, material), scene = new THREE.Scene(); m.frustumCulled = false; scene.add(m); return { scene, material };
}
const eye = new THREE.Camera();

/** Tiling 3D noise: r soft fbm, g billows like cauliflower, b finer billows, a another soft field for warping. */
export function noise3(engine: Engine): THREE.Texture {
  const n = 64, t = new THREE.WebGL3DRenderTarget(n, n, n, { format: THREE.RGBAFormat, type: THREE.UnsignedByteType, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter, depthBuffer: false });
  t.texture.wrapS = t.texture.wrapT = t.texture.wrapR = THREE.RepeatWrapping;
  const p = painter(`layout(location = 0) out vec4 o; uniform float uZ;
    vec3 h3(vec3 p, float n){ p = mod(p, n); vec3 q = fract(p * vec3(.1031, .1030, .0973) + .017 * n); q += dot(q, q.yxz + 33.33); return fract((q.xxy + q.yxx) * q.zyx); }
    float soft(vec3 p, float n){ vec3 i = floor(p), f = fract(p), u = f * f * f * (f * (f * 6. - 15.) + 10.); float r = 0.;
      for (int k = 0; k < 8; k++){ vec3 c = vec3(k & 1, (k >> 1) & 1, k >> 2), g = h3(i + c, n) * 2. - 1.; vec3 w = mix(1. - u, u, c); r += w.x * w.y * w.z * dot(g, f - c); } return r; }
    float cells(vec3 p, float n){ vec3 i = floor(p), f = fract(p); float d = 9.; for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++){ vec3 c = vec3(x, y, z), q = c + h3(i + c, n) - f; d = min(d, dot(q, q)); } return 1. - sqrt(d); }
    void main(){ vec3 p = vec3(vUv, uZ);
      float a = soft(p * 4., 4.) + .5 * soft(p * 8., 8.) + .25 * soft(p * 16., 16.) + .125 * soft(p * 32., 32.), b = cells(p * 4., 4.) * .6 + cells(p * 8., 8.) * .28 + cells(p * 16., 16.) * .12, c = cells(p * 9., 9.) * .65 + cells(p * 18., 18.) * .35, d = soft(p * 3. + 7., 3.) + .5 * soft(p * 6. + 3., 6.);
      o = vec4(clamp(.5 + a * .75, 0., 1.), clamp(b * 1.35 - .1, 0., 1.), clamp(c * 1.3 - .1, 0., 1.), clamp(.5 + d * .8, 0., 1.)); }`, { uZ: { value: 0 } });
  const r = engine.renderer, old = r.getRenderTarget(); for (let i = 0; i < n; i++) { p.material.uniforms.uZ!.value = (i + 0.5) / n; r.setRenderTarget(t, i); r.render(p.scene, eye); } r.setRenderTarget(old); p.material.dispose(); return t.texture;
}

/**
 * Sixteen puffs of smoke, marched once and kept as pictures: the light that gets through from six sides, so that they can be lit by any sun later.
 * First texture: from the right, left, top; opacity. Second: from below, behind, the front; how hot the middle is. Tiles 0-7 are wispy, 8-15 billowing.
 */
export function puffAtlas(engine: Engine, noise: THREE.Texture): [THREE.Texture, THREE.Texture] {
  const tile = engine.frame.quality.tier === 0 ? 128 : 256, n = tile * 4, t = new THREE.WebGLRenderTarget(n, n, { count: 2, format: THREE.RGBAFormat, type: THREE.UnsignedByteType, depthBuffer: false, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter });
  const p = painter(`layout(location = 0) out vec4 a; layout(location = 1) out vec4 b; uniform sampler3D uN; uniform float uI;
    float dens(vec3 p){ float r = length(p); if (r > .97) return 0.; vec3 s = vec3(fract(uI * .377), fract(uI * .619), fract(uI * .853)), w = (texture(uN, p * .21 + s.zxy).arb - .5) * .16;
      if (uI < 7.5){ float n = texture(uN, p * .24 + s + w).r * .72 + texture(uN, p * .62 + s).r * .28; return smoothstep(.02, .55, (1. - r * 1.06) * 1.05 + (n - .55) * 1.75) * smoothstep(.97, .8, r); }
      float n = texture(uN, p * .15 + s + w).g * .52 + texture(uN, p * .36 + s.yzx).g * .31 + texture(uN, p * .9 + s).b * .17; return smoothstep(0., .34, .66 + (n - .5) * 1.75 - r) * smoothstep(.97, .74, r); }
    void main(){ vec2 q = vUv * 2. - 1.; vec3 D[6] = vec3[6](vec3(1, 0, 0), vec3(-1, 0, 0), vec3(0, 1, 0), vec3(0, -1, 0), vec3(0, 0, -1), vec3(0, 0, 1)); float L[6] = float[6](0., 0., 0., 0., 0., 0.); float T = 1., heat = 0.; bool thin = uI < 7.5; float k = thin ? 3.2 : 5.5;
      const int N = 40; float dz = 2. / float(N);
      for (int i = 0; i < N; i++){ vec3 p = vec3(q, 1. - (float(i) + .5) * dz); float d = dens(p); if (d < .004) continue; float e = 1. - exp(-d * k * dz), w = T * e;
        for (int j = 0; j < 6; j++){ float s = 0., at = .05; for (int m = 0; m < 5; m++){ s += dens(p + D[j] * at) * (.05 + .05 * float(m)); at += .07 + .05 * float(m); } L[j] += w * (exp(-s * k * .9) * .8 + exp(-s * k * .22) * .2); }
        heat += w * smoothstep(.75, .1, length(p)) * mix(.35, 1., texture(uN, p * .45 + .3).b); T *= 1. - e; if (T < .01) break; }
      float A = 1. - T, i = 1. / max(A, 1e-3); a = vec4(L[0] * i, L[1] * i, L[2] * i, A); b = vec4(L[3] * i, L[4] * i, L[5] * i, heat * i); }`, { uN: { value: noise }, uI: { value: 0 } });
  const r = engine.renderer, old = r.getRenderTarget(); for (let i = 0; i < 16; i++) { p.material.uniforms.uI!.value = i; t.viewport.set((i % 4) * tile, Math.floor(i / 4) * tile, tile, tile); r.setRenderTarget(t); r.render(p.scene, eye); } t.viewport.set(0, 0, n, n); r.setRenderTarget(old); p.material.dispose(); return [t.textures[0]!, t.textures[1]!];
}
