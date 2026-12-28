import * as THREE from 'three';
import { COMMON } from './glsl';
import { hdrTarget, Pass } from './pass';
import type { Frame, Shared } from './types';

const LEVELS = 6;

/** Everything a lens and film add: haze-lit shafts, bloom, the horizontal streaks of an anamorphic lens, ghosts, tone curve and grain. */
export class Post {
  /** 0..1: flying into cloud. Used to hide cuts. */
  whiteout = 0;
  /** 0..1 strength of lens effects. */
  lens = 1;
  exposure = 1;
  private down: THREE.WebGLRenderTarget[] = [];
  private up: THREE.WebGLRenderTarget[] = [];
  private streak: THREE.WebGLRenderTarget[] = [];
  private rays: THREE.WebGLRenderTarget[] = [];
  private readonly sunUv = { value: new THREE.Vector3() };
  private readonly src = { value: null as THREE.Texture | null };
  private readonly src2 = { value: null as THREE.Texture | null };
  private readonly texel = { value: new THREE.Vector2() };
  private readonly step = { value: 1 };
  private readonly soft: Pass; private readonly half: Pass; private readonly tent: Pass; private readonly wide: Pass;
  private readonly mask: Pass; private readonly radial: Pass; private readonly final: Pass;

  constructor(shared: Shared) {
    const u = { uSrc: this.src, uSrc2: this.src2, uTexel: this.texel, uStep: this.step };
    const head = 'uniform sampler2D uSrc, uSrc2; uniform vec2 uTexel; uniform float uStep;\n';
    // Karis average on the first step stops single bright pixels from flickering.
    this.soft = new Pass(`${head} vec3 k(vec2 q){ vec3 c = min(textureLod(uSrc, q, 0.).rgb, vec3(400.)); return c / (1. + max(c.r, max(c.g, c.b))); }
      void main(){ vec3 c = k(vUv + uTexel * vec2(-.5)) + k(vUv + uTexel * vec2(.5)) + k(vUv + uTexel * vec2(.5, -.5)) + k(vUv + uTexel * vec2(-.5, .5)); c *= .25; o = vec4(c / max(1e-3, 1. - max(c.r, max(c.g, c.b))), 1.); }`, u);
    this.half = new Pass(`${head} void main(){ vec3 c = textureLod(uSrc, vUv, 0.).rgb * .25; for (int i = 0; i < 4; i++){ vec2 s = vec2(i < 2 ? -1. : 1., (i & 1) == 0 ? -1. : 1.); c += textureLod(uSrc, vUv + s * uTexel, 0.).rgb * .125; c += textureLod(uSrc, vUv + (i < 2 ? vec2(s.y * 2., 0.) : vec2(0., s.y * 2.)) * uTexel, 0.).rgb * .0625; } o = vec4(c, 1.); }`, u);
    this.tent = new Pass(`${head} void main(){ vec3 c = vec3(0.); for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) c += textureLod(uSrc, vUv + vec2(x, y) * uTexel, 0.).rgb * float((2 - abs(x)) * (2 - abs(y))) / 16.; o = vec4(mix(textureLod(uSrc2, vUv, 0.).rgb, c, .62), 1.); }`, u);
    this.wide = new Pass(`${head} void main(){ vec3 c = vec3(0.); float w = 0.; for (int i = -4; i <= 4; i++){ float g = exp(-abs(float(i)) * .42); vec3 s = textureLod(uSrc, vUv + vec2(float(i) * uStep * uTexel.x, 0.), 0.).rgb; if (uStep < 1.5) s = clamp(s - 14., 0., 60.); c += s * g; w += g; } o = vec4(c / w, 1.); }`, u);
    this.mask = new Pass(`${COMMON} uniform sampler2D uSrc; uniform vec3 uSunUv; void main(){ float d = textureLod(uSceneDepth, vUv, 0.).r; vec2 q = (vUv - uSunUv.xy) * vec2(uResolution.x / uResolution.y, 1.); vec3 c = max(min(textureLod(uSrc, vUv, 0.).rgb, vec3(14.)) - uSkyColor * 2., 0.); o = vec4(c * smoothstep(.55, .0, length(q)) * step(.99999, d) * uSunUv.z, 1.); }`, { ...shared, uSrc: this.src, uSunUv: this.sunUv });
    this.radial = new Pass(`${COMMON} uniform sampler2D uSrc; uniform vec3 uSunUv; uniform float uStep; void main(){ vec2 d = (uSunUv.xy - vUv) * uStep / 24.; float j = textureLod(uBlue, gl_FragCoord.xy / 64., 0.).r; vec3 c = vec3(0.); float w = 1., s = 0.; for (int i = 0; i < 24; i++){ c += textureLod(uSrc, vUv + d * (float(i) + j), 0.).rgb * w; s += w; w *= .955; } o = vec4(c / s, 1.); }`, { ...shared, uSrc: this.src, uSunUv: this.sunUv, uStep: this.step });
    this.final = new Pass(`${COMMON}
      uniform sampler2D uImage, uBloom, uStreak, uRays; uniform vec3 uSunUv; uniform float uExposure, uWhite, uLens;
      vec3 agx(vec3 v){
        v = mat3(.842479062253094, .0423282422610123, .0423756549057051, .0784335999999992, .878468636469772, .0784336, .0792237451477643, .0791661274605434, .879142973793104) * v;
        v = clamp((log2(max(v, 1e-10)) + 12.47393) / 16.5, 0., 1.); vec3 a = v * v, b = a * a;
        v = 15.5 * b * a - 40.14 * b * v + 31.96 * b - 6.868 * a * v + .4298 * a + .1191 * v - .00232;
        v = mat3(1.19687900512017, -.0528968517574562, -.0529716355144438, -.0980208811401368, 1.15190312990417, -.0980434501171241, -.0990297440797205, -.0989611768448433, 1.15107367264116) * v;
        return max(v, 0.); }
      vec3 image(vec2 q){ return textureLod(uImage, q, 0.).rgb; }
      vec3 ghosts(vec2 q){ vec3 g = vec3(0.); vec2 c = uSunUv.xy - .5; float asp = uResolution.x / uResolution.y;
        for (int i = 0; i < 5; i++){ float f = float(i); vec2 at = .5 - c * (-.35 + f * .42); vec2 e = (q - at) * vec2(asp * 1.9, 1.) / (.028 + .03 * hash12(vec2(f, 3.))); float r = length(e); g += mix(vec3(.3, .55, 1.), vec3(1., .6, .3), hash12(vec2(f, 9.))) * (smoothstep(1., .86, r) * .35 + smoothstep(.12, .0, abs(r - .93)) * .5); } return g; }
      void main(){
        vec2 c = vUv - .5; float r2 = dot(c * vec2(1., .55), c * vec2(1., .55));
        vec2 ca = c * r2 * .010 * uLens; vec3 col = vec3(image(vUv - ca).r, image(vUv).g, image(vUv + ca).b);
        vec3 bloom = textureLod(uBloom, vUv, 0.).rgb, st = textureLod(uStreak, vUv, 0.).rgb;
        col = mix(col, bloom, .055 + .03 * uLens);
        col += st * vec3(.55, .78, 1.25) * .1 * uLens;
        vec3 rays = textureLod(uRays, vUv, 0.).rgb; col += rays * .34;
        float seen = smoothstep(1.5, 9., dot(textureLod(uRays, clamp(uSunUv.xy, .01, .99), 0.).rgb, vec3(.33))) * uSunUv.z;
        col += ghosts(vUv) * uSunColor * .006 * seen * uLens;
        col *= uExposure * mix(1., smoothstep(.62, .12, r2), .5 * uLens);
        vec3 white = (uSkyColor * 1.5 + uSunColor * .09) * uExposure; col = mix(col, white, uWhite);
        col = agx(col); float l = dot(col, vec3(.2126, .7152, .0722)); col = pow(max(col, 0.), vec3(1.12)); col = mix(vec3(l), col, 1.18);
        float g = hash12(gl_FragCoord.xy + fract(uTime * 7.13) * 311.) - .5; col += g * .022 * (1. - l * .7);
        o = vec4(clamp(col, 0., 1.), 1.); }`,
      { ...shared, uImage: { value: null }, uBloom: { value: null }, uStreak: { value: null }, uRays: { value: null }, uSunUv: this.sunUv, uExposure: { value: 1 }, uWhite: { value: 0 }, uLens: { value: 1 } });
  }

  resize(w: number, h: number): void {
    for (const t of [...this.down, ...this.up, ...this.streak, ...this.rays]) t.dispose();
    this.down = Array.from({ length: LEVELS }, (_, i) => hdrTarget(w >> (i + 1), h >> (i + 1)));
    this.up = Array.from({ length: LEVELS - 1 }, (_, i) => hdrTarget(w >> (i + 1), h >> (i + 1)));
    this.streak = [0, 1].map(() => hdrTarget(w >> 2, h >> 3));
    this.rays = [0, 1].map(() => hdrTarget(w >> 2, h >> 2));
  }

  private run(p: Pass, r: THREE.WebGLRenderer, from: THREE.Texture, to: THREE.WebGLRenderTarget, w: number, h: number): void {
    this.src.value = from; this.texel.value.set(1 / w, 1 / h); p.render(r, to);
  }

  render(f: Frame, image: THREE.Texture): void {
    const r = f.renderer, s = new THREE.Vector3().copy(f.camera.position).addScaledVector(f.light.sunDir, 1e4).project(f.camera);
    const ahead = f.camera.getWorldDirection(new THREE.Vector3()).dot(f.light.sunDir);
    this.sunUv.value.set(s.x * 0.5 + 0.5, s.y * 0.5 + 0.5, THREE.MathUtils.smoothstep(ahead, 0.35, 0.65));
    const d = this.down, u = this.up;
    this.run(this.soft, r, image, d[0]!, f.width, f.height);
    for (let i = 1; i < LEVELS; i++) this.run(this.half, r, d[i - 1]!.texture, d[i]!, d[i - 1]!.width, d[i - 1]!.height);
    let last = d[LEVELS - 1]!;
    for (let i = LEVELS - 2; i >= 0; i--) { this.src2.value = d[i]!.texture; this.run(this.tent, r, last.texture, u[i]!, last.width, last.height); last = u[i]!; }
    let a = this.streak[0]!, b = this.streak[1]!;
    this.step.value = 1; this.run(this.wide, r, d[1]!.texture, a, d[1]!.width, d[1]!.height);
    for (const k of [3, 9, 20]) { this.step.value = k; this.run(this.wide, r, a.texture, b, a.width, a.height); [a, b] = [b, a]; }
    this.src.value = image; this.mask.render(r, this.rays[0]!);
    this.step.value = 0.9; this.src.value = this.rays[0]!.texture; this.radial.render(r, this.rays[1]!);
    this.step.value = 0.28; this.src.value = this.rays[1]!.texture; this.radial.render(r, this.rays[0]!);
    const m = this.final.material.uniforms;
    m.uImage!.value = image; m.uBloom!.value = last.texture; m.uStreak!.value = a.texture; m.uRays!.value = this.rays[0]!.texture;
    m.uExposure!.value = this.exposure * f.light.exposure; m.uWhite!.value = this.whiteout; m.uLens!.value = this.lens;
    this.final.render(r, null);
  }
}
