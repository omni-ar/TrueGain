import * as THREE from 'three';
import { COMMON } from './glsl';
import { hdrTarget, Pass } from './pass';
import type { LightState, Shared } from './types';

// Single scattering through a real-sized atmosphere, with a cheap term for light that bounces more than once.
const AIR = /* glsl */ `
const float R0 = 6360e3, R1 = 6420e3; const vec3 BR = vec3(5.8e-6, 13.5e-6, 33.1e-6); const float BM = 4e-6;
float edge(vec3 p, vec3 d, float r){ float b = dot(p, d), c = dot(p, p) - r * r, q = b * b - c; return q < 0. ? -1. : -b + sqrt(q); }
vec2 depthTo(vec3 p, vec3 d){ float t = edge(p, d, R1) / 8.; vec2 s = vec2(0.); for (int i = 0; i < 8; i++){ float h = length(p + d * t * (float(i) + .5)) - R0; s += exp(-max(h, 0.) / vec2(8000., 1200.)) * t; } return s; }
vec3 through(vec2 od){ return exp(-(BR * od.x + BM * 1.1 * od.y + vec3(.65, 1.881, .085) * 1e-6 * od.x)); }
vec3 scatter(vec3 d, vec3 sun, float E){
  vec3 p = vec3(0., R0 + 300., 0.); float t = edge(p, d, R1); float b = dot(p, d), c = dot(p, p) - R0 * R0, q = b * b - c; if (b < 0. && q > 0.) t = min(t, -b - sqrt(q));
  const int N = 28; vec2 od = vec2(0.); vec3 r = vec3(0.), m = vec3(0.), ms = vec3(0.); float last = 0.;
  for (int i = 0; i < N; i++){
    float f = (float(i) + 1.) / float(N), at = t * f * f, dt = at - last; vec3 x = p + d * (last + dt * .5); last = at;
    float h = length(x) - R0; vec2 k = exp(-max(h, 0.) / vec2(8000., 1200.)) * dt; od += k;
    float bs = dot(x, sun), cs = dot(x, x) - R0 * R0, shade = bs > 0. ? 1. : smoothstep(2e10, -2e10, bs * bs - cs);
    vec3 T = through(od + depthTo(x, sun)) * shade; r += T * k.x; m += T * k.y; ms += through(od) * k.x * smoothstep(-.18, .25, sun.y);
  }
  float mu = dot(d, sun), g = .78; float pr = 3. / (16. * 3.14159) * (1. + mu * mu), pm = 3. / (8. * 3.14159) * (1. - g * g) * (1. + mu * mu) / ((2. + g * g) * pow(1. + g * g - 2. * g * mu, 1.5));
  return E * (r * BR * pr + m * BM * pm + ms * BR * .022);
}
`;

const E = 20;

/** Sunlight after passing through the air, for the given height of the sun. */
function sunlight(dir: THREE.Vector3): THREE.Color {
  const r0 = 6360e3, r1 = 6420e3, y = Math.max(dir.y, -0.02), p = r0 + 300;
  const b = p * y, t = -b + Math.sqrt(Math.max(0, b * b - p * p + r1 * r1)), n = 64;
  let a = 0, m = 0;
  for (let i = 0; i < n; i++) {
    const s = (t * (i + 0.5)) / n, h = Math.max(0, Math.sqrt(p * p + s * s + 2 * s * b) - r0);
    a += (Math.exp(-h / 8000) * t) / n; m += (Math.exp(-h / 1200) * t) / n;
  }
  const f = (br: number, oz: number): number => E * Math.exp(-((br + oz) * a + 4.4e-6 * m)) * THREE.MathUtils.smoothstep(dir.y, -0.03, 0.02);
  return new THREE.Color(f(5.8e-6, 0.65e-6), f(13.5e-6, 1.881e-6), f(33.1e-6, 0.085e-6));
}

export class Sky {
  readonly lut = hdrTarget(512, 256, { wrapS: THREE.RepeatWrapping });
  private readonly bake: Pass;
  private readonly average: Pass;
  private readonly tiny = hdrTarget(1, 1, { type: THREE.FloatType });
  private readonly envScene = new THREE.Scene();
  private readonly ground = { value: new THREE.Color(0.05, 0.06, 0.07) };
  private readonly dome: Pass;
  private pmrem: THREE.PMREMGenerator | null = null;
  private envTarget: THREE.WebGLRenderTarget | null = null;

  constructor(private readonly shared: Shared) {
    this.bake = new Pass(`${AIR} uniform vec3 uSun; void main(){ float a = (vUv.x - .5) * 6.2831853, s = vUv.y * 2. - 1., y = sign(s) * s * s, c = sqrt(max(0., 1. - y * y)); o = vec4(scatter(vec3(sin(a) * c, y, cos(a) * c), uSun, ${E.toFixed(1)}), 1.); }`,
      { uSun: { value: new THREE.Vector3(0, 1, 0) } });
    this.average = new Pass(`uniform sampler2D uMap; void main(){ vec3 s = vec3(0.); float w = 0.; for (int i = 0; i < 24; i++) for (int j = 0; j < 8; j++){ float y = (float(j) + .5) / 8.; s += textureLod(uMap, vec2((float(i) + .5) / 24., .5 + .5 * sqrt(y)), 0.).rgb * y; w += y; } o = vec4(s / w, 1.); }`,
      { uMap: { value: this.lut.texture } });
    // The visible sky: scattered light, the sun's disc, and stars once it is dark enough.
    this.dome = new Pass(`${COMMON}
      void main(){
        vec3 d = normalize(worldAt(vUv, 1.) - uCamPos); vec3 c = skyRadiance(d); float mu = dot(d, uSunDir);
        float disc = smoothstep(.999955, .99998, mu), lim = sqrt(max(0., 1. - pow(clamp((1. - mu) / .000045, 0., 1.), 2.)));
        c += uSunColor * disc * (.4 + .6 * lim) * 900. * smoothstep(-.012, .004, d.y);
        vec3 g = floor(d * 420.); float st = step(.9988, hash13(g)) * smoothstep(.06, 0., dot(c, vec3(.33))) * smoothstep(0., .25, d.y); c += st * hash13(g + 7.) * .09;
        o = vec4(c, 1.); }`, { ...shared });
    const ball = new THREE.Mesh(new THREE.SphereGeometry(10, 48, 32), new THREE.ShaderMaterial({
      side: THREE.BackSide, depthWrite: false, toneMapped: false, uniforms: { ...shared, uGround: this.ground },
      vertexShader: 'varying vec3 vD; void main(){ vD = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }',
      fragmentShader: `${COMMON} uniform vec3 uGround; varying vec3 vD; void main(){ vec3 d = normalize(vD); vec3 s = skyRadiance(d) + uSunColor * pow(max(dot(d, uSunDir), 0.), 1800.) * 60.; vec3 g = uGround * (uSkyColor + uSunColor * max(uSunDir.y, 0.) / TG_PI); gl_FragColor = vec4(mix(g, s, smoothstep(-.04, .02, d.y)), 1.); }`,
    }));
    this.envScene.add(ball);
  }

  /** Recompute the sky for a sun direction. Costs a few milliseconds, so do it on zone changes, not every frame. */
  relight(renderer: THREE.WebGLRenderer, light: LightState, ground: THREE.Color): THREE.Texture {
    light.sunColor.copy(sunlight(light.sunDir));
    this.bake.material.uniforms.uSun!.value.copy(light.sunDir);
    this.bake.render(renderer, this.lut);
    this.average.render(renderer, this.tiny);
    const px = new Float32Array(4);
    renderer.readRenderTargetPixels(this.tiny, 0, 0, 1, 1, px);
    light.skyColor.setRGB(px[0]!, px[1]!, px[2]!);
    this.shared.uSkyLUT.value = this.lut.texture;
    this.shared.uSunDir.value.copy(light.sunDir); this.shared.uSunColor.value.copy(light.sunColor); this.shared.uSkyColor.value.copy(light.skyColor);
    this.ground.value.copy(ground);
    this.pmrem ??= new THREE.PMREMGenerator(renderer);
    const old = this.envTarget;
    this.envTarget = this.pmrem.fromScene(this.envScene, 0, 0.1, 50);
    old?.dispose();
    return this.envTarget.texture;
  }

  draw(renderer: THREE.WebGLRenderer, target: THREE.WebGLRenderTarget): void { this.dome.render(renderer, target); }
}
