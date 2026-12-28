import * as THREE from 'three';
import { hdrTarget, Pass } from '../engine/pass';
import { renderLayer } from './_cloudPass';

/** What the wind has done to one stretch of water. Angles are degrees, 0 = towards minus z, 90 = towards plus x. */
export interface SeaState {
  wind: number;
  windAngle: number;
  /** Distance in metres over which the wind has been blowing. */
  fetch: number;
  /** Long waves that arrived from somewhere else. */
  swell: { height: number; length: number; angle: number };
  /** How far crests lean together, 0..1.3. */
  chop: number;
}

export const CASCADES = 4;
// Sizes share no common factor, and each tile is turned differently, so the pattern never lines up with itself.
const TILE = [1259, 241, 46.3, 8.9] as const;
const TURN = [0.31, -0.52, 1.13, 0.77] as const;
const G = 9.81;
/** Whitecaps remember this many moments, this far apart in seconds. */
const TICK = 0.4, GROUPS = 4;

const WAVES = /* glsl */ `
uniform int uN; uniform vec4 uTile, uTurn;
ivec3 cell(){ ivec2 p = ivec2(gl_FragCoord.xy), t = p / uN; return ivec3(p - t * uN, t.x + t.y * 2); }
vec2 waveOf(ivec2 n, int c){ vec2 m = vec2(n) - float(uN) * step(float(uN / 2), vec2(n)); vec2 k = 6.28318531 * m / uTile[c]; float a = uTurn[c], s = sin(a), q = cos(a); return vec2(q * k.x - s * k.y, s * k.x + q * k.y); }
float omega(float k){ return sqrt(9.81 * k * (1. + 7.4e-6 * k * k)); }
`;
/** How much a wave squeezes the surface at its crest. Waves running with the wind count most, so whitecaps form lines and not spots. */
const SQUEEZE = 'uniform vec2 uWindTo; float squeeze(vec2 kv, float k){ float c = dot(kv, uWindTo) / k; return k * uChop * exp(-k * k * .16) * (.12 + 1.05 * c * c); }';

/**
 * JONSWAP sea with directional spreading. All tiles live side by side in one picture, so the whole
 * transform costs 8 draws per frame. Results are three texture arrays with mipmaps; the third holds
 * squares of the second, which lets a far pixel know how rough the water inside it is.
 */
export class OceanSim {
  readonly out: THREE.WebGLArrayRenderTarget;
  private readonly spectrum: THREE.WebGLRenderTarget;
  private readonly ping: THREE.WebGLRenderTarget[];
  private readonly hist: THREE.WebGLRenderTarget[];
  private readonly histTemp: THREE.WebGLRenderTarget;
  private readonly histGroup: number[] = Array.from({ length: GROUPS }, () => NaN);
  private readonly make: Pass; private readonly evolve: Pass; private readonly past: Pass;
  private readonly fft2: Pass; private readonly fft1: Pass; private readonly gather: Pass;
  private readonly chop = { value: 1 };
  private readonly windTo = { value: new THREE.Vector2() };
  private readonly passes: { radix: number; ns: number; axis: THREE.Vector2 }[] = [];

  constructor(readonly size: 128 | 256, renderer: THREE.WebGLRenderer) {
    const n = size, full = renderer.extensions.has('EXT_color_buffer_float') && renderer.extensions.has('OES_texture_float_linear') ? THREE.FloatType : THREE.HalfFloatType;
    const grid = (count: number): THREE.WebGLRenderTarget => hdrTarget(n * 2, n * 2, { type: full, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter, count });
    this.spectrum = grid(1); this.ping = [grid(2), grid(2)]; this.histTemp = grid(1); this.hist = Array.from({ length: GROUPS }, () => grid(1));

    const o = { type: THREE.HalfFloatType, format: THREE.RGBAFormat, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, wrapS: THREE.RepeatWrapping, wrapT: THREE.RepeatWrapping, depthBuffer: false, generateMipmaps: true, mipmapsAutoUpdate: false, anisotropy: Math.min(8, renderer.capabilities.getMaxAnisotropy()) } as const;
    this.out = new THREE.WebGLArrayRenderTarget(n, n, CASCADES, o);
    for (let i = 1; i < 3; i++) { const t = new THREE.DataArrayTexture(null, n, n, CASCADES); const { depthBuffer: _, ...tex } = o; t.setValues({ ...tex, flipY: false }); (t as { isRenderTargetTexture: boolean }).isRenderTargetTexture = true; this.out.textures[i] = t; }

    const u = { uN: { value: n }, uTile: { value: new THREE.Vector4(...TILE) }, uTurn: { value: new THREE.Vector4(...TURN) }, uTime: { value: 0 } };
    this.make = new Pass(`${WAVES}
      uniform vec4 uWind, uSwell, uLow, uHigh; uniform float uSwellAngle;
      uvec3 pcg(uvec3 v){ v = v * 1664525u + 1013904223u; v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; v ^= v >> 16u; v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y; return v; }
      vec2 gauss(ivec2 n, int c){ vec2 u = (vec2(pcg(uvec3(uvec2(n), uint(c * 7 + 3))).xy >> 8u) + .5) / 16777216.; return sqrt(-2. * log(u.x)) * vec2(cos(6.28318531 * u.y), sin(6.28318531 * u.y)); }
      float norm(float s){ return s < 5. ? (((-.000564 * s + .00776) * s - .044) * s + .192) * s + .163 : (((-4.8e-8 * s + 1.07e-5) * s - 9.53e-4) * s + 5.9e-2) * s + .393; }
      float spread(float w, float wp, float a){ float r = w / wp, s = r <= 1. ? 6.97 * pow(r, 4.06) : 9.77 * pow(r, -2.33 - 1.45 * (uWind.x * wp / 9.81 - 1.17)); s = clamp(s, .4, 40.); return norm(s) * pow(max(abs(cos(a * .5)), 1e-4), 2. * s); }
      float energy(vec2 kv){
        float k = length(kv), w = omega(k), a = atan(kv.x, -kv.y), wp = uWind.z;
        float r = wp / w, sg = w <= wp ? .07 : .09, d = (w - wp) / (sg * wp);
        float S = uWind.w * 96.2 / pow(w, 5.) * exp(-1.25 * r * r * r * r) * pow(3.3, exp(-.5 * d * d));
        // Real seas carry more short chop than the formula gives.
        S *= mix(1., 1.7, smoothstep(1.6, 4., w / wp));
        // Short ripples are spread almost evenly around the wind, and die out below a centimetre or so.
        S *= spread(w, wp, a - uWind.y) * exp(-k * k * 6e-5);
        float e = (w - uSwell.x) / uSwell.y, da = a - uSwellAngle; da = atan(sin(da), cos(da));
        S += uSwell.z / (uSwell.y * 2.5066) * exp(-.5 * e * e) * exp(-.5 * da * da / .03) / .434;
        return S * (9.81 + 2.18e-4 * k * k) / (2. * w) / k;
      }
      vec2 amp(ivec2 n, int c){
        if (n.x == uN / 2 || n.y == uN / 2) return vec2(0.);
        vec2 kv = waveOf(n, c); float k = length(kv); if (k < uLow[c] || k >= uHigh[c] || k < 1e-5) return vec2(0.);
        return gauss(n, c) * sqrt(energy(kv)) * .5 * 6.28318531 / uTile[c];
      }
      void main(){ ivec3 q = cell(); ivec2 m = (uN - q.xy) % uN; vec2 b = amp(m, q.z); o = vec4(amp(q.xy, q.z), b.x, -b.y); }`,
      { ...u, uWind: { value: new THREE.Vector4() }, uSwell: { value: new THREE.Vector4() }, uSwellAngle: { value: 0 }, uLow: { value: new THREE.Vector4() }, uHigh: { value: new THREE.Vector4() } });

    const height = 'vec2 heightAt(ivec2 p, float k, float t){ vec4 h = texelFetch(uSpec, p, 0); float a = omega(k) * t, c = cos(a), s = sin(a); return vec2(h.x * c + h.y * s, h.y * c - h.x * s) + vec2(h.z * c - h.w * s, h.w * c + h.z * s); }';
    this.evolve = new Pass(`${WAVES} layout(location = 1) out vec4 o1; uniform sampler2D uSpec; uniform float uTime, uChop; ${height} ${SQUEEZE}
      void main(){ ivec3 q = cell(); vec2 kv = waveOf(q.xy, q.z); float k = max(length(kv), 1e-6); vec2 h = heightAt(ivec2(gl_FragCoord.xy), k, uTime), ih = vec2(-h.y, h.x), d = kv / k * uChop;
        vec2 xx = -kv.x * d.x * h, zz = -kv.y * d.y * h, q1 = squeeze(kv, k) * h;
        o = vec4(d.x * ih - d.y * h, h + vec2(-q1.y, q1.x)); o1 = vec4(kv.x * ih - kv.y * h, xx + vec2(-zz.y, zz.x)); }`,
      { ...u, uSpec: { value: this.spectrum.texture }, uChop: this.chop, uWindTo: this.windTo });
    // How hard the surface is squeezed together, at four past moments in one go.
    this.past = new Pass(`${WAVES} uniform sampler2D uSpec; uniform float uChop; uniform vec4 uTimes; ${height} ${SQUEEZE}
      void main(){ ivec3 q = cell(); float k, w; vec2 kv = waveOf(q.xy, q.z); k = max(length(kv), 1e-6); w = squeeze(kv, k); ivec2 p = ivec2(gl_FragCoord.xy);
        vec2 a = heightAt(p, k, uTimes.x), b = heightAt(p, k, uTimes.y), c = heightAt(p, k, uTimes.z), d = heightAt(p, k, uTimes.w); o = w * vec4(a + vec2(-b.y, b.x), c + vec2(-d.y, d.x)); }`,
      { ...u, uSpec: { value: this.spectrum.texture }, uChop: this.chop, uWindTo: this.windTo, uTimes: { value: new THREE.Vector4() } });

    const fft = (two: boolean): Pass => new Pass(`${two ? 'layout(location = 1) out vec4 o1;' : ''} uniform sampler2D uA, uB; uniform int uN, uNs, uR; uniform ivec2 uAxis;
      vec4 turn(vec4 v, vec2 w){ return vec4(v.x * w.x - v.y * w.y, v.x * w.y + v.y * w.x, v.z * w.x - v.w * w.y, v.z * w.y + v.w * w.x); }
      void main(){
        ivec2 p = ivec2(gl_FragCoord.xy), t = (p / uN) * uN, l = p - t; int i = uAxis.x == 1 ? l.x : l.y, whole = uNs * uR, rem = i % whole, j = (i / whole) * uNs + rem % uNs;
        ivec2 at = t + (uAxis.x == 1 ? ivec2(j, l.y) : ivec2(l.x, j)), hop = uAxis * (uN / uR); float a = 6.28318531 * float(rem) / float(whole); vec2 w = vec2(cos(a), sin(a));
        o = texelFetch(uA, at, 0) + turn(texelFetch(uA, at + hop, 0), w); ${two ? 'o1 = texelFetch(uB, at, 0) + turn(texelFetch(uB, at + hop, 0), w);' : ''}
        if (uR == 4){ vec2 w2 = vec2(w.x * w.x - w.y * w.y, 2. * w.x * w.y), w3 = vec2(w2.x * w.x - w2.y * w.y, w2.x * w.y + w2.y * w.x);
          o += turn(texelFetch(uA, at + hop * 2, 0), w2) + turn(texelFetch(uA, at + hop * 3, 0), w3); ${two ? 'o1 += turn(texelFetch(uB, at + hop * 2, 0), w2) + turn(texelFetch(uB, at + hop * 3, 0), w3);' : ''} } }`,
      { uA: { value: null }, uB: { value: null }, uN: u.uN, uNs: { value: 1 }, uR: { value: 4 }, uAxis: { value: new THREE.Vector2(1, 0) } });
    this.fft2 = fft(true); this.fft1 = fft(false);
    for (const axis of [new THREE.Vector2(1, 0), new THREE.Vector2(0, 1)]) for (let ns = 1; ns < n;) { const radix = ns * 4 <= n ? 4 : 2; this.passes.push({ radix, ns, axis }); ns *= radix; }

    this.gather = new Pass(`layout(location = 1) out vec4 o1; layout(location = 2) out vec4 o2; uniform sampler2D uA, uB, uP0, uP1, uP2, uP3; uniform int uN, uLayer; uniform mat4 uAge;
      vec4 fade(vec4 a){ return mix(a * .028 + .3 * smoothstep(3.2, 4.8, a), vec4(9.), lessThan(a, vec4(0.))); }
      float top(vec4 v){ return max(max(v.x, v.y), max(v.z, v.w)); }
      void main(){
        ivec2 p = ivec2(gl_FragCoord.xy) + ivec2(uLayer & 1, uLayer >> 1) * uN; vec4 a = texelFetch(uA, p, 0), b = texelFetch(uB, p, 0);
        vec2 s = b.xy / max(vec2(1.) + b.zw, vec2(.4));
        float q = a.w, f = q;
        f = max(f, top(texelFetch(uP0, p, 0) - fade(uAge[0]))); f = max(f, top(texelFetch(uP1, p, 0) - fade(uAge[1])));
        f = max(f, top(texelFetch(uP2, p, 0) - fade(uAge[2]))); f = max(f, top(texelFetch(uP3, p, 0) - fade(uAge[3])));
        o = vec4(a.x, a.z, a.y, q); o1 = vec4(s, f, a.z); o2 = vec4(s * s, s.x * s.y, f * f); }`,
      { uA: { value: null }, uB: { value: null }, uP0: { value: null }, uP1: { value: null }, uP2: { value: null }, uP3: { value: null }, uN: u.uN, uLayer: { value: 0 }, uAge: { value: new THREE.Matrix4() } });
  }

  get displacement(): THREE.Texture { return this.out.textures[0]!; }
  get slope(): THREE.Texture { return this.out.textures[1]!; }
  get moment(): THREE.Texture { return this.out.textures[2]!; }

  setState(renderer: THREE.WebGLRenderer, s: SeaState): void {
    const m = this.make.material.uniforms, rad = THREE.MathUtils.DEG2RAD, ws = 2 * Math.PI / s.swell.length;
    const wp = 22 * Math.cbrt((G * G) / (s.wind * s.fetch)), alpha = 0.076 * Math.pow((s.wind * s.wind) / (s.fetch * G), 0.22);
    (m.uWind!.value as THREE.Vector4).set(s.wind, s.windAngle * rad, wp, alpha);
    const w = Math.sqrt(G * ws); (m.uSwell!.value as THREE.Vector4).set(w, w * 0.07, (s.swell.height / 4) ** 2, 0); m.uSwellAngle!.value = s.swell.angle * rad;
    // Each tile carries the waves that fit it at least six times, and hands shorter ones to the next tile.
    const cut = TILE.map((_, i) => (i + 1 < CASCADES ? (2 * Math.PI * 6) / TILE[i + 1]! : 1e9));
    (m.uHigh!.value as THREE.Vector4).set(cut[0]!, cut[1]!, cut[2]!, cut[3]!); (m.uLow!.value as THREE.Vector4).set(0, cut[0]!, cut[1]!, cut[2]!);
    this.chop.value = s.chop; this.windTo.value.set(Math.sin(s.windAngle * rad), -Math.cos(s.windAngle * rad));
    this.make.render(renderer, this.spectrum); this.histGroup.fill(NaN);
  }

  private transform(r: THREE.WebGLRenderer, pass: Pass, from: THREE.WebGLRenderTarget, to: THREE.WebGLRenderTarget): THREE.WebGLRenderTarget {
    const u = pass.material.uniforms; let a = from, b = to;
    for (const p of this.passes) {
      u.uA!.value = a.textures[0]; u.uB!.value = a.textures[1] ?? null; u.uNs!.value = p.ns; u.uR!.value = p.radix; (u.uAxis!.value as THREE.Vector2).copy(p.axis);
      pass.render(r, b); [a, b] = [b, a];
    }
    return a;
  }

  update(r: THREE.WebGLRenderer, time: number): void {
    const g = this.gather.material.uniforms, now = Math.floor(time / (TICK * 4)), age = (g.uAge!.value as THREE.Matrix4).elements;
    for (let i = 0; i < GROUPS; i++) {
      const id = now - i, slot = ((id % GROUPS) + GROUPS) % GROUPS, t = [0, 1, 2, 3].map((j) => (id * 4 + j) * TICK);
      if (this.histGroup[slot] !== id) {
        (this.past.material.uniforms.uTimes!.value as THREE.Vector4).set(t[0]!, t[1]!, t[2]!, t[3]!);
        // The number of steps is even, so the result lands back in the slot it started from.
        this.past.render(r, this.hist[slot]!); this.transform(r, this.fft1, this.hist[slot]!, this.histTemp); this.histGroup[slot] = id;
      }
      g[`uP${slot}`]!.value = this.hist[slot]!.texture; for (let j = 0; j < 4; j++) age[slot * 4 + j] = time - t[j]!;
    }
    this.evolve.material.uniforms.uTime!.value = time; this.evolve.render(r, this.ping[0]!);
    const done = this.transform(r, this.fft2, this.ping[0]!, this.ping[1]!);
    g.uA!.value = done.textures[0]; g.uB!.value = done.textures[1];
    for (let c = 0; c < CASCADES; c++) {
      g.uLayer!.value = c;
      for (const t of this.out.textures) t.mipmapsAutoUpdate = c === CASCADES - 1;
      renderLayer(r, this.gather, this.out, c);
    }
  }

  dispose(): void { for (const t of [this.out, this.spectrum, this.histTemp, ...this.ping, ...this.hist]) t.dispose(); for (const p of [this.make, this.evolve, this.past, this.fft2, this.fft1, this.gather]) p.dispose(); }

  static readonly tile = TILE;
  static readonly turn = TURN;
}
