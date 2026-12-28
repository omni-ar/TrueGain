import * as THREE from 'three';
import { COMMON } from '../engine/glsl';
import { hdrTarget, Pass } from '../engine/pass';
import type { Frame } from '../engine/types';

export const RIP_LEVELS = 7;

/**
 * The solid part of the picture, blurred more and more in the vertical direction only.
 * Rough water smears a light into a long upright streak, and reading one of these levels gives that streak in a single step.
 * Even levels are stacked in one texture and odd levels in the other, so each step reads one and writes the other.
 */
export class RipMap {
  a: THREE.WebGLRenderTarget | null = null;
  b: THREE.WebGLRenderTarget | null = null;
  /** Width over height is not needed: x = pixels per radian at half size, y = height of level 0, z = height of the textures. */
  readonly info = new THREE.Vector4();
  readonly offsets = new Array<number>(RIP_LEVELS).fill(0);
  private readonly first: Pass; private readonly next: Pass; private built = -1;

  constructor() {
    this.first = new Pass(`${COMMON} void main(){
        vec4 s = vec4(0.); vec2 t = 1. / uResolution;
        for (int i = 0; i < 4; i++){ vec2 q = vUv + (vec2(i & 1, i >> 1) - .5) * t; float k = step(textureLod(uSceneDepth, q, 0.).r, .999999); vec3 c = min(textureLod(uSceneColor, q, 0.).rgb, vec3(150.)); c *= 1. + 5. * smoothstep(.7, 3., max(c.r, max(c.g, c.b))); s += vec4(c * k, k); }
        o = s * .25; }`, {});
    this.next = new Pass(`uniform sampler2D uSrc; uniform vec4 uRow; // offset, height, whole height, 0
      void main(){ vec4 s = vec4(0.); float y = vUv.y * uRow.y, w = 0.; for (int i = -2; i <= 2; i++){ float k = exp(-.35 * float(i * i)); s += k * textureLod(uSrc, vec2(vUv.x, (uRow.x + clamp(y + float(i) * 1.1, .5, uRow.y - .5)) / uRow.z), 0.); w += k; } o = s / w; }`,
      { uSrc: { value: null }, uRow: { value: new THREE.Vector4() } });
  }

  /** Lamps are lifted a little: a screen pixel has already averaged them with the dark around them, and their streaks would drown.
   *  Called while the water is being drawn, because only then is the solid picture finished. */
  build(r: THREE.WebGLRenderer, f: Frame): void {
    if (this.built === f.index) return; this.built = f.index;
    const w = f.width >> 1, h = f.height >> 1, whole = h * 2;
    if (!this.a || this.a.width !== w || this.a.height !== whole) { this.a?.dispose(); this.b?.dispose(); this.a = hdrTarget(w, whole); this.b = hdrTarget(w, whole); }
    if (this.first.material.uniforms.uSceneColor === undefined) Object.assign(this.first.material.uniforms, f.shared);
    let even = 0, odd = 0; for (let l = 0; l < RIP_LEVELS; l++) { const n = h >> l; if (l % 2) { this.offsets[l] = odd; odd += n + 2; } else { this.offsets[l] = even; even += n + 2; } }
    this.info.set(h / (2 * Math.tan((f.camera.fov * Math.PI) / 360)), h, whole, w);
    const old = r.getRenderTarget(), pair = [this.a, this.b!];
    for (let l = 0; l < RIP_LEVELS; l++) {
      const t = pair[l % 2]!; t.viewport.set(0, this.offsets[l]!, w, h >> l);
      if (l === 0) this.first.render(r, t);
      else { const u = this.next.material.uniforms; u.uSrc!.value = pair[(l - 1) % 2]!.texture; (u.uRow!.value as THREE.Vector4).set(this.offsets[l - 1]!, h >> (l - 1), whole, 0); this.next.render(r, t); }
    }
    r.setRenderTarget(old);
  }

  dispose(): void { this.a?.dispose(); this.b?.dispose(); this.first.dispose(); this.next.dispose(); }
}
