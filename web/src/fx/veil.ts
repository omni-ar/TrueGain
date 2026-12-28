import * as THREE from 'three';

/** The engine paints its clouds over the effects. Set this to false once it draws the clouds first. */
const CLOUDS_LAST: boolean = false;

/**
 * The engine marches the clouds last and stops them only at things that have depth. Smoke and fire have none, so a cloud a
 * kilometre behind an explosion would be painted over it. This adds a second, invisible drawing of the same shape that writes
 * depth into a share of the pixels that grows with how much it covers. The pixels change every
 * frame, so a soft edge is seen as fine grain.
 */
export function veil(mesh: THREE.Mesh<THREE.BufferGeometry, THREE.ShaderMaterial>, seed = '0.', from = 0.06, full = 0.55): void {
  if (!CLOUDS_LAST) return;
  const m = mesh.material, material = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, side: m.side, uniforms: m.uniforms, vertexShader: m.vertexShader, defines: { VEIL: 1 }, colorWrite: false, transparent: true, blending: THREE.NoBlending, depthTest: true, depthWrite: true, toneMapped: false,
    fragmentShader: `${m.fragmentShader.replace('void main(){', 'void look(){')}
      void main(){ look(); vec3 w = vec3(.2126, .7152, .0722); float l = dot(o.rgb, w), cover = max(o.a, l / (l + dot(uSkyColor, w) * .6 + .02));
        if (cover <= mix(${from.toFixed(3)}, ${full.toFixed(3)}, fract(texelFetch(uBlue, ivec2(gl_FragCoord.xy) & 63, 0).r + uFrame * .61803399 + (${seed}) * 7.31))) discard; }`,
  });
  // A child, so that it moves and hides together with what it stands for.
  const copy = new THREE.Mesh(mesh.geometry, material); copy.frustumCulled = false; copy.renderOrder = 90; mesh.add(copy);
}
