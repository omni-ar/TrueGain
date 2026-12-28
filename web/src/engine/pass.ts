import * as THREE from 'three';
import { FULLSCREEN_VERT } from './glsl';

const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
const triangle = new THREE.BufferGeometry();
triangle.setAttribute('position', new THREE.BufferAttribute(new Float32Array(9), 3));
triangle.boundingSphere = new THREE.Sphere(new THREE.Vector3(), Infinity);

/** One full-screen shader. The fragment shader gets `in vec2 vUv` and writes `out vec4 o`. */
export class Pass {
  readonly material: THREE.ShaderMaterial;
  private readonly scene = new THREE.Scene();

  constructor(fragment: string, uniforms: Record<string, THREE.IUniform>, options: THREE.ShaderMaterialParameters = {}) {
    this.material = new THREE.ShaderMaterial({
      glslVersion: THREE.GLSL3,
      vertexShader: FULLSCREEN_VERT,
      fragmentShader: `precision highp float; precision highp int; precision highp sampler3D; in vec2 vUv; layout(location = 0) out vec4 o;\n${fragment}`,
      uniforms, depthTest: false, depthWrite: false, toneMapped: false, ...options,
    });
    const mesh = new THREE.Mesh(triangle, this.material);
    mesh.frustumCulled = false;
    this.scene.add(mesh);
  }

  render(renderer: THREE.WebGLRenderer, target: THREE.WebGLRenderTarget | null): void {
    renderer.setRenderTarget(target);
    renderer.render(this.scene, camera);
  }

  dispose(): void { this.material.dispose(); }
}

export function hdrTarget(w: number, h: number, options: THREE.RenderTargetOptions = {}): THREE.WebGLRenderTarget {
  return new THREE.WebGLRenderTarget(Math.max(1, w | 0), Math.max(1, h | 0), {
    type: THREE.HalfFloatType, format: THREE.RGBAFormat, minFilter: THREE.LinearFilter, magFilter: THREE.LinearFilter,
    depthBuffer: false, generateMipmaps: false, ...options,
  });
}
