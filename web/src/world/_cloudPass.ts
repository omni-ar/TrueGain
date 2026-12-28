import * as THREE from 'three';
import type { Pass } from '../engine/pass';

const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);

/** Draws a full-screen pass into one layer of an array or volume texture. */
export function renderLayer(renderer: THREE.WebGLRenderer, pass: Pass, target: THREE.WebGLRenderTarget, layer: number): void {
  renderer.setRenderTarget(target, layer);
  renderer.render((pass as unknown as { scene: THREE.Scene }).scene, camera);
}
