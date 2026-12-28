import * as THREE from 'three';

const clear = new THREE.DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1);
clear.needsUpdate = true;

/** The clouds as seen from the water, laid out like the sky map: light in rgb, what shines through in a. The ocean reflects it. */
export const cloudEnv = { value: clear as THREE.Texture };
export const noClouds = clear as THREE.Texture;
