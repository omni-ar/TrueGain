import * as THREE from 'three';
import { Pass } from '../engine/pass';

/**
 * Tree models one metre tall, built from cards of needles or leaves, and pictures of those same models from several heights for the distance.
 * Colour is decided when a tree is drawn: the pictures hold leaf brightness, bark, how deep inside the crown a point lies, coverage, and a normal.
 */
export const VARIANTS = 6;                    // 0-3 conifers, 4-5 broadleaf
export const VIEWS = 6, TURNS = 2, TILE = 160, SPAN = 1.16, STEP = 17;    // camera heights 0..85 degrees
export const isLeaf = (v: number): boolean => v >= 4;

const rng = (seed: number) => (): number => { seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };

/** Four cards on one sheet: two needle sprays above, two leaf clusters below. Red is brightness, alpha is coverage. */
export function cards(): THREE.Texture {
  const S = 1024, H = S / 2, c = document.createElement('canvas'); c.width = c.height = S; const g = c.getContext('2d')!, r = rng(5);
  const line = (x: number, y: number, a: number, l: number, w: number, b: number): void => { g.strokeStyle = `rgb(${b | 0},0,0)`; g.lineWidth = w; g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.cos(a) * l, y + Math.sin(a) * l); g.stroke(); };
  g.lineCap = 'round';
  for (let k = 0; k < 2; k++) {
    g.save(); g.beginPath(); g.rect(k * H, 0, H, H); g.clip(); g.translate(k * H, 0);
    const twig = (x: number, y: number, a: number, l: number, depth: number): void => {
      const n = Math.round(l / 3.1); line(x, y, a, l, 3.2 - depth, 70);
      for (let i = 0; i < n; i++) {
        const t = i / n, px = x + Math.cos(a) * l * t, py = y + Math.sin(a) * l * t, nl = 25 * (1 - 0.35 * t) * (0.7 + 0.6 * r());
        for (const s of [-1, 1]) line(px, py, a + s * (0.75 + 0.35 * r()), nl, 2.1, 95 + 150 * r());
      }
    };
    const top = k ? 0.9 : 1.05;
    twig(4, H / 2, 0, H * 0.93, 0);
    for (let i = 0; i < 13; i++) { const t = 0.05 + (i / 13) * 0.86, l = H * 0.42 * top * Math.pow(1 - t, 0.75) * (0.75 + 0.45 * r()); for (const s of [-1, 1]) if (r() < 0.93) twig(4 + H * 0.93 * t, H / 2, s * (0.72 + 0.3 * r()), l, 1); }
    g.restore();
  }
  for (let k = 0; k < 2; k++) {
    g.save(); g.beginPath(); g.rect(k * H, H, H, H); g.clip(); g.translate(k * H + H / 2, H + H / 2);
    for (let i = 0; i < 9; i++) line(0, 0, r() * 6.28, H * 0.36, 3, 60);
    for (let i = 0; i < (k ? 420 : 520); i++) {
      const a = r() * 6.283, d = Math.pow(r(), 0.62) * H * 0.43 * (0.72 + 0.28 * Math.sin(a * 3 + k * 2) * Math.sin(a * 5 + 1)), x = Math.cos(a) * d, y = Math.sin(a) * d, s = 8 + 8 * r();
      g.save(); g.translate(x, y); g.rotate(r() * 6.28); g.scale(1, 0.42 + 0.35 * r()); g.fillStyle = `rgb(${(80 + 165 * r()) | 0},0,0)`; g.beginPath(); g.arc(0, 0, s, 0, 6.3); g.fill(); g.restore();
    }
    g.restore();
  }
  const t = new THREE.CanvasTexture(c); t.premultiplyAlpha = true; t.generateMipmaps = true; t.minFilter = THREE.LinearMipmapLinearFilter; t.anisotropy = 4; t.colorSpace = THREE.NoColorSpace;
  return t;
}

/** aInfo: x how deep inside the crown (0 deep, 1 outside), y 1 for bark, z how freely it sways. */
export function treeGeometry(variant: number): THREE.BufferGeometry {
  const r = rng(101 + variant * 17), P: number[] = [], N: number[] = [], T: number[] = [], I: number[] = [], X: number[] = [], v = new THREE.Vector3();
  const vert = (p: THREE.Vector3, n: THREE.Vector3, u: number, w: number, a: number, b: number, s: number): number => { P.push(p.x, p.y, p.z); N.push(n.x, n.y, n.z); T.push(u, w); X.push(a, b, s); return P.length / 3 - 1; };
  const quad = (a: number, b: number, c: number, d: number): void => { I.push(a, b, c, b, d, c); };
  const limb = (from: THREE.Vector3, to: THREE.Vector3, r0: number, r1: number, sides = 5): void => {
    const ax = to.clone().sub(from).normalize(), sx = new THREE.Vector3(ax.y > 0.9 ? 1 : 0, ax.y > 0.9 ? 0 : 1, 0).cross(ax).normalize(), sy = ax.clone().cross(sx); let last: [number, number] | null = null;
    for (let i = 0; i <= sides; i++) { const a = (i / sides) * 6.2832, n = sx.clone().multiplyScalar(Math.cos(a)).addScaledVector(sy, Math.sin(a)); const p = vert(from.clone().addScaledVector(n, r0), n, 0, 0, 0.55, 1, from.y * 0.4), q = vert(to.clone().addScaledVector(n, r1), n, 0, 0, 0.45, 1, to.y * 0.4); if (last) quad(last[0], p, last[1], q); last = [p, q]; }
  };
  if (!isLeaf(variant)) {
    const S = [{ R: 0.175, n: 21, m: 6, base: 0.05, pow: 0.8, droop: 0.5 }, { R: 0.215, n: 18, m: 6, base: 0.03, pow: 0.72, droop: 0.62 }, { R: 0.13, n: 23, m: 5, base: 0.07, pow: 0.68, droop: 0.75 }, { R: 0.2, n: 14, m: 5, base: 0.3, pow: 0.55, droop: 0.2 }][variant]!;
    limb(new THREE.Vector3(0, -0.04, 0), new THREE.Vector3(0.004, 0.97, 0), 0.0125, 0.002);
    for (let i = 0; i < S.n; i++) {
      const t = i / (S.n - 1), y = S.base + (0.975 - S.base) * Math.pow(t, 0.92), len0 = S.R * Math.pow(1 - t * 0.96, S.pow) * (variant === 3 ? Math.min(1, 0.45 + t * 2.4) : Math.min(1, 0.72 + t * 3)), turn = r() * 6.28, m = t > 0.9 ? 4 : S.m;
      for (let j = 0; j < m; j++) {
        const len = len0 * (0.72 + 0.5 * r()), a = turn + ((j + 0.7 * (r() - 0.5)) / m) * 6.283, out = new THREE.Vector3(Math.cos(a), 0, Math.sin(a)), side = new THREE.Vector3(-out.z, 0, out.x);
        const y0 = y + 0.012 * (r() - 0.5), rise = (0.55 * t - S.droop * (1 - t) * 0.55) * len, sag = S.droop * len * 0.3, wide = Math.max(0.026, len * (0.42 + 0.12 * r())), card = r() < 0.5 ? 0 : 0.5, roll = (r() - 0.5) * 0.5;
        for (const up of t > 0.93 ? [1] : [0, 1]) {
          let last: [number, number] | null = null; const tilt = up ? 1.25 : roll;
          for (let s = 0; s <= 2; s++) {
            const k = s / 2, c = out.clone().multiplyScalar(len * k); c.y = y0 + rise * k - sag * (k * k) + (s === 2 ? 0.02 * len : 0);
            const w = side.clone().multiplyScalar(Math.cos(tilt)).add(v.set(0, Math.sin(tilt), 0)).multiplyScalar(wide * (up ? 0.62 : 1));
            if (up) c.y -= wide * 0.16;
            const n = out.clone().multiplyScalar(0.35 + 0.75 * k).add(v.set(0, 0.5 + 0.35 * t, 0)), deep = 0.14 + 0.86 * Math.pow(k, 0.8) * (0.72 + 0.28 * t);
            const n0 = n.clone().addScaledVector(side, -0.35).normalize(), n1 = n.clone().addScaledVector(side, 0.35).normalize();
            const p = vert(c.clone().sub(w), n0, card + 0.5 * (0.01 + 0.97 * k), 0.51, deep * (up ? 0.72 : 1), 0, y * 0.5 + k * len), q = vert(c.clone().add(w), n1, card + 0.5 * (0.01 + 0.97 * k), 0.99, deep, 0, y * 0.5 + k * len);
            if (last) quad(last[0], p, last[1], q); last = [p, q];
          }
        }
      }
    }
  } else {
    const wide = variant === 4 ? 0.3 : 0.2, blobs: { c: THREE.Vector3; r: number }[] = [], nB = variant === 4 ? 13 : 11;
    limb(new THREE.Vector3(0, -0.04, 0), new THREE.Vector3(0.01, 0.42, 0.01), 0.022, 0.013);
    for (let i = 0; i < nB; i++) {
      const a = i * 2.4 + r(), t = (i + 0.5) / nB, d = wide * Math.sqrt(Math.max(0, 1 - Math.pow(2 * t - 0.75, 2))) * (0.45 + 0.4 * r()), b = { c: new THREE.Vector3(Math.cos(a) * d, 0.33 + 0.52 * t, Math.sin(a) * d), r: (variant === 4 ? 0.155 : 0.13) * (0.75 + 0.5 * r()) * (1 - 0.25 * t) };
      blobs.push(b); limb(new THREE.Vector3(0, 0.22 + 0.25 * t, 0), b.c, 0.008, 0.002, 3);
    }
    const mid = new THREE.Vector3(0, 0.55, 0);
    for (const b of blobs) for (let i = 0; i < 13; i++) {
      const y = 1 - (2 * (i + 0.5)) / 13, a = i * 2.39996 + r(), q = Math.sqrt(1 - y * y), n = new THREE.Vector3(Math.cos(a) * q, y, Math.sin(a) * q), c = b.c.clone().addScaledVector(n, b.r * (0.62 + 0.38 * r()));
      const face = n.clone().add(v.set(r() - 0.5, r() - 0.5, r() - 0.5).multiplyScalar(1.1)).normalize(), ax = new THREE.Vector3(0, 1, 0).cross(face).normalize(), ay = face.clone().cross(ax), s = b.r * (0.62 + 0.3 * r()), spin = r() * 6.28, cs = Math.cos(spin) * s, sn = Math.sin(spin) * s, card = r() < 0.5 ? 0 : 0.5;
      const soft = c.clone().sub(b.c).normalize().multiplyScalar(0.7).add(c.clone().sub(mid).normalize().multiplyScalar(0.7)).normalize(), deep = Math.min(1, 0.2 + 0.85 * THREE.MathUtils.smoothstep(c.distanceTo(mid) / (wide + 0.1), 0.3, 1.05) + 0.15 * n.y);
      const e = [[-1, -1], [1, -1], [-1, 1], [1, 1]].map(([i0, j0]) => { const p = c.clone().addScaledVector(ax, cs * i0! - sn * j0!).addScaledVector(ay, sn * i0! + cs * j0!); return vert(p, soft.clone().addScaledVector(p.clone().sub(c).normalize(), 0.45).normalize(), card + 0.25 + i0! * 0.245, 0.25 + j0! * 0.245, deep, 0, p.y * 0.6 + 0.1); });
      quad(e[0]!, e[1]!, e[2]!, e[3]!);
    }
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(P, 3)); g.setAttribute('normal', new THREE.Float32BufferAttribute(N, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(T, 2)); g.setAttribute('aInfo', new THREE.Float32BufferAttribute(X, 3)); g.setIndex(I);
  return g;
}

export interface Pictures { look: THREE.Texture; normal: THREE.Texture }

/** Columns: variant, then turn. Rows: camera height in steps of STEP degrees. */
export function picture(r: THREE.WebGLRenderer, geos: THREE.BufferGeometry[], sheet: THREE.Texture): Pictures {
  const K = 4, cols = VARIANTS * TURNS, W = cols * TILE, H = VIEWS * TILE, back = r.getRenderTarget(), auto = r.autoClear;
  const big = new THREE.WebGLRenderTarget(W * K / 2, TILE * K, { count: 2, depthBuffer: true, format: THREE.RGBAFormat, type: THREE.UnsignedByteType, minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
  const out = new THREE.WebGLRenderTarget(W, H, { count: 2, depthBuffer: false, format: THREE.RGBAFormat, type: THREE.UnsignedByteType, minFilter: THREE.LinearMipmapLinearFilter, magFilter: THREE.LinearFilter, generateMipmaps: true });
  for (const t of out.textures) { t.anisotropy = 4; t.generateMipmaps = true; t.mipmapsAutoUpdate = false; }
  const mat = new THREE.ShaderMaterial({
    glslVersion: THREE.GLSL3, side: THREE.DoubleSide, uniforms: { uCards: { value: sheet } },
    vertexShader: 'in vec3 aInfo; out vec3 vN; out vec2 vUv; out vec3 vI; void main(){ vN = normalize(mat3(modelViewMatrix) * normal); vUv = uv; vI = aInfo; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }',
    fragmentShader: `precision highp float; in vec3 vN; in vec2 vUv; in vec3 vI; uniform sampler2D uCards; layout(location = 0) out vec4 a; layout(location = 1) out vec4 b;
      void main(){ vec4 c = vI.y > .5 ? vec4(.5, 0., 0., 1.) : texture(uCards, vUv, -.7); if (c.a < .42) discard; a = vec4(c.r / c.a, vI.y, vI.x, 1.); b = vec4(normalize(vN) * .5 + .5, 1.); }`,
  });
  const down = new Pass(`layout(location = 1) out vec4 o2; uniform sampler2D uA, uB; void main(){ ivec2 p = ivec2(gl_FragCoord.xy) % ivec2(${W / 2}, ${TILE}); vec4 a = vec4(0.), b = vec4(0.);
    for (int j = 0; j < ${K}; j++) for (int i = 0; i < ${K}; i++){ ivec2 q = p * ${K} + ivec2(i, j); a += texelFetch(uA, q, 0); b += texelFetch(uB, q, 0); } o = a / ${(K * K).toFixed(1)}; o2 = b / ${(K * K).toFixed(1)}; }`, { uA: { value: big.textures[0]! }, uB: { value: big.textures[1]! } });
  const scene = new THREE.Scene(), mesh = new THREE.Mesh(geos[0], mat), cam = new THREE.OrthographicCamera(-SPAN / 2, SPAN / 2, SPAN / 2, -SPAN / 2, 0.1, 20), mid = new THREE.Vector3(0, 0.5, 0); mesh.frustumCulled = false; scene.add(mesh);
  r.autoClear = false; r.setClearColor(0, 0);
  for (let v = 0; v < VIEWS; v++) for (let half = 0; half < 2; half++) {
    big.viewport.set(0, 0, big.width, big.height); r.setRenderTarget(big); r.clear();
    const e = THREE.MathUtils.degToRad(v * STEP);
    for (let c = 0; c < cols / 2; c++) {
      const col = c + (half * cols) / 2; mesh.geometry = geos[(col / TURNS) | 0]!;
      const a = (col % TURNS) * 1.9; cam.position.set(Math.sin(a) * Math.cos(e), Math.sin(e), Math.cos(a) * Math.cos(e)).multiplyScalar(5).add(mid); cam.up.set(0, 1, 0); cam.lookAt(mid);
      big.viewport.set(c * TILE * K, 0, TILE * K, TILE * K); r.setRenderTarget(big); r.render(scene, cam);
    }
    out.viewport.set((half * W) / 2, v * TILE, W / 2, TILE);
    for (const t of out.textures) t.mipmapsAutoUpdate = v === VIEWS - 1 && half === 1;
    down.render(r, out);
  }
  r.autoClear = auto; r.setRenderTarget(back); big.dispose(); mat.dispose(); down.dispose();
  return { look: out.textures[0]!, normal: out.textures[1]! };
}
