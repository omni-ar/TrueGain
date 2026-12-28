import * as THREE from 'three';
import { ZONES } from '../film/zones';
import { COMMON } from './glsl';
import { hdrTarget, Pass } from './pass';
import { Post } from './post';
import { guessTier, quality } from './quality';
import { Sky } from './sky';
import type { Frame, Layer, LightState, Shared, Stage, Volume, Zone } from './types';

const NEAR = 1.5, FAR = 60000;

function blueNoise(): THREE.DataTexture {
  // Void-and-cluster is slow to build; a high-passed white noise tile is close enough for dithering.
  const n = 64, a = new Float32Array(n * n); let seed = 1;
  const rnd = (): number => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  for (let i = 0; i < a.length; i++) a[i] = rnd();
  for (let pass = 0; pass < 4; pass++) {
    const b = a.slice();
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
      let s = 0; for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) s += b[((y + j + n) % n) * n + ((x + i + n) % n)]!;
      a[y * n + x] = b[y * n + x]! * 2 - s / 9;
    }
    const order = [...a.keys()].sort((p, q) => a[p]! - a[q]!); order.forEach((k, i) => { a[k] = i / a.length; });
  }
  const t = new THREE.DataTexture(a, n, n, THREE.RedFormat, THREE.FloatType);
  t.wrapS = t.wrapT = THREE.RepeatWrapping; t.needsUpdate = true;
  return t;
}

export class Engine {
  readonly renderer: THREE.WebGLRenderer;
  readonly camera = new THREE.PerspectiveCamera(38, 1, NEAR, FAR);
  readonly shared: Shared;
  readonly post: Post;
  readonly frame: Frame;
  readonly gpu: string;
  /** What the shadow map is centred on. The film points it at the aircraft in shot. */
  readonly focus = new THREE.Vector3();
  shadowRange = 60;
  private readonly scenes: Record<Stage, THREE.Scene> = { opaque: new THREE.Scene(), water: new THREE.Scene(), blend: new THREE.Scene() };
  private readonly layers: Layer[] = [];
  private readonly volumes: Volume[] = [];
  private readonly sky: Sky;
  private readonly sun = new THREE.DirectionalLight(0xffffff, 1);
  private readonly copy: Pass;
  private readonly merge: Pass;
  private readonly over: Pass;
  private a!: THREE.WebGLRenderTarget;
  private b!: THREE.WebGLRenderTarget;
  private c!: THREE.WebGLRenderTarget;
  private cssWidth = 0; private cssHeight = 0;

  constructor(canvas: HTMLCanvasElement, tier?: number) {
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false, powerPreference: 'high-performance', stencil: false, depth: false });
    r.toneMapping = THREE.NoToneMapping; r.outputColorSpace = THREE.LinearSRGBColorSpace; r.autoClear = false;
    r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFShadowMap;
    const gl = r.getContext(), ext = gl.getExtension('WEBGL_debug_renderer_info');
    this.gpu = String(gl.getParameter(ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
    this.shared = {
      uTime: { value: 0 }, uCamPos: { value: new THREE.Vector3() }, uSunDir: { value: new THREE.Vector3(0, 1, 0) }, uSunColor: { value: new THREE.Color() }, uSkyColor: { value: new THREE.Color() },
      uHaze: { value: new THREE.Vector2(1e-5, 1500) }, uSkyLUT: { value: null }, uSceneColor: { value: null }, uSceneDepth: { value: null }, uResolution: { value: new THREE.Vector2() },
      uNearFar: { value: new THREE.Vector2(NEAR, FAR) }, uViewProj: { value: new THREE.Matrix4() }, uInvViewProj: { value: new THREE.Matrix4() }, uBlue: { value: blueNoise() }, uFrame: { value: 0 },
    };
    const light: LightState = { sunDir: new THREE.Vector3(0, 1, 0), sunColor: new THREE.Color(), skyColor: new THREE.Color(), haze: 1e-5, hazeHeight: 1500, exposure: 1 };
    this.frame = { time: 0, dt: 0, index: 0, zone: 'sea', camera: this.camera, light, quality: quality(tier ?? guessTier(this.gpu)), shared: this.shared, renderer: r, width: 1, height: 1 };
    this.sky = new Sky(this.shared); this.post = new Post(this.shared);
    this.copy = new Pass('uniform sampler2D uC, uD; void main(){ o = textureLod(uC, vUv, 0.); gl_FragDepth = textureLod(uD, vUv, 0.).r; }', { uC: { value: null }, uD: { value: null } }, { depthTest: true, depthWrite: true, depthFunc: THREE.AlwaysDepth });
    this.merge = new Pass('uniform sampler2D uC, uV; void main(){ vec4 v = textureLod(uV, vUv, 0.); o = vec4(textureLod(uC, vUv, 0.).rgb * v.a + v.rgb, 1.); }', { uC: { value: null }, uV: { value: null } });
    this.over = new Pass('uniform sampler2D uV; void main(){ o = textureLod(uV, vUv, 0.); }', { uV: { value: null } }, { transparent: true, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.SrcAlphaFactor, blendSrcAlpha: THREE.ZeroFactor, blendDstAlpha: THREE.OneFactor });
    this.sun.castShadow = true; this.sun.shadow.bias = -0.0004; this.sun.shadow.normalBias = 0.03; this.scenes.opaque.add(this.sun, this.sun.target);
    const blendSun = new THREE.DirectionalLight(); this.scenes.blend.add(blendSun, blendSun.target); this.scenes.blend.userData.sun = blendSun;
  }

  add(layer: Layer): void { this.layers.push(layer); this.scenes[layer.stage].add(layer.object); layer.object.visible = false; }
  addVolume(v: Volume): void { this.volumes.push(v); }
  /** Loose objects such as aircraft and effects that the film moves itself. */
  place(object: THREE.Object3D, stage: Stage = 'opaque'): void { this.scenes[stage].add(object); }

  setQuality(tier: number): void { Object.assign(this.frame.quality, quality(tier)); this.cssWidth = 0; }

  setZone(zone: Zone, override?: { elevation?: number; azimuth?: number }): void {
    const z = ZONES[zone], f = this.frame, el = THREE.MathUtils.degToRad(override?.elevation ?? z.sun.elevation), az = THREE.MathUtils.degToRad(override?.azimuth ?? z.sun.azimuth);
    f.zone = zone;
    // Azimuth 0 is straight ahead of the flight (minus z), 90 is to the right.
    f.light.sunDir.set(Math.sin(az) * Math.cos(el), Math.sin(el), -Math.cos(az) * Math.cos(el)).normalize();
    f.light.haze = z.haze; f.light.hazeHeight = z.hazeHeight; f.light.exposure = z.exposure;
    this.shared.uHaze.value.set(z.haze, z.hazeHeight);
    const env = this.sky.relight(this.renderer, f.light, new THREE.Color(z.ground));
    for (const s of Object.values(this.scenes)) s.environment = env;
    for (const l of this.layers) l.object.visible = l.zones.includes(zone);
    this.renderer.shadowMap.needsUpdate = true;
  }

  private resize(): void {
    const el = this.renderer.domElement, w = el.clientWidth || innerWidth, h = el.clientHeight || innerHeight;
    if (w === this.cssWidth && h === this.cssHeight) return;
    this.cssWidth = w; this.cssHeight = h;
    const f = this.frame, q = f.quality, k = Math.min(q.pixelRatio, (devicePixelRatio || 1) * (q.tier === 2 ? 1 : 0.85), Math.sqrt(3.2e6 / (w * h)));
    f.width = Math.max(2, Math.round(w * k)); f.height = Math.max(2, Math.round(h * k));
    this.renderer.setSize(f.width, f.height, false);
    for (const t of [this.a, this.b, this.c]) { t?.depthTexture?.dispose(); t?.dispose(); }
    const depth = (): THREE.DepthTexture => { const d = new THREE.DepthTexture(f.width, f.height, THREE.UnsignedIntType); d.minFilter = d.magFilter = THREE.NearestFilter; return d; };
    this.a = hdrTarget(f.width, f.height, { depthBuffer: true, depthTexture: depth(), samples: q.msaa });
    this.b = hdrTarget(f.width, f.height, { depthBuffer: true, depthTexture: depth() });
    this.c = hdrTarget(f.width, f.height);
    this.post.resize(f.width, f.height);
    this.shared.uResolution.value.set(f.width, f.height);
    this.camera.aspect = w / h;
  }

  /** Builds everything added so far. Layers are started one after another so the page stays responsive. */
  async init(onStep?: (done: number, all: number, name: string) => void): Promise<void> {
    this.resize();
    const all = [...this.layers, ...this.volumes]; let i = 0;
    for (const l of all) { onStep?.(i++, all.length, l.name); await l.init(this.frame); await new Promise((ok) => setTimeout(ok)); }
    onStep?.(all.length, all.length, '');
  }

  render(time: number, dt: number): void {
    this.resize();
    const f = this.frame, r = this.renderer, cam = this.camera, s = this.shared;
    f.time = time; f.dt = dt; f.index++;
    cam.updateProjectionMatrix(); cam.updateMatrixWorld();
    s.uTime.value = time; s.uFrame.value = f.index % 1024; s.uCamPos.value.copy(cam.position);
    s.uViewProj.value.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse); s.uInvViewProj.value.copy(s.uViewProj.value).invert();
    this.sun.color.copy(f.light.sunColor); this.sun.intensity = 1;
    this.sun.target.position.copy(this.focus); this.sun.position.copy(this.focus).addScaledVector(f.light.sunDir, 400);
    const sc = this.sun.shadow.camera, k = this.shadowRange; sc.left = sc.bottom = -k; sc.right = sc.top = k; sc.near = 10; sc.far = 900; sc.updateProjectionMatrix();
    if (this.sun.shadow.mapSize.x !== f.quality.shadowSize) { this.sun.shadow.mapSize.setScalar(f.quality.shadowSize); this.sun.shadow.map?.dispose(); this.sun.shadow.map = null; }
    const blendSun = this.scenes.blend.userData.sun as THREE.DirectionalLight; blendSun.color.copy(f.light.sunColor); blendSun.position.copy(f.light.sunDir).add(blendSun.target.position);
    // Nothing may read a texture that is being drawn into.
    s.uSceneColor.value = null; s.uSceneDepth.value = null;
    for (const l of this.layers) if (l.object.visible) l.update(f);

    r.setRenderTarget(this.a); r.setClearColor(0, 1); r.clear(true, true, false);
    this.sky.draw(r, this.a); r.render(this.scenes.opaque, cam);

    this.copy.material.uniforms.uC!.value = this.a.texture; this.copy.material.uniforms.uD!.value = this.a.depthTexture;
    this.copy.render(r, this.b);
    s.uSceneColor.value = this.a.texture; s.uSceneDepth.value = this.a.depthTexture;
    r.setRenderTarget(this.b); r.render(this.scenes.water, cam);

    // Clouds go under the effects, which have no depth to stop them. One volume per zone.
    const volume = this.volumes.find((v) => v.zones.includes(f.zone));
    if (volume) {
      s.uSceneDepth.value = this.b.depthTexture; const t = volume.render(f, this.b.depthTexture!); s.uSceneDepth.value = this.a.depthTexture;
      // The same picture twice: c is what heat haze bends, b is what the effects are drawn into.
      this.merge.material.uniforms.uC!.value = this.b.texture; this.merge.material.uniforms.uV!.value = t; this.merge.render(r, this.c); s.uSceneColor.value = this.c.texture;
      this.over.material.uniforms.uV!.value = t; this.over.render(r, this.b);
    }
    r.setRenderTarget(this.b); r.render(this.scenes.blend, cam);
    s.uSceneDepth.value = this.b.depthTexture;
    this.post.render(f, this.b.texture);
  }
}

/** Adds the shared haze to one of three's own lit materials. Call it once per material, before first use. */
export function hazed<T extends THREE.Material>(material: T, shared: Shared, key = ''): T {
  const before = material.onBeforeCompile.bind(material);
  material.onBeforeCompile = (sh, r) => {
    before(sh, r); Object.assign(sh.uniforms, shared);
    sh.vertexShader = sh.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vTgWorld;').replace('#include <project_vertex>', '#include <project_vertex>\n{ vec4 tgW = vec4(transformed, 1.);\n#ifdef USE_INSTANCING\ntgW = instanceMatrix * tgW;\n#endif\nvTgWorld = (modelMatrix * tgW).xyz; }');
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', `#include <common>\nvarying vec3 vTgWorld;\n${COMMON}`).replace('#include <opaque_fragment>', '#include <opaque_fragment>\ngl_FragColor.rgb = applyAir(gl_FragColor.rgb, vTgWorld);');
  };
  const old = material.customProgramCacheKey.bind(material); material.customProgramCacheKey = () => `${old()}|haze${key}`;
  return material;
}
