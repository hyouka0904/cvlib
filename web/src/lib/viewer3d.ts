// Draws point clouds, meshes, Gaussian splats and cameras with three.js. Loaded only when something 3-D is shown.
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";

import { farToNear, frustum, type Packed, type SceneCamera, type SceneView } from "./scenes";

export type Vec = [number, number, number];
export interface Pose { position: Vec; target: Vec; up: Vec; fov: number }
export const SPLIT_COLORS = { train: 0x3987e5, test: 0xd95926, unused: 0x898781 } as const;

/** Whether this browser can draw in 3-D at all. */
export function webgl(): boolean {
  try {
    const gl = document.createElement("canvas").getContext("webgl2");
    gl?.getExtension("WEBGL_lose_context")?.loseContext();
    return !!gl;
  } catch {
    return false;
  }
}

// Colours are sRGB bytes and go to the screen as they are.
const POINTS = {
  vertexShader: "uniform float size; attribute vec3 tint; varying vec3 c; void main() { c = tint; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); gl_PointSize = size; }",
  fragmentShader: "varying vec3 c; void main() { vec2 d = gl_PointCoord - 0.5; if (dot(d, d) > 0.25) discard; gl_FragColor = vec4(c, 1.0); }",
};
const MESH = {
  vertexShader: "attribute vec3 tint; varying vec3 c; varying vec3 p; void main() { c = tint; vec4 v = modelViewMatrix * vec4(position, 1.0); p = v.xyz; gl_Position = projectionMatrix * v; }",
  fragmentShader: "varying vec3 c; varying vec3 p; void main() { vec3 n = normalize(cross(dFdx(p), dFdy(p))); gl_FragColor = vec4(c * (0.3 + 0.7 * abs(dot(n, normalize(p)))), 1.0); }",
};
const SPLATS = {
  vertexShader: `
    precision highp float; precision highp int; precision highp sampler2D;
    uniform sampler2D shape; uniform sampler2D paint; uniform vec2 view; uniform vec2 focal; uniform int across;
    in vec3 position; in uint which;
    uniform mat4 modelViewMatrix; uniform mat4 projectionMatrix;
    out vec4 c; out vec2 q;
    void main() {
      int i = int(which);
      ivec2 a = ivec2(i % across, i / across);
      vec4 s = texelFetch(shape, ivec2(a.x * 3, a.y), 0), u = texelFetch(shape, ivec2(a.x * 3 + 1, a.y), 0);
      vec4 w = texelFetch(shape, ivec2(a.x * 3 + 2, a.y), 0);
      gl_Position = vec4(0.0, 0.0, 2.0, 1.0); // outside: not drawn
      c = texelFetch(paint, a, 0); q = position.xy;
      vec3 p = (modelViewMatrix * vec4(s.xyz, 1.0)).xyz;
      if (p.z > -1e-4) return;
      vec4 clip = projectionMatrix * vec4(p, 1.0);
      if (any(greaterThan(abs(clip.xy), vec2(1.3 * clip.w)))) return;
      mat3 r = mat3(modelViewMatrix);
      mat3 e = r * mat3(s.w, u.x, u.y, u.x, u.z, u.w, u.y, u.w, w.x) * transpose(r);
      mat3x2 j = mat3x2(focal.x / -p.z, 0.0, 0.0, focal.y / -p.z, focal.x * p.x / (p.z * p.z), focal.y * p.y / (p.z * p.z));
      mat2 v = j * e * transpose(j);
      float m = 0.5 * (v[0][0] + v[1][1]) + 0.3, h = 0.5 * (v[0][0] - v[1][1]), o = v[0][1], k = sqrt(h * h + o * o);
      float l1 = m + k, l2 = max(m - k, 0.1);
      vec2 d = k < 1e-6 ? vec2(1.0, 0.0) : normalize(abs(o) < 1e-9 * k ? (h > 0.0 ? vec2(1.0, 0.0) : vec2(0.0, 1.0)) : vec2(o, l1 - 0.3 - v[0][0]));
      vec2 at = position.x * min(sqrt(l1), 512.0) * d + position.y * min(sqrt(l2), 512.0) * vec2(-d.y, d.x);
      gl_Position = vec4(clip.xy + at / view * 2.0 * clip.w, clip.zw);
    }`,
  fragmentShader: `
    precision highp float; in vec4 c; in vec2 q; out vec4 color;
    void main() { float r = dot(q, q); if (r > 8.0) discard; float a = c.a * exp(-0.5 * r); color = vec4(c.rgb * a, a); }`,
};

export class Viewer {
  readonly canvas: HTMLCanvasElement;
  onMove: ((p: Pose) => void) | null = null;
  onPick: ((name: string) => void) | null = null;
  private gl: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(50, 1, 0.01, 1000);
  private controls: OrbitControls;
  private things = new THREE.Group();
  private frames = new THREE.Group();
  private splats: { mesh: THREE.Mesh; position: Float32Array; order: THREE.InstancedBufferAttribute; seen: THREE.Vector3 | null }[] = [];
  private sizes: { value: number }[] = [];
  private radius = 1;
  private frame = 0;
  private quiet = false;
  private views: SceneView[] = [];
  private watch: ResizeObserver;
  private pointSize = 2;

  constructor(private box: HTMLElement) {
    this.gl = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.gl.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.canvas = this.gl.domElement;
    this.canvas.style.cssText = "display:block;width:100%;height:100%;touch-action:none";
    this.canvas.tabIndex = 0;
    box.appendChild(this.canvas);
    const light = new THREE.DirectionalLight(0xffffff, 2);
    light.position.set(0.4, 0.6, 1);
    this.camera.add(light);
    this.scene.add(this.camera, new THREE.HemisphereLight(0xffffff, 0x888888, 1.6), this.things, this.frames);
    this.controls = this.control();
    this.canvas.addEventListener("click", this.click);
    this.canvas.addEventListener("webglcontextrestored", this.draw);
    this.watch = new ResizeObserver(() => this.resize());
    this.watch.observe(box);
    this.resize();
  }

  private control(): OrbitControls {
    const c = new OrbitControls(this.camera, this.canvas);
    c.enableDamping = false;
    c.screenSpacePanning = true;
    c.addEventListener("change", () => { this.draw(); if (!this.quiet) this.onMove?.(this.pose()); });
    return c;
  }

  private resize() {
    const { clientWidth: w, clientHeight: h } = this.box;
    if (!w || !h) return;
    this.gl.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.draw();
  }

  draw = () => { if (!this.frame) this.frame = requestAnimationFrame(this.render); };

  private render = () => {
    this.frame = 0;
    // near and far follow the distance: scenes of a millimetre and of a kilometre both fit
    const away = this.camera.position.distanceTo(this.controls.target);
    this.camera.near = Math.max(1e-3 * away, 1e-5 * this.radius);
    this.camera.far = away + 100 * this.radius;
    this.camera.updateProjectionMatrix();
    this.camera.updateMatrixWorld();
    const size = this.gl.getDrawingBufferSize(new THREE.Vector2());
    const look = this.camera.getWorldDirection(new THREE.Vector3());
    const e = this.camera.projectionMatrix.elements;
    for (const s of this.splats) {
      const u = (s.mesh.material as THREE.RawShaderMaterial).uniforms;
      u.view.value.copy(size);
      u.focal.value.set((e[0] * size.x) / 2, (e[5] * size.y) / 2);
      const d = look.clone().transformDirection(s.mesh.matrixWorld.clone().invert());
      if (!s.seen || s.seen.dot(d) < 0.9999) {
        farToNear(s.position, [d.x, d.y, d.z], s.order.array as Uint32Array);
        s.order.needsUpdate = true;
        s.seen = d;
      }
    }
    this.gl.render(this.scene, this.camera);
  };

  // ---------------------------------------------------------------- content
  clear() {
    this.things.traverse(drop);
    this.things.clear();
    this.splats = [];
    this.sizes = [];
    this.draw();
  }

  add(p: Packed) {
    const g = new THREE.BufferGeometry();
    const n = p.position.length / 3;
    if (p.kind === "splats") this.addSplats(p, n);
    else {
      const color = p.color ?? new Uint8Array(3 * n).fill(170);
      g.setAttribute("position", new THREE.BufferAttribute(p.position, 3));
      g.setAttribute("tint", new THREE.BufferAttribute(color, 3, true));
      if (p.index) {
        g.setIndex(new THREE.BufferAttribute(p.index, 1));
        this.things.add(new THREE.Mesh(g, new THREE.ShaderMaterial({ ...MESH, side: THREE.DoubleSide })));
      } else {
        const size = { value: this.pointSize * this.gl.getPixelRatio() };
        this.sizes.push(size);
        const m = new THREE.Points(g, new THREE.ShaderMaterial({ ...POINTS, uniforms: { size } }));
        m.frustumCulled = false;
        this.things.add(m);
      }
    }
    this.draw();
  }

  private addSplats(p: Packed, n: number) {
    const most = this.gl.capabilities.maxTextureSize;
    const across = Math.min(Math.floor(most / 3), 1024), high = Math.max(1, Math.ceil(n / across));
    const shape = new Float32Array(across * 3 * high * 4), paint = new Uint8Array(across * high * 4);
    for (let i = 0; i < n; i++) {
      shape.set(p.position.subarray(3 * i, 3 * i + 3), 12 * i);
      shape.set(p.covariance!.subarray(6 * i, 6 * i + 6), 12 * i + 3);
    }
    paint.set(p.color!);
    const texture = (data: Float32Array | Uint8Array, w: number, type: THREE.TextureDataType) => {
      const t = new THREE.DataTexture(data, w, high, THREE.RGBAFormat, type);
      t.needsUpdate = true;
      return t;
    };
    const g = new THREE.InstancedBufferGeometry();
    const r = Math.sqrt(8);
    g.setAttribute("position", new THREE.BufferAttribute(new Float32Array([-r, -r, 0, r, -r, 0, r, r, 0, -r, r, 0]), 3));
    g.setIndex([0, 1, 2, 0, 2, 3]);
    const order = new THREE.InstancedBufferAttribute(new Uint32Array(n), 1);
    order.gpuType = THREE.IntType;
    order.setUsage(THREE.DynamicDrawUsage);
    g.setAttribute("which", order);
    g.instanceCount = n;
    const mesh = new THREE.Mesh(g, new THREE.RawShaderMaterial({
      ...SPLATS, glslVersion: THREE.GLSL3, transparent: true, depthWrite: false, side: THREE.DoubleSide,
      blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
      uniforms: { shape: { value: texture(shape, across * 3, THREE.FloatType) }, paint: { value: texture(paint, across, THREE.UnsignedByteType) }, view: { value: new THREE.Vector2() }, focal: { value: new THREE.Vector2() }, across: { value: across } },
    }));
    mesh.frustumCulled = false;
    this.things.add(mesh);
    this.splats.push({ mesh, position: p.position, order, seen: null });
  }

  /** A GLB with its pictures. Nothing is fetched from elsewhere. */
  async addGlb(data: ArrayBuffer): Promise<void> {
    const only = new THREE.LoadingManager();
    only.setURLModifier((url) => (/^(blob|data):/.test(url) ? url : "data:,"));
    const loader = new GLTFLoader(only);
    loader.setMeshoptDecoder(MeshoptDecoder);
    const { scene } = await loader.parseAsync(data, "");
    this.things.add(scene);
    this.draw();
  }

  setPointSize(size: number) {
    this.pointSize = size;
    this.sizes.forEach((s) => { s.value = size * this.gl.getPixelRatio(); });
    this.draw();
  }

  setCameras(views: SceneView[], cameras: SceneCamera[], radius: number, selected: string | null) {
    this.frames.traverse(drop);
    this.frames.clear();
    this.views = views;
    const size = Math.min(0.12, 1 / Math.sqrt(views.length + 1)) * radius;
    for (const kind of ["train", "test", "unused"] as const) {
      const lines = views.filter((v) => v.split === kind && v.name !== selected).flatMap((v) => frustum(v, cameras[v.camera], size));
      if (lines.length) this.frames.add(outline(lines, SPLIT_COLORS[kind]));
    }
    const v = views.find((x) => x.name === selected);
    if (v) this.frames.add(outline(frustum(v, cameras[v.camera], 1.8 * size), 0xeda100));
    this.draw();
  }

  showCameras(on: boolean) { this.frames.visible = on; this.draw(); }

  // ---------------------------------------------------------------- where one looks from
  pose(): Pose {
    return { position: this.camera.position.toArray() as Vec, target: this.controls.target.toArray() as Vec, up: this.camera.up.toArray() as Vec, fov: this.camera.fov };
  }

  setPose(p: Pose) {
    this.quiet = true;
    if (this.camera.up.distanceTo(new THREE.Vector3(...p.up)) > 1e-6) this.turn(p.up);
    this.camera.position.set(...p.position);
    this.controls.target.set(...p.target);
    this.camera.fov = p.fov;
    this.controls.update();
    this.quiet = false;
    this.draw();
  }

  private turn(up: Vec) { // the controls keep the axis they were made with
    const target = this.controls.target.clone();
    this.controls.dispose();
    this.camera.up.set(...up);
    this.controls = this.control();
    this.controls.target.copy(target);
  }

  /** Show everything within `radius` of `center`, a little from above. */
  frameAll(center: Vec, radius: number, up: Vec) {
    this.radius = radius;
    const u = new THREE.Vector3(...up).normalize();
    const side = Math.abs(u.x) < 0.9 ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 1, 0);
    side.addScaledVector(u, -side.dot(u)).normalize();
    const away = side.clone().cross(u).negate().multiplyScalar(-0.75).addScaledVector(side, 0.45).addScaledVector(u, 0.45).normalize();
    const half = Math.tan((25 * Math.PI) / 180) * Math.min(1, this.camera.aspect || 1);
    const p = new THREE.Vector3(...center).addScaledVector(away, (1.1 * radius) / half);
    this.setPose({ position: p.toArray() as Vec, target: center, up, fov: 50 });
    this.onMove?.(this.pose());
  }

  /** Stand where a photo was taken. */
  through(v: SceneView, c: SceneCamera) {
    const z = v.R[2], up = v.R[1].map((x) => -x) as Vec;
    const far = 0.7 * this.radius;
    const tall = c.height / c.fy, wide = c.width / c.fx / (this.camera.aspect || 1);
    this.setPose({ position: v.center as Vec, target: v.center.map((x, i) => x + far * z[i]) as Vec, up, fov: (360 / Math.PI) * Math.atan(Math.max(tall, wide) / 2) });
    this.onMove?.(this.pose());
  }

  private click = (e: MouseEvent) => {
    if (!this.onPick || !this.frames.visible) return;
    const r = this.canvas.getBoundingClientRect();
    let best: string | null = null, near = 18;
    for (const v of this.views) {
      const p = new THREE.Vector3(...(v.center as Vec)).project(this.camera);
      if (p.z > 1) continue;
      const d = Math.hypot(((p.x + 1) / 2) * r.width + r.left - e.clientX, ((1 - p.y) / 2) * r.height + r.top - e.clientY);
      if (d < near) [best, near] = [v.name, d];
    }
    if (best) this.onPick(best);
  };

  dispose() {
    cancelAnimationFrame(this.frame);
    this.frame = -1; // nothing is drawn any more
    this.watch.disconnect();
    this.controls.dispose();
    this.things.traverse(drop);
    this.frames.traverse(drop);
    this.gl.dispose();
    this.gl.forceContextLoss();
    this.canvas.remove();
  }
}

function outline(points: number[], color: number): THREE.LineSegments {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(points, 3));
  const m = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color }));
  m.frustumCulled = false;
  return m;
}

function drop(o: THREE.Object3D) {
  const m = o as THREE.Mesh;
  m.geometry?.dispose();
  for (const x of Array.isArray(m.material) ? m.material : m.material ? [m.material] : []) {
    Object.values(x).forEach((v) => { if (v instanceof THREE.Texture) v.dispose(); });
    Object.values((x as THREE.ShaderMaterial).uniforms ?? {}).forEach((u) => { if (u.value instanceof THREE.Texture) u.value.dispose(); });
    x.dispose();
  }
}
