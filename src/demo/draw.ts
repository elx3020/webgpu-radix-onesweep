export type Colour = 'height' | 'digit';

/** What to draw: the keys being written, and optionally the values (to dim unwritten slots) or an order to draw keys by. */
export interface View {
  keys: GPUBuffer;
  values?: GPUBuffer;
  order?: GPUBuffer;
  digitShift: number;
  digitBits: number;
  dimUnwritten: boolean;
}

/** A value no sort writes: values are indices below 4M. */
export const UNWRITTEN = 0xffffffff;

const shader = /* wgsl */ `
struct U { n: u32, bits: u32, width: f32, height: f32, shift: u32, digitBits: u32, flags: u32, digitColour: u32 }
@group(0) @binding(0) var<uniform> u: U;
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read> values: array<u32>;
@group(0) @binding(3) var<storage, read> order: array<u32>;

@vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}

fn hsl(h: f32, s: f32, l: f32) -> vec3f {
  let k = (vec3f(0.0, 8.0, 4.0) + h / 30.0) % 12.0;
  return l - s * min(l, 1.0 - l) * clamp(min(k - 3.0, 9.0 - k), vec3f(-1.0), vec3f(1.0));
}

@fragment fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let c = min(u32(pos.x * f32(u.n) / u.width), u.n - 1u);
  var i = c;
  if ((u.flags & 2u) != 0u) { i = order[c]; }
  let k = keys[i];
  let h = f32(k) / exp2(f32(u.bits));
  // A bar is at least one pixel tall, so the smallest values still show.
  if ((u.height - pos.y) / u.height > max(h, 1.0 / u.height)) { return vec4f(0.04, 0.04, 0.04, 1.0); }
  if ((u.flags & 1u) != 0u && values[c] == ${UNWRITTEN}u) { return vec4f(0.2, 0.2, 0.2, 1.0); }
  if (u.digitColour != 0u) {
    let digit = (k >> u.shift) & ((1u << u.digitBits) - 1u);
    return vec4f(hsl(f32(digit) / exp2(f32(u.digitBits)) * 330.0, 0.75, 0.55), 1.0);
  }
  return vec4f(hsl(220.0 + 110.0 * h, 0.8, 0.45 + 0.15 * h), 1.0);
}`;

interface ForDevice {
  pipeline: GPURenderPipeline;
  uniforms: GPUBuffer;
  dummy: GPUBuffer;
}

/** The canvas the values are drawn on, as one pixel column each, straight from a GPU buffer. */
export class Stage {
  private readonly canvas: HTMLCanvasElement;
  private readonly context: GPUCanvasContext;
  private readonly format = navigator.gpu.getPreferredCanvasFormat();
  private readonly devices = new WeakMap<GPUDevice, ForDevice>();
  private device?: GPUDevice;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.context = canvas.getContext('webgpu')!;
  }

  use(device: GPUDevice): void {
    if (device === this.device) return;
    this.device = device;
    this.context.configure({ device, format: this.format, alphaMode: 'opaque' });
    if (this.devices.has(device)) return;
    const module = device.createShaderModule({ code: shader });
    this.devices.set(device, {
      pipeline: device.createRenderPipeline({
        layout: 'auto',
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format: this.format }] },
      }),
      uniforms: device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }),
      dummy: device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE }),
    });
  }

  draw(view: View, n: number, bits: number, colour: Colour): void {
    const device = this.device!;
    const { pipeline, uniforms, dummy } = this.devices.get(device)!;
    const width = Math.max(1, Math.round(this.canvas.clientWidth * devicePixelRatio));
    const height = Math.max(1, Math.round(this.canvas.clientHeight * devicePixelRatio));
    if (this.canvas.width !== width || this.canvas.height !== height) Object.assign(this.canvas, { width, height });
    const flags = (view.dimUnwritten && view.values ? 1 : 0) | (view.order ? 2 : 0);
    const u = new ArrayBuffer(32);
    new Uint32Array(u).set([n, bits, 0, 0, view.digitShift, view.digitBits, flags, colour === 'digit' ? 1 : 0]);
    new Float32Array(u).set([width, height], 2);
    device.queue.writeBuffer(uniforms, 0, u);
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [uniforms, view.keys, view.values ?? dummy, view.order ?? dummy].map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginRenderPass({
      colorAttachments: [{ view: this.context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store' }],
    });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.draw(3);
    pass.end();
    device.queue.submit([encoder.finish()]);
  }
}
