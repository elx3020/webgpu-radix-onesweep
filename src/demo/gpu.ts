import { WebGPURenderer } from 'three/webgpu';

/** The page's device, shared with three.js, and a second one without subgroups, made when first asked for. */
export interface Gpu {
  renderer: WebGPURenderer;
  device: GPUDevice;
  hasSubgroups: boolean;
  plain(): Promise<GPUDevice>;
}

export async function initGpu(): Promise<Gpu> {
  if (!navigator.gpu) throw new Error('no WebGPU');
  const renderer = new WebGPURenderer({ trackTimestamp: true });
  await renderer.init();
  // Without an adapter three.js falls back to WebGL, which has no device.
  const device = (renderer.backend as unknown as { device?: GPUDevice }).device;
  if (!device) throw new Error('no WebGPU');
  let plain: Promise<GPUDevice> | undefined;
  return {
    renderer,
    device,
    hasSubgroups: device.features.has('subgroups'),
    // An adapter makes one device, so the second device needs an adapter of its own.
    plain: () => (plain ??= (async () => {
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) throw new Error('no second WebGPU adapter');
      return adapter.requestDevice({ requiredFeatures: adapter.features.has('timestamp-query') ? ['timestamp-query'] : [] });
    })()),
  };
}

/** Values to sort on one device: pristine copies, and the buffers a sort works in. Values are original indices. */
export interface Data {
  device: GPUDevice;
  n: number;
  bits: number;
  keys: Uint32Array;
  source: { keys: GPUBuffer; values: GPUBuffer };
  target: { keys: GPUBuffer; values: GPUBuffer };
  reset(encoder: GPUCommandEncoder): void;
  read(): Promise<[Uint32Array, Uint32Array]>;
  dispose(): void;
}

export function makeData(device: GPUDevice, keys: Uint32Array, bits: number): Data {
  // Not at module level: without WebGPU, GPUBufferUsage is undefined, and the page must still load to say so.
  const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
  const n = keys.length;
  const values = Uint32Array.from({ length: n }, (_, i) => i);
  const upload = (array: Uint32Array) => {
    const buffer = device.createBuffer({ size: array.byteLength, usage });
    device.queue.writeBuffer(buffer, 0, array as Uint32Array<ArrayBuffer>);
    return buffer;
  };
  const source = { keys: upload(keys), values: upload(values) };
  const target = { keys: upload(keys), values: upload(values) };
  return {
    device, n, bits, keys, source, target,
    reset(encoder) {
      encoder.copyBufferToBuffer(source.keys, 0, target.keys, 0, n * 4);
      encoder.copyBufferToBuffer(source.values, 0, target.values, 0, n * 4);
    },
    read: async () => [await download(device, target.keys, n), await download(device, target.values, n)],
    dispose() {
      for (const buffer of [source.keys, source.values, target.keys, target.values]) buffer.destroy();
    },
  };
}

/** The first n words of a buffer, read back. */
export async function download(device: GPUDevice, buffer: GPUBuffer, n: number): Promise<Uint32Array> {
  const read = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, read, 0, n * 4);
  device.queue.submit([encoder.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const array = new Uint32Array(read.getMappedRange().slice(0));
  read.destroy();
  return array;
}
