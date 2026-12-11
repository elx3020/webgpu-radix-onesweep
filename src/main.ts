/**
 * Spike: times three GPU sorts on one WebGPU device and checks every result.
 *   - three.js CountingSort (one counting pass, bounded keys only)
 *   - webgpu-radix-sort (4-way radix sort, 2 bits a pass)
 *   - OneSweep with Decoupled Fallback (./onesweep.ts, 8 bits a pass)
 *
 * Two times per sort:
 *   - wall: submit to queue completion, one submit per sort, including the reset copy of the
 *     unsorted data that starts every run (the "reset copy" column is that copy alone);
 *   - gpu: GPU time of the sort alone, from timestamps. Sorts we encode ourselves get a marker
 *     before and after them in one command buffer, so it is what the sort would cost inside a
 *     solver's own submit. three's CountingSort submits its own work, so it is timed with three's
 *     per-pass compute timestamps instead (markers around it would count the GPU idling between
 *     its four submits).
 */
import { StorageBufferAttribute, TimestampQuery, WebGPURenderer } from 'three/webgpu';
import { instanceIndex, storage } from 'three/tsl';
import { CountingSort } from 'three/addons/gpgpu/CountingSort.js';
import { RadixSortKernel } from 'webgpu-radix-sort';
import { OneSweep } from './onesweep.ts';

const SIZES = [2_048, 16_384, 131_072, 1_048_576, 4_194_304];
/** Keys like a contact grid's cell hash (16 384 cells), and full 32-bit keys. */
const KINDS = [{ name: 'grid 14-bit', bits: 14 }, { name: 'u32', bits: 32 }];
/** Sorts averaged per GPU time. */
const GPU_REPEATS = 50;
/** Chrome rounds timestamps to this many nanoseconds unless its WebGPU developer features are on. */
const COARSE_NS = 100_000n;

interface Runner {
  run(): void;
  /** GPU milliseconds per sort, if this device has timestamp queries. */
  gpuMs(): Promise<number | undefined>;
  /** Sorts once more and checks the result; returns a short verdict. */
  check(): Promise<string>;
  dispose(): void;
}
interface Method {
  name: string;
  /** Undefined when the method cannot sort keys of this width. */
  setup(keys: Uint32Array, bits: number): Runner | undefined;
}

const out = document.getElementById('out')!;
const button = document.getElementById('run') as HTMLButtonElement;
const spinInput = document.getElementById('spin') as HTMLInputElement;
const errors: string[] = [];

const renderer = new WebGPURenderer({ trackTimestamp: true });
await renderer.init();
const device = (renderer.backend as unknown as { device: GPUDevice }).device;
device.addEventListener('uncapturederror', (event) => {
  errors.push((event as GPUUncapturedErrorEvent).error.message);
});
const timestamps = device.features.has('timestamp-query');
/** Set once any timestamp comes back rounded to 100 µs. */
let coarse = false;
const usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

function upload(data: Uint32Array): GPUBuffer {
  const buffer = device.createBuffer({ size: data.byteLength, usage });
  device.queue.writeBuffer(buffer, 0, data as Uint32Array<ArrayBuffer>);
  return buffer;
}

async function download(buffer: GPUBuffer, bytes: number): Promise<ArrayBuffer> {
  const read = device.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const encoder = device.createCommandEncoder();
  encoder.copyBufferToBuffer(buffer, 0, read, 0, bytes);
  device.queue.submit([encoder.finish()]);
  await read.mapAsync(GPUMapMode.READ);
  const data = read.getMappedRange().slice(0);
  read.destroy();
  return data;
}

/** Unsorted keys and their indices on the GPU, copied into a sort's own buffers before every run. */
function pristine(keys: Uint32Array) {
  const n = keys.length;
  const source = { keys: upload(keys), values: upload(Uint32Array.from({ length: n }, (_, i) => i)) };
  const target = { keys: device.createBuffer({ size: n * 4, usage }), values: device.createBuffer({ size: n * 4, usage }) };
  return {
    target,
    reset(encoder: GPUCommandEncoder) {
      encoder.copyBufferToBuffer(source.keys, 0, target.keys, 0, n * 4);
      encoder.copyBufferToBuffer(source.values, 0, target.values, 0, n * 4);
    },
    async result() {
      return [new Uint32Array(await download(target.keys, n * 4)), new Uint32Array(await download(target.values, n * 4))];
    },
    dispose() {
      for (const buffer of [source.keys, source.values, target.keys, target.values]) buffer.destroy();
    },
  };
}

/**
 * GPU milliseconds per `sort`, averaged over GPU_REPEATS in one command buffer. Each marker is an
 * empty pass writing a timestamp at its end, that is once the commands before it are done.
 */
async function gpuTime(reset: (encoder: GPUCommandEncoder) => void, sort: (encoder: GPUCommandEncoder) => void) {
  if (!timestamps) return undefined;
  const count = 2 * GPU_REPEATS;
  const querySet = device.createQuerySet({ type: 'timestamp', count });
  const resolved = device.createBuffer({ size: count * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const encoder = device.createCommandEncoder();
  const mark = (index: number) => encoder.beginComputePass({ timestampWrites: { querySet, endOfPassWriteIndex: index } }).end();
  for (let r = 0; r < GPU_REPEATS; r++) {
    reset(encoder);
    mark(2 * r);
    sort(encoder);
    mark(2 * r + 1);
  }
  encoder.resolveQuerySet(querySet, 0, count, resolved, 0);
  device.queue.submit([encoder.finish()]);
  const times = new BigUint64Array(await download(resolved, count * 8));
  querySet.destroy();
  resolved.destroy();
  let total = 0n;
  for (let r = 0; r < GPU_REPEATS; r++) total += times[2 * r + 1] - times[2 * r];
  if (times.every((time) => time % COARSE_NS === 0n)) coarse = true;
  return Number(total) / GPU_REPEATS / 1e6;
}

/** Sorted keys, and values that are each key's original index: a stable sort keeps equal keys in index order. */
function verdict(original: Uint32Array, keys: Uint32Array, values: Uint32Array): string {
  const n = original.length;
  const seen = new Uint8Array(n);
  let stable = true;
  for (let i = 0; i < n; i++) {
    const v = values[i];
    if (v >= n || seen[v]) return `✗ values not a permutation at ${i}`;
    seen[v] = 1;
    if (keys[i] !== original[v]) return `✗ key/value mismatch at ${i}`;
    if (i > 0 && keys[i - 1] > keys[i]) return `✗ out of order at ${i}`;
    if (i > 0 && keys[i - 1] === keys[i] && values[i - 1] > values[i]) stable = false;
  }
  return stable ? '✓' : '✓ unstable';
}

/** A sort recorded into a command encoder after the reset copy. */
function encoded(keys: Uint32Array, data: ReturnType<typeof pristine>, sort: (encoder: GPUCommandEncoder) => void,
                 { note = async () => '', dispose = () => {} } = {}): Runner {
  const runner: Runner = {
    run() {
      const encoder = device.createCommandEncoder();
      data.reset(encoder);
      sort(encoder);
      device.queue.submit([encoder.finish()]);
    },
    gpuMs: () => gpuTime((encoder) => data.reset(encoder), sort),
    async check() {
      runner.run();
      const [sortedKeys, values] = await data.result();
      return `${verdict(keys, sortedKeys, values)} ${await note()}`.trim();
    },
    dispose() {
      dispose();
      data.dispose();
    },
  };
  return runner;
}

const methods: Method[] = [
  {
    name: 'reset copy',
    setup(keys) {
      const data = pristine(keys);
      return {
        run() {
          const encoder = device.createCommandEncoder();
          data.reset(encoder);
          device.queue.submit([encoder.finish()]);
        },
        gpuMs: () => gpuTime(() => {}, (encoder) => data.reset(encoder)),
        check: async () => '',
        dispose: () => data.dispose(),
      };
    },
  },
  {
    name: 'three CountingSort',
    setup(keys, bits) {
      if (bits > 16) return undefined; // one bin per key value, and a one-thread prefix sum over the bins
      const n = keys.length;
      const data = pristine(keys); // not needed (it writes an order, not the keys), copied for the same baseline
      const sort = new CountingSort(n, { binCount: 1 << bits });
      const keyNode = storage(new StorageBufferAttribute(keys, 1), 'uint', n);
      sort.setBinNode(() => keyNode.element(instanceIndex));
      const runner: Runner = {
        run() {
          const encoder = device.createCommandEncoder();
          data.reset(encoder);
          device.queue.submit([encoder.finish()]);
          sort.compute(renderer);
        },
        async gpuMs() {
          if (!timestamps) return undefined;
          await device.queue.onSubmittedWorkDone();
          await renderer.resolveTimestampsAsync(TimestampQuery.COMPUTE); // drop what came before
          for (let r = 0; r < GPU_REPEATS; r++) sort.compute(renderer);
          await device.queue.onSubmittedWorkDone();
          const total = await renderer.resolveTimestampsAsync(TimestampQuery.COMPUTE);
          return total === undefined ? undefined : total / GPU_REPEATS;
        },
        async check() {
          runner.run();
          const order = new Uint32Array(await renderer.getArrayBufferAsync(sort.orderAttribute));
          return verdict(keys, Uint32Array.from(order, (i) => keys[i]), order);
        },
        // ponytail: three's buffers for this sort stay allocated until the page closes.
        dispose: () => data.dispose(),
      };
      return runner;
    },
  },
  {
    name: 'webgpu-radix-sort',
    setup(keys, bits) {
      const data = pristine(keys);
      const kernel = new RadixSortKernel({
        device, keys: data.target.keys, values: data.target.values, count: keys.length, bit_count: Math.ceil(bits / 4) * 4,
      });
      return encoded(keys, data, (encoder) => {
        const pass = encoder.beginComputePass();
        kernel.dispatch(pass);
        pass.end();
      });
    },
  },
  oneSweep('OneSweep', () => Number(spinInput.value)),
  oneSweep('OneSweep, fallback at once', () => 0),
];

function oneSweep(name: string, spinLimit: () => number): Method {
  return {
    name,
    setup(keys, bits) {
      const data = pristine(keys);
      const sort = new OneSweep(device, data.target.keys, data.target.values, keys.length, { bits, spinLimit: spinLimit() });
      return encoded(keys, data, (encoder) => sort.encode(encoder), {
        async note() {
          const perPass = (await sort.fallbacks()) / (sort.runs * sort.passes);
          return `fb ${perPass < 10 ? perPass.toFixed(1) : Math.round(perPass)}/pass`;
        },
        dispose: () => sort.dispose(),
      });
    },
  };
}

/** Median milliseconds per run, wall clock to the queue's completion, repeated to about 100 ms a trial. */
async function measure(run: () => void): Promise<number> {
  const settle = () => device.queue.onSubmittedWorkDone();
  for (let i = 0; i < 3; i++) run();
  await settle();
  let start = performance.now();
  run();
  await settle();
  const repeats = Math.min(200, Math.max(3, Math.round(100 / Math.max(performance.now() - start, 0.05))));
  const samples: number[] = [];
  for (let trial = 0; trial < 5; trial++) {
    start = performance.now();
    for (let i = 0; i < repeats; i++) run();
    await settle();
    samples.push((performance.now() - start) / repeats);
  }
  return samples.sort((a, b) => a - b)[2];
}

/** xorshift32, so that every run sorts the same keys. */
function randomKeys(n: number, bits: number): Uint32Array {
  let state = 0x9e3779b9;
  const mask = bits === 32 ? 0xffffffff : (1 << bits) - 1;
  return Uint32Array.from({ length: n }, () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return (state >>> 0) & mask;
  });
}

function describe(): string {
  const info = (device as GPUDevice & { adapterInfo?: GPUAdapterInfo }).adapterInfo;
  const gpu = info ? [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(' / ') : 'unknown GPU';
  const features = ['subgroups', 'timestamp-query', 'shader-f16'].filter((f) => device.features.has(f as GPUFeatureName));
  return `GPU: ${gpu}\nUser agent: ${navigator.userAgent}\nDevice features (none used by these sorts except timestamps): ${features.join(', ') || 'none'}\n` +
    `Workgroup storage limit: ${device.limits.maxComputeWorkgroupStorageSize} bytes\n` +
    'Each cell: wall ms (median per sort, one submit each, incl. the reset copy) / gpu ms (mean of ' +
    `${GPU_REPEATS} sorts from timestamps, sort alone), then the check. fb: OneSweep fallbacks per digit pass.\n` +
    (timestamps ? '' : 'No timestamp-query on this device: gpu times are n/a.\n');
}

const format = (ms: number | undefined) => (ms === undefined ? 'n/a' : ms.toFixed(3));

async function runAll() {
  button.disabled = true;
  errors.length = 0;
  coarse = false;
  let text = describe();
  out.textContent = text;
  for (const kind of KINDS) {
    text += `\n### ${kind.name} keys\n\n| n | ${methods.map((m) => m.name).join(' | ')} |\n|${'---|'.repeat(methods.length + 1)}\n`;
    for (const n of SIZES) {
      const keys = randomKeys(n, kind.bits);
      const cells: string[] = [];
      for (const method of methods) {
        out.textContent = `${text}| ${n.toLocaleString('en')} | ${cells.join(' | ')} | running ${method.name}…\n`;
        const runner = method.setup(keys, kind.bits);
        if (!runner) {
          cells.push('n/a');
          continue;
        }
        try {
          const wall = await measure(() => runner.run());
          const gpu = await runner.gpuMs();
          cells.push(`${format(wall)} / ${format(gpu)} ${await runner.check()}`.trim());
        } catch (error) {
          cells.push(`error: ${(error as Error).message}`);
        } finally {
          runner.dispose();
        }
        if (errors.length) cells[cells.length - 1] += ` (GPU error: ${errors.splice(0).join('; ')})`;
      }
      text += `| ${n.toLocaleString('en')} | ${cells.join(' | ')} |\n`;
      out.textContent = text;
    }
  }
  if (coarse) {
    text += '\nTimestamps here are rounded to 100 µs, so gpu times are means of rounded values and rough below ' +
      '~0.1 ms. For full resolution enable chrome://flags/#enable-webgpu-developer-features.\n';
  }
  out.textContent = `${text}\nDone.`;
  button.disabled = false;
}

button.addEventListener('click', () => void runAll());
button.disabled = false;
out.textContent = `${describe()}\nPress Run.`;
if (new URLSearchParams(location.search).has('run')) void runAll();
