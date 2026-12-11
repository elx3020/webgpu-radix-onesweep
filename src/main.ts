/**
 * Times GPU sorts on one WebGPU device and checks every result.
 *   - three.js CountingSort (one counting pass, bounded keys only)
 *   - webgpu-radix-sort (4-way radix sort, 2 bits a pass)
 *   - OneSweep with Decoupled Fallback (./onesweep.ts, 8 bits a pass), and any other versions of it
 *     in the gitignored lab/ folder (lab/onesweep-*.ts), which only exist where they are being compared
 *
 * Two times per sort:
 *   - wall: submit to queue completion, one submit per sort, including the reset copy of the
 *     unsorted data that starts every run (the "reset copy" column is that copy alone);
 *   - gpu: GPU time of the sort alone, from timestamps. Sorts we encode ourselves are timed as a
 *     batch, GPU_REPEATS of (reset copy, sort) in one command buffer minus GPU_REPEATS reset copies,
 *     so it is what the sort would cost inside a solver's own submit, and coarse timestamps (Chrome
 *     quantizes them unless its WebGPU developer features are on) divide out. three's CountingSort
 *     submits its own work, so it is timed with three's per-pass compute timestamps instead
 *     (markers around it would count the GPU idling between its four submits).
 */
import { StorageBufferAttribute, TimestampQuery, WebGPURenderer } from 'three/webgpu';
import { instanceIndex, storage } from 'three/tsl';
import { CountingSort } from 'three/addons/gpgpu/CountingSort.js';
import { RadixSortKernel } from 'webgpu-radix-sort';
import { OneSweep } from './onesweep.ts';

/** What the benchmark needs from a OneSweep version, in src/ or in lab/. */
type SortClass = new (device: GPUDevice, keys: GPUBuffer, values: GPUBuffer, count: number, options: { bits: number; spinLimit: number }) => {
  encode(encoder: GPUCommandEncoder): void;
  fallbacks(): Promise<number>;
  readonly passes: number;
  readonly runs: number;
  readonly subgroups?: boolean;
  dispose(): void;
};
/** Versions in lab/, by file name; none on a clean clone. */
const lab = Object.entries(import.meta.glob<{ OneSweep: SortClass }>('../lab/onesweep-*.ts', { eager: true }))
  .map(([path, module]) => ({ name: path.slice('../lab/onesweep-'.length, -'.ts'.length), Sort: module.OneSweep }))
  .sort((a, b) => a.name.localeCompare(b.name, 'en', { numeric: true }));

const SIZES = [256, 2_048, 16_384, 131_072, 1_048_576, 4_194_304];
/** Keys like a contact grid's cell hash (16 384 cells), and full 32-bit keys. */
const KINDS = [{ name: 'grid 14-bit', bits: 14 }, { name: 'u32', bits: 32 }];
/** Sorts averaged per GPU time. */
const GPU_REPEATS = 100;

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

/** A phase of one method that takes longer than this stops the run: the GPU is probably stuck or lost. */
const TIMEOUT_MS = 30_000;

const out = document.getElementById('out')!;
const button = document.getElementById('run') as HTMLButtonElement;
const spinInput = document.getElementById('spin') as HTMLInputElement;
const timingSelect = document.getElementById('timing') as HTMLSelectElement;
const picker = document.getElementById('methods')!;
/** GPU errors since the last cell, appended to that cell. */
const errors: string[] = [];

/**
 * Everything that went wrong, shown under the results the whole time (a hung run never ends), so it
 * can be copied from a device without developer tools. The browser's own WebGPU messages go only to
 * its console; GPU errors and device loss arrive here through the device's events.
 */
const log: string[] = [];
let shown = '';
function show(text: string) {
  shown = text;
  out.textContent = `${text}\n### Errors and warnings\n\n${log.length ? log.join('\n') : 'none'}\n`;
}
function note(line: string) {
  log.push(`[${(performance.now() / 1000).toFixed(1)} s] ${line}`);
  show(shown);
}
const describeValue = (value: unknown) => {
  if (value instanceof Error) return `${value.name}: ${value.message}`;
  if (typeof value !== 'object' || value === null) return String(value);
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
};
for (const level of ['error', 'warn'] as const) {
  const original = console[level].bind(console);
  console[level] = (...args: unknown[]) => {
    note(`console.${level}: ${args.map(describeValue).join(' ')}`);
    original(...args);
  };
}
addEventListener('error', (event) => note(`uncaught error: ${event.message} (${event.filename}:${event.lineno})`));
addEventListener('unhandledrejection', (event) => note(`unhandled rejection: ${describeValue(event.reason)}`));

const renderer = new WebGPURenderer({ trackTimestamp: true });
await renderer.init();
const device = (renderer.backend as unknown as { device: GPUDevice }).device;
device.addEventListener('uncapturederror', (event) => {
  const message = (event as GPUUncapturedErrorEvent).error.message;
  errors.push(message);
  note(`GPU error: ${message}`);
});
/** Why the device was lost, once it is. */
let lost: string | undefined;
void device.lost.then((info) => {
  lost = `device lost (${info.reason}): ${info.message || 'no message'}`;
  note(lost);
});
const timestamps = device.features.has('timestamp-query');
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
 * GPU milliseconds per `sort`, GPU_REPEATS of (reset, sort) in one command buffer minus GPU_REPEATS
 * resets, by the page's GPU time choice:
 *   - timestamps: an empty marker pass writing a timestamp at its end before and after each batch;
 *   - dispatch: the same, but each marker pass runs one tiny dispatch and writes timestamps at its
 *     beginning and end, as three's working timestamps do. Empty markers lose the device on WebKit;
 *     this tests whether markers that do work don't;
 *   - submit: wall clock from submitting each batch to the queue finishing it, the median of 3. This
 *     adds one submit's overhead per batch (a few µs per sort) and needs no timestamps.
 */
async function gpuTime(reset: (encoder: GPUCommandEncoder) => void, sort: (encoder: GPUCommandEncoder) => void) {
  const both = (encoder: GPUCommandEncoder) => {
    reset(encoder);
    sort(encoder);
  };
  if (timingSelect.value === 'submit') {
    const batch = async (body: (encoder: GPUCommandEncoder) => void) => {
      const encoder = device.createCommandEncoder();
      for (let r = 0; r < GPU_REPEATS; r++) body(encoder);
      const commands = encoder.finish();
      const start = performance.now();
      device.queue.submit([commands]);
      await device.queue.onSubmittedWorkDone();
      return performance.now() - start;
    };
    const samples: number[] = [];
    for (let trial = 0; trial < 3; trial++) samples.push((await batch(both) - await batch(reset)) / GPU_REPEATS);
    return samples.sort((a, b) => a - b)[1];
  }
  if (timingSelect.value === 'off' || !timestamps) return undefined;
  const working = timingSelect.value === 'dispatch';
  // Marker m writes its end at 2m + 1 (and, when working, its beginning at 2m); a batch runs from
  // marker 2b's end to marker 2b + 1's beginning, or its end for empty markers (nothing runs in between).
  const querySet = device.createQuerySet({ type: 'timestamp', count: 8 });
  const resolved = device.createBuffer({ size: 8 * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const encoder = device.createCommandEncoder();
  const mark = (m: number) => {
    const pass = encoder.beginComputePass({
      timestampWrites: { querySet, endOfPassWriteIndex: 2 * m + 1, ...(working ? { beginningOfPassWriteIndex: 2 * m } : {}) },
    });
    if (working) {
      marker ??= markerPipeline();
      pass.setPipeline(marker.pipeline);
      pass.setBindGroup(0, marker.bindGroup);
      pass.dispatchWorkgroups(1);
    }
    pass.end();
  };
  mark(0);
  for (let r = 0; r < GPU_REPEATS; r++) both(encoder);
  mark(1);
  mark(2);
  for (let r = 0; r < GPU_REPEATS; r++) reset(encoder);
  mark(3);
  encoder.resolveQuerySet(querySet, 0, 8, resolved, 0);
  device.queue.submit([encoder.finish()]);
  const t = new BigUint64Array(await download(resolved, 8 * 8));
  querySet.destroy();
  resolved.destroy();
  const span = (b: number) => t[working ? 4 * b + 2 : 4 * b + 3] - t[4 * b + 1];
  return Number(span(0) - span(1)) / GPU_REPEATS / 1e6;
}

let marker: { pipeline: GPUComputePipeline; bindGroup: GPUBindGroup } | undefined;
/** One thread bumping a counter: the smallest dispatch a marker pass can run. */
function markerPipeline() {
  const code = '@group(0) @binding(0) var<storage, read_write> sink: array<u32>;\n@compute @workgroup_size(1) fn main() { sink[0] += 1u; }';
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' } });
  const sink = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
  return { pipeline, bindGroup: device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: sink } }] }) };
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
          if (!timestamps || timingSelect.value === 'off') return undefined; // three's own timestamps in either other mode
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
  ...[{ name: '', Sort: OneSweep as SortClass }, ...lab].flatMap(({ name, Sort }) => {
    const label = name ? `OneSweep ${name} (lab)` : 'OneSweep';
    return [oneSweep(label, Sort, () => Number(spinInput.value)), oneSweep(`${label}, fallback at once`, Sort, () => 0)];
  }),
];

function oneSweep(name: string, Sort: SortClass, spinLimit: () => number): Method {
  return {
    name,
    setup(keys, bits) {
      const data = pristine(keys);
      const sort = new Sort(device, data.target.keys, data.target.values, keys.length, { bits, spinLimit: spinLimit() });
      return encoded(keys, data, (encoder) => sort.encode(encoder), {
        async note() {
          const perPass = (await sort.fallbacks()) / (sort.runs * sort.passes);
          return `fb ${perPass < 10 ? perPass.toFixed(1) : Math.round(perPass)}/pass${sort.subgroups ? ', subgroups' : ''}`;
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

const GPU_TIMING: Record<string, string> = {
  timestamps: `gpu ms (per sort, sort alone, from timestamps around a batch of ${GPU_REPEATS} in one command buffer; ` +
    'three CountingSort from its own timestamps)',
  submit: `gpu ms (per sort, sort alone, from the wall clock of submitting a batch of ${GPU_REPEATS} in one command ` +
    "buffer until the queue is done, so it includes the browser's cost of processing the commands, which grows with " +
    'the number of dispatches; three CountingSort from its own timestamps)',
  dispatch: `gpu ms (per sort, sort alone, from timestamps around a batch of ${GPU_REPEATS} in one command buffer, ` +
    'written by marker passes that each run one tiny dispatch; three CountingSort from its own timestamps)',
  off: 'gpu ms off',
};

function describe(): string {
  const info = (device as GPUDevice & { adapterInfo?: GPUAdapterInfo }).adapterInfo;
  const gpu = info ? [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(' / ') : 'unknown GPU';
  const features = ['subgroups', 'timestamp-query', 'shader-f16'].filter((f) => device.features.has(f as GPUFeatureName));
  return `GPU: ${gpu}\nUser agent: ${navigator.userAgent}\nDevice features (OneSweep ranks with subgroups when it has them; timestamps time the GPU): ${features.join(', ') || 'none'}\n` +
    `Workgroup storage limit: ${device.limits.maxComputeWorkgroupStorageSize} bytes\n` +
    `Each cell: wall ms (median per sort, one submit each, incl. the reset copy) / ${GPU_TIMING[timingSelect.value]}, ` +
    'then the check. fb: OneSweep fallbacks per digit pass.\n' +
    (timestamps ? '' : 'No timestamp-query on this device.\n');
}

const format = (ms: number | undefined) => (ms === undefined ? 'n/a' : ms.toFixed(3));

class Stop extends Error {}

/** `promise`, or a Stop once it has taken TIMEOUT_MS. */
function limit<T>(promise: Promise<T>, what: string): Promise<T> {
  return Promise.race([promise, new Promise<never>((_, reject) => {
    setTimeout(() => reject(new Stop(`${what} timed out after ${TIMEOUT_MS / 1000} s`)), TIMEOUT_MS);
  })]);
}

const picks = methods.map((method) => {
  const box = Object.assign(document.createElement('input'), { type: 'checkbox', checked: true });
  const label = document.createElement('label');
  label.append(box, ` ${method.name}`);
  picker.append(label, ' ');
  return box;
});

async function runAll() {
  button.disabled = true;
  errors.length = 0;
  const chosen = methods.filter((_, i) => picks[i].checked);
  let text = describe();
  let stopped: string | undefined;
  show(text);
  run: for (const kind of KINDS) {
    text += `\n### ${kind.name} keys\n\n| n | ${chosen.map((m) => m.name).join(' | ')} |\n|${'---|'.repeat(chosen.length + 1)}\n`;
    for (const n of SIZES) {
      const keys = randomKeys(n, kind.bits);
      const cells: string[] = [];
      for (const method of chosen) {
        let current = '';
        const phase = (name: string) => {
          current = name;
          show(`${text}| ${n.toLocaleString('en')} | ${cells.join(' | ')} | running ${method.name}: ${name}…\n`);
        };
        let runner: Runner | undefined;
        try {
          phase('setup');
          runner = method.setup(keys, kind.bits);
          if (!runner) {
            cells.push('n/a');
            continue;
          }
          phase('wall time');
          const wall = await limit(measure(() => runner!.run()), `${method.name}, wall time`);
          phase('gpu time');
          const gpu = await limit(runner.gpuMs(), `${method.name}, gpu time`);
          phase('check');
          const verdict = await limit(runner.check(), `${method.name}, check`);
          cells.push(`${format(wall)} / ${format(gpu)} ${verdict}`.trim());
        } catch (error) {
          cells.push(`error in ${current}: ${(error as Error).message}`);
          if (error instanceof Stop) stopped = error.message;
        } finally {
          runner?.dispose();
        }
        if (errors.length) cells[cells.length - 1] += ` (GPU error: ${errors.splice(0).join('; ')})`;
        stopped ??= lost;
        if (stopped) {
          text += `| ${n.toLocaleString('en')} | ${cells.join(' | ')} |\n`;
          break run;
        }
      }
      text += `| ${n.toLocaleString('en')} | ${cells.join(' | ')} |\n`;
      show(text);
    }
  }
  show(stopped ? `${text}\nStopped: ${stopped.replace(/\.$/, '')}. Reload the page before running again.\n` : `${text}\nDone.\n`);
  button.disabled = false;
}

button.addEventListener('click', () => void runAll());
button.disabled = false;
show(`${describe()}\nPress Run.`);
if (new URLSearchParams(location.search).has('run')) void runAll();
