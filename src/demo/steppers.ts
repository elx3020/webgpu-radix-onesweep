/**
 * Each sort, run a little at a time from outside, so the page can draw it mid-sort from its own
 * buffers. None of the sorts is changed for this: OneSweep is played from its private list of
 * prepared steps (bracket access, which TypeScript still type-checks, so renaming them breaks the
 * build, not the page), webgpu-radix-sort from its plain JavaScript fields, CountingSort whole.
 */
import { StorageBufferAttribute, TimestampQuery } from 'three/webgpu';
import { instanceIndex, storage } from 'three/tsl';
import { CountingSort } from 'three/addons/gpgpu/CountingSort.js';
import { RadixSortKernel } from 'webgpu-radix-sort';
import { OneSweep } from '../onesweep.ts';
import { UNWRITTEN, type View } from './draw.ts';
import type { Data, Gpu } from './gpu.ts';

/** Where a sort is: the pass it is in (from 0) and the tiles (or passes) of it done. */
export interface Progress { pass: number; passes: number; unit: number; units: number; done: boolean }

export interface Stepper {
  /** What `advance` counts. */
  readonly unitName: 'tile' | 'pass';
  /** Resets the values and starts a sort. */
  begin(): Progress;
  /**
   * Runs up to `units` more tiles (or passes) of the sort. Unless `units` is Infinity it stops at the
   * end of a pass, which stays in view until the next call starts the next pass.
   */
  advance(units: number): Progress;
  /** The buffers to draw now. */
  view(): View;
  /** A whole sort, for timing (not CountingSort, which times itself). */
  full(encoder: GPUCommandEncoder): void;
  /** GPU ms per sort, for a sort that can't be recorded into an encoder (three's timestamps, or the wall clock). */
  time?(repeats: number): Promise<number | undefined>;
  /** Fallbacks in the sorts begun so far by this stepper. */
  fallbacks(): Promise<number>;
  dispose(): void;
}

const words = (device: GPUDevice, n: number, value: number) => {
  const buffer = device.createBuffer({ size: n * 4, usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
  device.queue.writeBuffer(buffer, 0, new Uint32Array(n).fill(value));
  return buffer;
};

export function oneSweepStepper(data: Data, options: { spinLimit: number; keysPerThread?: number }): Stepper & { readonly sort: OneSweep } {
  const { device, n } = data;
  if (n <= 512 && options.keysPerThread === undefined) throw new Error('OneSweep sorts 512 values or fewer in one step');
  const sort = new OneSweep(device, data.target.keys, data.target.values, n, { bits: data.bits, ...options });
  // The histogram, the scan, then one sweep per pass. A sweep's workgroups take their tiles from a
  // ticket and wait only on lower tiles, so a sweep can be dispatched a few workgroups at a time.
  const steps = sort['steps'];
  const alt = { keys: sort['keysAlt']!, values: sort['valuesAlt']! };
  const output = (p: number) => (p % 2 === 0 ? alt : data.target);
  // Copied over a pass's output values before it runs, so the page can tell the slots it hasn't written yet.
  const unwritten = words(device, n, UNWRITTEN);
  const { passes, tiles } = sort;
  let started = false, pass = 0, tile = 0, before = Promise.resolve(0);
  const done = () => pass === passes;
  const progress = (): Progress => done()
    ? { pass: passes - 1, passes, unit: tiles, units: tiles, done: true }
    : { pass, passes, unit: tile, units: tiles, done: false };
  const dispatch = (compute: GPUComputePassEncoder, step: (typeof steps)[number], groups: number) => {
    compute.setPipeline(step.pipeline);
    compute.setBindGroup(0, step.group);
    compute.dispatchWorkgroups(groups);
  };
  return {
    sort,
    unitName: 'tile',
    begin() {
      before = sort.fallbacks();
      started = true;
      pass = 0;
      tile = 0;
      const encoder = device.createCommandEncoder();
      data.reset(encoder);
      const compute = encoder.beginComputePass();
      for (const step of steps.slice(0, 2)) dispatch(compute, step, step.groups);
      compute.end();
      encoder.copyBufferToBuffer(unwritten, 0, output(0).values, 0, n * 4);
      device.queue.submit([encoder.finish()]);
      return progress();
    },
    advance(units) {
      const encoder = device.createCommandEncoder();
      for (let left = units; left > 0 && !done();) {
        if (tile === tiles) { // the last call ended a pass: start the next
          pass++;
          tile = 0;
          encoder.copyBufferToBuffer(unwritten, 0, output(pass).values, 0, n * 4);
        }
        const groups = Math.min(left, tiles - tile);
        const compute = encoder.beginComputePass();
        dispatch(compute, steps[2 + pass], groups);
        compute.end();
        left -= groups;
        tile += groups;
        if (tile < tiles) continue;
        if (pass === passes - 1) {
          pass = passes;
          if (passes % 2 === 1) {
            encoder.copyBufferToBuffer(alt.keys, 0, data.target.keys, 0, n * 4);
            encoder.copyBufferToBuffer(alt.values, 0, data.target.values, 0, n * 4);
          }
        } else if (units !== Infinity) break;
      }
      device.queue.submit([encoder.finish()]);
      return progress();
    },
    view() {
      if (!started || done()) {
        return { ...data.target, digitShift: 8 * (started ? passes - 1 : 0), digitBits: 8, dimUnwritten: false };
      }
      return { ...output(pass), digitShift: 8 * pass, digitBits: 8, dimUnwritten: true };
    },
    full: (encoder) => sort.encode(encoder),
    fallbacks: async () => (await sort.fallbacks()) - (await before),
    dispose() {
      sort.dispose();
      unwritten.destroy();
    },
  };
}

export function radixSortStepper(data: Data): Stepper {
  const { device, n } = data;
  const kernel = new RadixSortKernel({
    device, keys: data.target.keys, values: data.target.values, count: n, bit_count: Math.ceil(data.bits / 4) * 4,
  });
  const passes = kernel.pipelines.length; // one per 2 bits
  let done = 0;
  return {
    unitName: 'pass',
    begin() {
      done = 0;
      const encoder = device.createCommandEncoder();
      data.reset(encoder);
      device.queue.submit([encoder.finish()]);
      return { pass: 0, passes, unit: 0, units: passes, done: false };
    },
    advance(units) {
      const encoder = device.createCommandEncoder();
      const compute = encoder.beginComputePass();
      const { x, y } = kernel.dispatchSize;
      // What its private #dispatchPipelines does for every pass, for one.
      for (let i = 0; i < units && done < passes; i++, done++) {
        const { blockSumPipeline, reorderPipeline } = kernel.pipelines[done];
        compute.setPipeline(blockSumPipeline.pipeline);
        compute.setBindGroup(0, blockSumPipeline.bindGroup);
        compute.dispatchWorkgroups(x, y, 1);
        kernel.kernels.prefixSum.dispatch(compute);
        compute.setPipeline(reorderPipeline.pipeline);
        compute.setBindGroup(0, reorderPipeline.bindGroup);
        compute.dispatchWorkgroups(x, y, 1);
      }
      compute.end();
      device.queue.submit([encoder.finish()]);
      return { pass: done, passes, unit: done, units: passes, done: done === passes };
    },
    view() {
      // Pass i writes its temporary buffers when i is even and the caller's when odd.
      const odd = done % 2 === 1;
      const keys = odd ? kernel.buffers.tmpKeys : data.target.keys;
      const values = odd ? kernel.buffers.tmpValues! : data.target.values;
      return { keys, values, digitShift: 2 * Math.max(0, done - 1), digitBits: 2, dimUnwritten: false };
    },
    full(encoder) {
      const compute = encoder.beginComputePass();
      kernel.dispatch(compute);
      compute.end();
    },
    fallbacks: async () => 0,
    dispose() {
      // ponytail: its prefix sum's own buffers stay allocated until the page closes.
      for (const buffer of Object.values(kernel.buffers)) {
        if (buffer instanceof GPUBuffer && buffer !== data.target.keys && buffer !== data.target.values) buffer.destroy();
      }
    },
  };
}

/** three.js CountingSort on the page's device: values of 16 bits or fewer, one bin per value. */
export function countingSortStepper(gpu: Gpu, data: Data): Stepper {
  if (data.bits > 16) throw new Error('CountingSort needs values of 16 bits or fewer');
  const sort = new CountingSort(data.n, { binCount: 1 << data.bits });
  const keyAttribute = new StorageBufferAttribute(data.keys, 1);
  const keyNode = storage(keyAttribute, 'uint', data.n);
  sort.setBinNode(() => keyNode.element(instanceIndex));
  const backend = gpu.renderer.backend as unknown as { get(object: object): { buffer?: GPUBuffer } };
  let done = false;
  return {
    unitName: 'pass',
    begin() {
      done = false;
      return { pass: 0, passes: 1, unit: 0, units: 1, done };
    },
    advance() {
      sort.compute(gpu.renderer);
      done = true;
      return { pass: 0, passes: 1, unit: 1, units: 1, done };
    },
    view: () => ({
      // It writes an order, not the keys: the page draws the keys in that order.
      keys: data.source.keys,
      order: done ? backend.get(sort.orderAttribute).buffer : undefined,
      digitShift: 0, digitBits: data.bits, dimUnwritten: false,
    }),
    full() {
      throw new Error('CountingSort runs through three.js; use time()');
    },
    async time(repeats) {
      const { device, renderer } = gpu;
      await device.queue.onSubmittedWorkDone();
      if (!device.features.has('timestamp-query')) { // the wall clock, three's own encoding included
        const start = performance.now();
        for (let r = 0; r < repeats; r++) sort.compute(renderer);
        await device.queue.onSubmittedWorkDone();
        return (performance.now() - start) / repeats;
      }
      await renderer.resolveTimestampsAsync(TimestampQuery.COMPUTE); // drop what came before
      for (let r = 0; r < repeats; r++) sort.compute(renderer);
      await device.queue.onSubmittedWorkDone();
      const total = await renderer.resolveTimestampsAsync(TimestampQuery.COMPUTE);
      return total === undefined ? undefined : total / repeats;
    },
    fallbacks: async () => 0,
    // A new CountingSort comes with every rebuild, so free its buffers now: three destroys an
    // attribute's GPU buffer when the attribute is disposed. (Its pipelines stay cached.)
    dispose() {
      const nodes = [sort.binRead, sort.histogramAtomic, sort.offsetAtomic] as unknown as { value: { dispose(): void } }[];
      for (const attribute of [keyAttribute, sort.orderAttribute, ...nodes.map((node) => node.value)]) attribute.dispose();
    },
  };
}
