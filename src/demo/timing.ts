import { download } from './gpu.ts';
import { isWebKit } from './inputs.ts';

export interface Timing { ms: number | undefined; method: 'timestamps' | 'wall clock' }

/** How this page times a sort on `device`. On WebKit, empty timestamp passes lost the device on an iPad. */
export const timingMethod = (device: GPUDevice): Timing['method'] =>
  !isWebKit(navigator.userAgent) && device.features.has('timestamp-query') ? 'timestamps' : 'wall clock';

/**
 * GPU ms per `sort`: `repeats` of (reset, sort) in one command buffer minus `repeats` resets, divided
 * by `repeats`. Each batch is its own submit, timed by timestamps written by empty passes around it,
 * or by the wall clock from submit to completion. The median of 3 keeps one batch slowed by other
 * work on the GPU (another tab, another app) out of the result. The resets run first, so the
 * buffers end sorted.
 */
export async function timeSort(device: GPUDevice, reset: (encoder: GPUCommandEncoder) => void,
                               sort: (encoder: GPUCommandEncoder) => void, repeats: number): Promise<Timing> {
  const both = (encoder: GPUCommandEncoder) => {
    reset(encoder);
    sort(encoder);
  };
  const method = timingMethod(device);
  const batch = async (body: (encoder: GPUCommandEncoder) => void) => {
    await device.queue.onSubmittedWorkDone();
    const encoder = device.createCommandEncoder();
    if (method === 'wall clock') {
      for (let r = 0; r < repeats; r++) body(encoder);
      const commands = encoder.finish();
      const start = performance.now();
      device.queue.submit([commands]);
      await device.queue.onSubmittedWorkDone();
      return performance.now() - start;
    }
    const querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
    const resolved = device.createBuffer({ size: 2 * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    const mark = (m: number) => encoder.beginComputePass({ timestampWrites: { querySet, endOfPassWriteIndex: m } }).end();
    mark(0);
    for (let r = 0; r < repeats; r++) body(encoder);
    mark(1);
    encoder.resolveQuerySet(querySet, 0, 2, resolved, 0);
    device.queue.submit([encoder.finish()]);
    const t = new BigUint64Array((await download(device, resolved, 4)).buffer);
    querySet.destroy();
    resolved.destroy();
    return Number(t[1] - t[0]) / 1e6;
  };
  const samples: number[] = [];
  for (let trial = 0; trial < 3; trial++) {
    const resets = await batch(reset);
    samples.push((await batch(both) - resets) / repeats);
  }
  return { ms: samples.sort((a, b) => a - b)[1], method };
}
