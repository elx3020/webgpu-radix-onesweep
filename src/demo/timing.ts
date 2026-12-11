import { download } from './gpu.ts';
import { isWebKit } from './inputs.ts';

export interface Timing { ms: number | undefined; method: 'timestamps' | 'wall clock' }

/** How this page times a sort on `device`. On WebKit, empty timestamp passes lost the device on an iPad. */
export const timingMethod = (device: GPUDevice): Timing['method'] =>
  !isWebKit(navigator.userAgent) && device.features.has('timestamp-query') ? 'timestamps' : 'wall clock';

/**
 * GPU ms per `sort`: `repeats` of (reset, sort) in one command buffer minus `repeats` resets, divided
 * by `repeats`. From timestamps written by empty passes around each batch, as the benchmark does, or
 * from the wall clock of submitting each batch (the median of 3). The resets run first, so the
 * buffers end sorted.
 */
export async function timeSort(device: GPUDevice, reset: (encoder: GPUCommandEncoder) => void,
                               sort: (encoder: GPUCommandEncoder) => void, repeats: number): Promise<Timing> {
  const both = (encoder: GPUCommandEncoder) => {
    reset(encoder);
    sort(encoder);
  };
  const method = timingMethod(device);
  if (method === 'wall clock') {
    const batch = async (body: (encoder: GPUCommandEncoder) => void) => {
      const encoder = device.createCommandEncoder();
      for (let r = 0; r < repeats; r++) body(encoder);
      const commands = encoder.finish();
      await device.queue.onSubmittedWorkDone();
      const start = performance.now();
      device.queue.submit([commands]);
      await device.queue.onSubmittedWorkDone();
      return performance.now() - start;
    };
    const samples: number[] = [];
    for (let trial = 0; trial < 3; trial++) {
      const resets = await batch(reset);
      samples.push((await batch(both) - resets) / repeats);
    }
    return { ms: samples.sort((a, b) => a - b)[1], method };
  }
  // Marker m writes its end at index m: the resets run from marker 0 to 1, the sorts from 2 to 3.
  const querySet = device.createQuerySet({ type: 'timestamp', count: 4 });
  const resolved = device.createBuffer({ size: 4 * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
  const encoder = device.createCommandEncoder();
  const mark = (m: number) => encoder.beginComputePass({ timestampWrites: { querySet, endOfPassWriteIndex: m } }).end();
  mark(0);
  for (let r = 0; r < repeats; r++) reset(encoder);
  mark(1);
  mark(2);
  for (let r = 0; r < repeats; r++) both(encoder);
  mark(3);
  encoder.resolveQuerySet(querySet, 0, 4, resolved, 0);
  device.queue.submit([encoder.finish()]);
  const t = new BigUint64Array((await download(device, resolved, 8)).buffer);
  querySet.destroy();
  resolved.destroy();
  return { ms: Number(t[3] - t[2] - (t[1] - t[0])) / repeats / 1e6, method };
}
