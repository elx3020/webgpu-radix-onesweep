import { verdict } from '../verdict.ts';
import { Stage } from './draw.ts';
import { download, initGpu, makeData } from './gpu.ts';
import { makeValues, type Pattern } from './inputs.ts';
import { countingSortStepper, oneSweepStepper, radixSortStepper, type Stepper } from './steppers.ts';

type Algorithm = 'onesweep' | 'radix' | 'counting';
interface SortOptions { spinLimit?: number; keysPerThread?: number; subgroups?: boolean }

const gpu = await initGpu();
const stage = new Stage(document.querySelector<HTMLCanvasElement>('#stage')!);
stage.use(gpu.device);
const shown = makeData(gpu.device, makeValues(16384, 14, 'random', 1), 14);
const colour = new URLSearchParams(location.search).get('colour') === 'digit' ? 'digit' : 'height';
stage.draw({ keys: shown.target.keys, digitShift: 0, digitBits: 8, dimUnwritten: false }, shown.n, 14, colour);

async function stepperFor(algorithm: Algorithm, n: number, bits: number, pattern: Pattern, options: SortOptions = {}) {
  const device = options.subgroups === false ? await gpu.plain() : gpu.device;
  const data = makeData(device, makeValues(n, bits, pattern, 1), bits);
  const stepper: Stepper & { sort?: { subgroups: boolean } } = algorithm === 'onesweep'
    ? oneSweepStepper(data, { spinLimit: options.spinLimit ?? 64, keysPerThread: options.keysPerThread })
    : algorithm === 'radix' ? radixSortStepper(data) : countingSortStepper(gpu, data);
  return { data, stepper };
}

/** For tests: one stepped sort, `chunk` tiles (or passes) at a time, read back and checked. */
async function check(algorithm: Algorithm, n: number, bits: number, pattern: Pattern, chunk: number, options: SortOptions = {}) {
  const { data, stepper } = await stepperFor(algorithm, n, bits, pattern, options);
  try {
    stepper.begin();
    while (!stepper.advance(chunk).done);
    const view = stepper.view();
    const order = view.order && await download(data.device, view.order, n);
    const [keys, values] = order
      ? [Uint32Array.from(order, (i) => data.keys[i]), order]
      : [await download(data.device, view.keys, n), await download(data.device, view.values!, n)];
    let result = verdict(data.keys, keys, values);
    if (stepper.sort) result += ` fb ${await stepper.fallbacks()}, ${stepper.sort.subgroups ? 'subgroups' : 'masks'}`;
    return result;
  } finally {
    stepper.dispose();
    data.dispose();
  }
}

Object.assign(window, { __demo: { check, gpu } });
