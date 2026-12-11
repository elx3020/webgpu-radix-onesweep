import { Stage } from './draw.ts';
import { initGpu, makeData } from './gpu.ts';
import { makeValues } from './inputs.ts';

const gpu = await initGpu();
const stage = new Stage(document.querySelector<HTMLCanvasElement>('#stage')!);
stage.use(gpu.device);
const data = makeData(gpu.device, makeValues(16384, 14, 'random', 1), 14);
const colour = new URLSearchParams(location.search).get('colour') === 'digit' ? 'digit' : 'height';
stage.draw({ keys: data.target.keys, digitShift: 0, digitBits: 8, dimUnwritten: false }, data.n, 14, colour);
