import { verdict } from '../verdict.ts';
import { type Colour, Stage } from './draw.ts';
import { type Data, download, initGpu, makeData } from './gpu.ts';
import { formatMs, makeValues, type Pattern, repeatsFor, spinLimit, unitsPerSecond, vsOneSweep } from './inputs.ts';
import { countingSortStepper, oneSweepStepper, type Progress, radixSortStepper, type Stepper } from './steppers.ts';
import { type Timing, timeSort, timingMethod } from './timing.ts';

type Algorithm = 'onesweep' | 'radix' | 'counting';
interface SortOptions { spinLimit?: number; keysPerThread?: number; subgroups?: boolean }
type AnyStepper = Stepper & { sort?: { subgroups: boolean; keysPerThread: number } };
const NAMES: Record<Algorithm, string> = { onesweep: 'OneSweep', radix: 'webgpu-radix-sort', counting: 'three CountingSort' };

const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const controls = {
  algorithm: $<HTMLSelectElement>('algorithm'), size: $<HTMLSelectElement>('size'), bits: $<HTMLSelectElement>('bits'),
  pattern: $<HTMLSelectElement>('pattern'), colour: $<HTMLSelectElement>('colour'), speed: $<HTMLInputElement>('speed'),
  tile: $<HTMLSelectElement>('tile'), subgroups: $<HTMLInputElement>('subgroups'), spin: $<HTMLInputElement>('spin'),
};
const buttons = { sort: $<HTMLButtonElement>('sort'), shuffle: $<HTMLButtonElement>('shuffle'), runall: $<HTMLButtonElement>('runall'), stop: $<HTMLButtonElement>('stop') };
const canvas = $<HTMLCanvasElement>('stage'), status = $('status'), strip = $('strip'), message = $('message');
const countingOption = controls.algorithm.querySelector<HTMLOptionElement>('[value=counting]')!;

/** Bumped to stop the sort that is playing. */
let token = 0;
const stop = () => token++;
/** Set once the page can't go on: no WebGPU, a GPU error or a lost device. */
let broken = false;
function fail(text: string) {
  stop();
  if (broken) return;
  broken = true;
  message.textContent = text;
  for (const element of [...Object.values(controls), ...Object.values(buttons)]) element.disabled = true;
}

const gpu = await initGpu().catch(() => undefined);
if (!gpu) {
  fail('This demo needs WebGPU: Chrome or Edge 113+, Safari 26+, or Firefox 141+ on Windows.');
  throw new Error('no WebGPU');
}
const watch = (device: GPUDevice) => {
  device.addEventListener('uncapturederror', (event) =>
    fail(`GPU error: ${(event as GPUUncapturedErrorEvent).error.message} Reload the page to start again.`));
  void device.lost.then((info) =>
    fail(`The GPU device was lost (${info.reason}): ${(info.message || 'no message').replace(/\.$/, '')}. Reload the page to start again.`));
};
watch(gpu.device);
let plain: GPUDevice | undefined;
const plainDevice = async () => {
  if (!plain) watch((plain = await gpu.plain()));
  return plain;
};
if (!gpu.hasSubgroups) {
  controls.subgroups.checked = false;
  controls.subgroups.disabled = true;
  $('subgroups-note').textContent = 'this device has no subgroups';
}
const stage = new Stage(canvas);

function makeStepper(algorithm: Algorithm, data: Data, options: SortOptions): AnyStepper {
  if (algorithm === 'onesweep') return oneSweepStepper(data, { spinLimit: options.spinLimit ?? 64, keysPerThread: options.keysPerThread });
  return algorithm === 'radix' ? radixSortStepper(data) : countingSortStepper(gpu!, data);
}

/** The device a sort runs on: the page's, or for OneSweep with subgroups off, one without them. */
const deviceFor = async (algorithm: Algorithm, options: SortOptions) =>
  algorithm === 'onesweep' && options.subgroups === false && gpu.hasSubgroups ? plainDevice() : gpu.device;

/** Reads the result of a finished stepper back and checks it. */
async function verify(data: Data, stepper: AnyStepper) {
  const view = stepper.view();
  const order = view.order && await download(data.device, view.order, data.n);
  const [keys, values] = order
    ? [Uint32Array.from(order, (i) => data.keys[i]), order]
    : [await download(data.device, view.keys, data.n), await download(data.device, view.values!, data.n)];
  let result = verdict(data.keys, keys, values);
  if (stepper.sort) result += ` fb ${await stepper.fallbacks()}, ${stepper.sort.subgroups ? 'subgroups' : 'masks'}`;
  return result;
}

// --- The page's one sort -------------------------------------------------------------------------

let seed = 1;
let current: { data: Data; values: string; stepper: AnyStepper; algorithm: Algorithm } | undefined;
/** Rebuilds and sorts, one after another. */
let queue = Promise.resolve();
const enqueue = (work: () => Promise<unknown>) => {
  queue = queue.then(work).then(() => {}, (error: Error) => fail(`${error.message} Reload the page to start again.`));
  return queue;
};
const settings = () => ({
  algorithm: controls.algorithm.value as Algorithm,
  n: Number(controls.size.value),
  bits: Number(controls.bits.value),
  pattern: controls.pattern.value as Pattern,
  options: {
    spinLimit: spinLimit(controls.spin.value),
    keysPerThread: controls.tile.value === 'auto' ? undefined : Number(controls.tile.value),
    subgroups: controls.subgroups.checked,
  } as SortOptions,
});

function draw() {
  if (!current || broken) return;
  stage.draw(current.stepper.view(), current.data.n, current.data.bits, controls.colour.value as Colour);
}

/** Back to the shuffled values, with a sort built from the settings. */
async function rebuild() {
  const s = settings();
  // CountingSort keeps one bin per value.
  countingOption.disabled = s.bits > 16;
  if (s.algorithm === 'counting' && s.bits > 16) controls.algorithm.value = s.algorithm = 'onesweep';
  $('os').hidden = s.algorithm !== 'onesweep';
  const device = await deviceFor(s.algorithm, s.options);
  const values = [s.n, s.bits, s.pattern, seed].join();
  current?.stepper.dispose();
  let data = current?.data;
  if (!data || data.device !== device || current!.values !== values) {
    data?.dispose();
    data = makeData(device, makeValues(s.n, s.bits, s.pattern, seed), s.bits);
  } else { // the same values, which the last sort left sorted (or half sorted): back to shuffled
    const encoder = device.createCommandEncoder();
    data.reset(encoder);
    device.queue.submit([encoder.finish()]);
  }
  current = { data, values, stepper: makeStepper(s.algorithm, data, s.options), algorithm: s.algorithm };
  stage.use(device);
  status.textContent = `${s.n.toLocaleString('en')} values, shuffled. Press Sort.`;
  strip.replaceChildren();
  $('legend').textContent = '';
  draw();
}

function describe(progress: Progress, fallbacks: number) {
  const { stepper, algorithm } = current!;
  const prefix = progress.done ? 'sorted · ' : '';
  if (algorithm === 'onesweep') {
    return `${prefix}pass ${progress.pass + 1} of ${progress.passes} · tile ${progress.unit} of ${progress.units} · ` +
      `fallbacks ${fallbacks} · ranking with ${stepper.sort!.subgroups ? 'subgroups' : 'bitmasks'}`;
  }
  if (algorithm === 'radix') return `${prefix}pass ${progress.unit} of ${progress.units} (2 bits each)`;
  return `${prefix}one step: count, prefix sum, scatter`;
}

/** The strip: one cell per tile (or pass) of this pass, at most 256 cells. */
function showStrip(before: Progress, now: Progress) {
  const per = Math.ceil(now.units / 256);
  const cells = Math.ceil(now.units / per);
  const from = before.pass === now.pass && !before.done ? before.unit : 0;
  strip.style.gridTemplateColumns = `repeat(${cells}, 1fr)`;
  strip.replaceChildren(...Array.from({ length: cells }, (_, c) => {
    const cell = document.createElement('i');
    if (c * per < now.unit) cell.className = (c + 1) * per > from ? 'latest' : 'written';
    return cell;
  }));
  const unit = current!.stepper.unitName === 'tile' ? 'tiles of this pass' : 'passes';
  $('legend').innerHTML = `${unit}${per > 1 ? ` (${per} per cell)` : ''}:` +
    '<i style="background:#3b6df0"></i>written<i style="background:#e0a030"></i>written in this step' +
    '<i style="background:#2a2a2a"></i>not started';
}

/** Plays the current sort at the speed of the slider; false if it was stopped. */
async function play(): Promise<boolean> {
  const mine = token;
  const { stepper } = current!;
  let progress = stepper.begin();
  draw(); // the sort as it starts, not the last result: the first step can be a while at slow speeds
  let fallbacks = 0;
  const show = (before: Progress) => {
    status.textContent = describe(progress, fallbacks);
    showStrip(before, progress);
  };
  show(progress);
  const total = stepper.unitName === 'tile' ? progress.units * progress.passes : progress.units;
  let last = performance.now(), due = 0;
  while (!progress.done) {
    const now = await new Promise<number>(requestAnimationFrame);
    if (mine !== token || broken) return false;
    // Tiles due by now at the slider's speed, read every frame so it can change mid-sort.
    // (A frame's time can be a little before last, and Infinity times a negative is -Infinity.)
    const rate = unitsPerSecond(Number(controls.speed.value), total);
    due = rate === Infinity ? Infinity : due + rate * Math.max(0, now - last) / 1000;
    last = now;
    if (due < 1) continue;
    const before = progress;
    progress = stepper.advance(due === Infinity ? Infinity : Math.floor(due));
    due -= Math.floor(due);
    draw();
    show(before);
    if (progress.pass !== before.pass || progress.done) {
      const shown = progress;
      void stepper.fallbacks().then((count) => {
        fallbacks = count;
        if (shown === progress && mine === token) status.textContent = describe(progress, fallbacks);
      });
    }
  }
  return true;
}

for (const name of ['algorithm', 'size', 'bits', 'pattern', 'tile', 'subgroups', 'spin'] as const) {
  controls[name].addEventListener('change', () => { stop(); void enqueue(rebuild); });
}
// Show the spin limit the sort will use (typing past min/max isn't stopped by the browser).
controls.spin.addEventListener('change', () => { controls.spin.value = String(spinLimit(controls.spin.value)); });
/** The current sort's time at full speed. Its buffers end sorted, as the sort left them. */
async function timeCurrent(): Promise<Timing> {
  const { data, stepper } = current!;
  const repeats = repeatsFor(data.n);
  if (stepper.time) {
    return { ms: await stepper.time(repeats), method: data.device.features.has('timestamp-query') ? 'timestamps' : 'wall clock' };
  }
  return timeSort(data.device, (encoder) => data.reset(encoder), (encoder) => stepper.full(encoder), repeats);
}

/** Settings that rebuild the sort, locked while Run all runs; colour and speed stay free. */
const locked = [controls.algorithm, controls.size, controls.bits, controls.pattern, controls.tile, controls.subgroups,
  controls.spin, buttons.sort, buttons.shuffle, buttons.runall];
function lock(on: boolean) {
  for (const element of locked) element.disabled = on || broken || (element === controls.subgroups && !gpu!.hasSubgroups);
  buttons.stop.hidden = !on;
}

/** Every sort that takes these values, in turn: played on the stage, then timed at full speed. */
async function runAll() {
  const mine = token;
  const s = settings();
  const table = $<HTMLTableElement>('table');
  const caption = table.createCaption();
  table.replaceChildren(caption);
  caption.textContent = `Run all: ${s.n.toLocaleString('en')} ${s.pattern} ${s.bits}-bit values · ${repeatsFor(s.n)} sorts each, at full speed`;
  table.insertRow().innerHTML = '<th>algorithm</th><th>GPU ms per sort</th><th>vs OneSweep</th><th>timed with</th>';
  table.hidden = false;
  lock(true);
  let base: number | undefined;
  try {
    for (const algorithm of (['onesweep', 'radix', 'counting'] as const).filter((a) => a !== 'counting' || s.bits <= 16)) {
      controls.algorithm.value = algorithm;
      await rebuild();
      if (!(await play())) return;
      const timing = await timeCurrent();
      if (mine !== token) return;
      const sort = current!.stepper.sort;
      if (algorithm === 'onesweep') base = timing.ms;
      const name = sort
        ? `OneSweep (tiles of ${256 * sort.keysPerThread}, ${sort.subgroups ? 'subgroups' : 'bitmasks'}, spin limit ${s.options.spinLimit})`
        : NAMES[algorithm];
      const row = table.insertRow();
      for (const text of [name, formatMs(timing.ms), vsOneSweep(timing.ms, base), timing.method]) row.insertCell().textContent = text;
    }
  } finally {
    lock(false);
  }
}

controls.colour.addEventListener('change', draw);
buttons.shuffle.addEventListener('click', () => { stop(); seed++; void enqueue(rebuild); });
buttons.sort.addEventListener('click', () => {
  stop();
  void enqueue(async () => {
    // At full speed there is nothing to watch: show the time instead.
    if (!(await play()) || controls.speed.value !== '100') return;
    const timing = await timeCurrent();
    status.textContent += ` · ${formatMs(timing.ms)} ms per sort (${timing.method})`;
  });
});
buttons.runall.addEventListener('click', () => { stop(); void enqueue(runAll); });
buttons.stop.addEventListener('click', stop);
new ResizeObserver(draw).observe(canvas);

const info = (gpu.device as GPUDevice & { adapterInfo?: GPUAdapterInfo }).adapterInfo;
// In this order: Edge's and Chrome on iOS's agents also name Chrome or Safari.
const names: [string, string][] = [['Edg', 'Edge'], ['CriOS', 'Chrome on iOS'], ['FxiOS', 'Firefox on iOS'], ['Firefox', 'Firefox'], ['Chrome', 'Chrome'], ['Version', 'Safari']];
const browserName = names.map(([key, name]) => [name, new RegExp(`${key}/(\\d+)`).exec(navigator.userAgent)?.[1]])
  .find(([, version]) => version)?.join(' ') ?? 'this browser';
$('footer').innerHTML = '';
$('footer').append(
  `GPU: ${[info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' ') || 'unknown'} · ${browserName} · ` +
  `subgroups: ${gpu.hasSubgroups ? 'yes' : 'no'} · times from ${timingMethod(gpu.device) === 'timestamps'
    ? 'GPU timestamps' : 'the wall clock from submit to completion (WebKit, or no timestamp queries)'}.`,
  document.createElement('br'),
  Object.assign(document.createElement('a'), { href: 'bench.html', textContent: 'The benchmark' }),
  ': every sort at every size, checked. ',
  Object.assign(document.createElement('a'), { href: 'https://github.com/elx3020/webgpu-radix-onesweep', textContent: 'Source on GitHub' }),
  '.',
);
await enqueue(rebuild);

/** For tests: one stepped sort, `chunk` tiles (or passes) at a time, read back and checked. */
async function check(algorithm: Algorithm, n: number, bits: number, pattern: Pattern, chunk: number, options: SortOptions = {}) {
  const data = makeData(await deviceFor(algorithm, options), makeValues(n, bits, pattern, 1), bits);
  const stepper = makeStepper(algorithm, data, options);
  try {
    stepper.begin();
    while (!stepper.advance(chunk).done);
    return await verify(data, stepper);
  } finally {
    stepper.dispose();
    data.dispose();
  }
}

Object.assign(window, {
  __demo: { check, gpu, verifyCurrent: () => verify(current!.data, current!.stepper), idle: () => queue },
});
