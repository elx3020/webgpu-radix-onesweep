/**
 * OneSweep LSD radix sort (Adinets & Merrill 2022) for WebGPU, sorting u32 keys with u32 values.
 *
 * One histogram pass counts every digit of every pass at once, a one-workgroup scan turns the
 * counts into global digit starts, then each 8-bit digit takes ONE dispatch: every workgroup ranks
 * its tile of 2048 keys, finds where its keys go with a decoupled look-back over the tiles before
 * it, and scatters.
 *
 * WebGPU does not promise that a workgroup keeps running while another waits on it, and the
 * original look-back spins until the tile before it reports. Two things make it safe here:
 *   - Tiles are handed out by an atomic ticket in the order workgroups start, so a workgroup only
 *     waits on tiles some started workgroup owns.
 *   - Decoupled Fallback (Smith, Levien & Owens): after `spinLimit` fruitless looks at a tile, the
 *     waiting workgroup counts that tile's digits itself from its keys, publishes the counts for
 *     everyone, and moves on. Nothing waits forever.
 *
 * No subgroup operations (they are an optional WebGPU feature): threads with the same digit find
 * each other through a bitmask per digit in workgroup memory.
 */

const WG = 256;
const KEYS_PER_THREAD = 8;
const TILE = WG * KEYS_PER_THREAD;
const PARAMS_BYTES = 32;

const params = /* wgsl */ `
struct Params { count: u32, shift: u32, passIndex: u32, tiles: u32, spinLimit: u32, passes: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> params: Params;
const WG = ${WG}u;
const KPT = ${KEYS_PER_THREAD}u;
const TILE = ${TILE}u;
`;

/** Counts the digits of every pass in one read of the keys. */
const histogramShader = (passes: number) => params + /* wgsl */ `
@group(0) @binding(1) var<storage, read> keysIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> hist: array<atomic<u32>>;
var<workgroup> counts: array<atomic<u32>, ${passes * 256}>;

@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) t: u32) {
  let base = group.x * TILE;
  for (var r = 0u; r < KPT; r++) {
    let i = base + r * WG + t;
    if (i < params.count) {
      let key = keysIn[i];
      for (var p = 0u; p < ${passes}u; p++) { atomicAdd(&counts[p * 256u + ((key >> (8u * p)) & 255u)], 1u); }
    }
  }
  workgroupBarrier();
  for (var p = 0u; p < ${passes}u; p++) {
    let c = atomicLoad(&counts[p * 256u + t]);
    if (c != 0u) { atomicAdd(&hist[p * 256u + t], c); }
  }
}`;

/** One workgroup: each pass's 256 digit counts become exclusive global starts, in place. */
const scanShader = (passes: number) => /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> hist: array<u32>;
var<workgroup> sums: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  for (var p = 0u; p < ${passes}u; p++) {
    let own = hist[p * 256u + t];
    sums[t] = own;
    workgroupBarrier();
    for (var offset = 1u; offset < 256u; offset <<= 1u) {
      var add = 0u;
      if (t >= offset) { add = sums[t - offset]; }
      workgroupBarrier();
      sums[t] += add;
      workgroupBarrier();
    }
    hist[p * 256u + t] = sums[t] - own;
    workgroupBarrier();
  }
}`;

/** One digit pass. Thread t owns digit t in the look-back. */
const sweepShader = params + /* wgsl */ `
@group(0) @binding(1) var<storage, read> keysIn: array<u32>;
@group(0) @binding(2) var<storage, read> valuesIn: array<u32>;
@group(0) @binding(3) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(4) var<storage, read_write> valuesOut: array<u32>;
@group(0) @binding(5) var<storage, read> offsets: array<u32>;
// Per pass, tile and digit: a flag in the top two bits and a count below. Flag and count share
// one word, so a relaxed atomic load sees both together.
@group(0) @binding(6) var<storage, read_write> status: array<atomic<u32>>;
// Per pass: the tile ticket. Then: how many fallbacks ran, for the report.
@group(0) @binding(7) var<storage, read_write> counters: array<atomic<u32>>;

const NONE = 256u; // the digit of a slot past the end of the keys
const AGGREGATE = 0x40000000u; // the tile's own count is known
const INCLUSIVE = 0x80000000u; // the count of this and every earlier tile is known
const FLAGS = 0xC0000000u;
const VALUE = 0x3FFFFFFFu;

// First 256 digits x 8 words of "which threads hold this digit", then the tile in sorted order.
var<workgroup> scratch: array<atomic<u32>, ${TILE}>;
var<workgroup> digitCount: array<u32, 256>;
var<workgroup> digitStart: array<u32, 256>;
var<workgroup> tileBase: array<u32, 256>;
var<workgroup> stolen: array<atomic<u32>, 256>;
var<workgroup> ticket: u32;
var<workgroup> stallCount: atomic<u32>;
var<workgroup> pendingCount: atomic<u32>;
var<workgroup> stallsSeen: u32;
var<workgroup> pendingSeen: u32;

fn digitOf(key: u32) -> u32 { return (key >> params.shift) & 255u; }
fn slot(tile: u32, digit: u32) -> u32 { return (params.passIndex * params.tiles + tile) * 256u + digit; }

@compute @workgroup_size(${WG})
fn main(@builtin(local_invocation_index) t: u32) {
  if (t == 0u) { ticket = atomicAdd(&counters[params.passIndex], 1u); }
  let tile = workgroupUniformLoad(&ticket);
  let base = tile * TILE;

  // Key r of thread t is element base + r * WG + t: reads are coalesced, and (r, t) order is input order.
  var keys: array<u32, ${KEYS_PER_THREAD}>;
  var vals: array<u32, ${KEYS_PER_THREAD}>;
  var digits: array<u32, ${KEYS_PER_THREAD}>;
  var ranks: array<u32, ${KEYS_PER_THREAD}>;
  for (var r = 0u; r < KPT; r++) {
    let i = base + r * WG + t;
    digits[r] = NONE;
    if (i < params.count) { keys[r] = keysIn[i]; vals[r] = valuesIn[i]; digits[r] = digitOf(keys[r]); }
  }

  // Stable rank within the tile, one round per r. Each thread sets its bit in its digit's mask;
  // the bits below its own count the earlier keys with that digit in this round.
  let word = t >> 5u;
  let bit = 1u << (t & 31u);
  for (var r = 0u; r < KPT; r++) {
    let d = digits[r];
    if (d != NONE) { atomicOr(&scratch[d * 8u + word], bit); }
    workgroupBarrier();
    var before = 0u;
    var total = 0u;
    if (d != NONE) {
      for (var w = 0u; w < 8u; w++) {
        let m = atomicLoad(&scratch[d * 8u + w]);
        total += countOneBits(m);
        if (w < word) { before += countOneBits(m); }
      }
      before += countOneBits(atomicLoad(&scratch[d * 8u + word]) & (bit - 1u));
      ranks[r] = digitCount[d] + before;
    }
    workgroupBarrier();
    if (d != NONE) {
      atomicStore(&scratch[d * 8u + word], 0u); // every word with a bit set has a thread here to clear it
      if (before + 1u == total) { digitCount[d] += total; } // the round's last key with this digit
    }
    workgroupBarrier();
  }

  // Where each digit starts within the tile.
  let own = digitCount[t];
  digitStart[t] = own;
  workgroupBarrier();
  for (var offset = 1u; offset < 256u; offset <<= 1u) {
    var add = 0u;
    if (t >= offset) { add = digitStart[t - offset]; }
    workgroupBarrier();
    digitStart[t] += add;
    workgroupBarrier();
  }
  digitStart[t] -= own;

  // Decoupled look-back with fallback, all threads in step over tiles j - 1, j - 2, ...
  var prefix = 0u;
  var done = tile == 0u;
  atomicMax(&status[slot(tile, t)], select(AGGREGATE, INCLUSIVE, done) | own);
  var j = tile;
  var spins = 0u;
  loop {
    if (!done) { atomicAdd(&pendingCount, 1u); }
    workgroupBarrier();
    if (t == 0u) { pendingSeen = atomicExchange(&pendingCount, 0u); }
    if (workgroupUniformLoad(&pendingSeen) == 0u) { break; }

    var flag = 0u;
    var value = 0u;
    if (!done) {
      let s = atomicLoad(&status[slot(j - 1u, t)]);
      flag = s & FLAGS;
      value = s & VALUE;
      if (flag == 0u) { atomicAdd(&stallCount, 1u); }
    }
    workgroupBarrier();
    if (t == 0u) { stallsSeen = atomicExchange(&stallCount, 0u); }
    if (workgroupUniformLoad(&stallsSeen) == 0u) {
      if (!done) { prefix += value; done = flag == INCLUSIVE; }
      j -= 1u;
      spins = 0u;
    } else {
      spins += 1u;
      if (spins > params.spinLimit) {
        // Fallback: count tile j - 1's digits from its keys and publish them. atomicMax never
        // lowers a flag, and every party computes the same counts for a tile.
        atomicStore(&stolen[t], 0u);
        workgroupBarrier();
        let other = (j - 1u) * TILE;
        for (var r = 0u; r < KPT; r++) {
          let i = other + r * WG + t;
          if (i < params.count) { atomicAdd(&stolen[digitOf(keysIn[i])], 1u); }
        }
        workgroupBarrier();
        let mine = select(AGGREGATE, INCLUSIVE, j == 1u) | atomicLoad(&stolen[t]);
        let now = max(atomicMax(&status[slot(j - 1u, t)], mine), mine);
        if (!done) { prefix += now & VALUE; done = (now & FLAGS) == INCLUSIVE; }
        if (t == 0u) { atomicAdd(&counters[params.passes], 1u); }
        j -= 1u;
        spins = 0u;
      }
    }
  }
  if (tile != 0u) { atomicMax(&status[slot(tile, t)], INCLUSIVE | (prefix + own)); }
  tileBase[t] = offsets[params.passIndex * 256u + t] + prefix;
  workgroupBarrier();

  // Sort the tile in workgroup memory first, so that neighbouring threads write neighbouring addresses.
  for (var r = 0u; r < KPT; r++) {
    let d = digits[r];
    if (d != NONE) { atomicStore(&scratch[digitStart[d] + ranks[r]], keys[r]); }
  }
  workgroupBarrier();
  let valid = min(TILE, params.count - base);
  var dst: array<u32, ${KEYS_PER_THREAD}>;
  for (var r = 0u; r < KPT; r++) {
    let p = r * WG + t;
    if (p < valid) {
      let key = atomicLoad(&scratch[p]);
      let d = digitOf(key);
      dst[r] = tileBase[d] + p - digitStart[d];
      keysOut[dst[r]] = key;
    }
  }
  workgroupBarrier();
  for (var r = 0u; r < KPT; r++) {
    let d = digits[r];
    if (d != NONE) { atomicStore(&scratch[digitStart[d] + ranks[r]], vals[r]); }
  }
  workgroupBarrier();
  for (var r = 0u; r < KPT; r++) {
    let p = r * WG + t;
    if (p < valid) { valuesOut[dst[r]] = atomicLoad(&scratch[p]); }
  }
}`;

export class OneSweep {
  readonly passes: number;
  readonly tiles: number;
  /** Sorts encoded so far; the fallback count is over all of them. */
  runs = 0;
  private hist: GPUBuffer;
  private counters: GPUBuffer;
  private status: GPUBuffer;
  private keysAlt: GPUBuffer;
  private valuesAlt: GPUBuffer;
  private uniforms: GPUBuffer[];
  private pipelines: { histogram: GPUComputePipeline; scan: GPUComputePipeline; sweep: GPUComputePipeline };
  private groups: { histogram: GPUBindGroup; scan: GPUBindGroup; sweep: GPUBindGroup[] };

  /** Sorts `keys` and `values` (u32 each, `count` of them) in place by the low `bits` bits of the keys. */
  constructor(private device: GPUDevice, private keys: GPUBuffer, private values: GPUBuffer, private count: number,
              { bits = 32, spinLimit = 64 } = {}) {
    // ponytail: one dispatch row of tiles, at most 65535 workgroups; 2D dispatch if more is ever needed.
    if (count > 1 << 26) throw new Error('OneSweep: at most 2^26 keys');
    this.passes = Math.ceil(bits / 8);
    this.tiles = Math.ceil(count / TILE);
    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const buffer = (size: number, usage = storage) => device.createBuffer({ size: Math.max(16, size), usage });
    this.keysAlt = buffer(count * 4);
    this.valuesAlt = buffer(count * 4);
    this.hist = buffer(this.passes * 256 * 4);
    this.counters = buffer((this.passes + 1) * 4);
    this.status = buffer(this.passes * this.tiles * 256 * 4);
    this.uniforms = Array.from({ length: this.passes }, () =>
      buffer(PARAMS_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST));
    this.setSpinLimit(spinLimit);

    const pipeline = (code: string) => device.createComputePipeline({
      layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
    });
    this.pipelines = {
      histogram: pipeline(histogramShader(this.passes)),
      scan: pipeline(scanShader(this.passes)),
      sweep: pipeline(sweepShader),
    };
    const group = (target: GPUComputePipeline, buffers: GPUBuffer[]) => device.createBindGroup({
      layout: target.getBindGroupLayout(0),
      entries: buffers.map((resource, binding) => ({ binding, resource })),
    });
    this.groups = {
      histogram: group(this.pipelines.histogram, [this.uniforms[0], keys, this.hist]),
      scan: group(this.pipelines.scan, [this.hist]),
      sweep: this.uniforms.map((uniform, p) => {
        const [keysIn, valuesIn, keysOut, valuesOut] = p % 2 === 0
          ? [keys, values, this.keysAlt, this.valuesAlt]
          : [this.keysAlt, this.valuesAlt, keys, values];
        return group(this.pipelines.sweep, [uniform, keysIn, valuesIn, keysOut, valuesOut, this.hist, this.status, this.counters]);
      }),
    };
  }

  /** Look-back rounds a workgroup waits on a tile before counting it itself (0: at once). */
  setSpinLimit(spinLimit: number) {
    for (let p = 0; p < this.passes; p++) {
      this.device.queue.writeBuffer(this.uniforms[p], 0,
        new Uint32Array([this.count, 8 * p, p, this.tiles, spinLimit, this.passes, 0, 0]));
    }
  }

  encode(encoder: GPUCommandEncoder) {
    encoder.clearBuffer(this.hist);
    encoder.clearBuffer(this.counters, 0, this.passes * 4); // the tickets; the fallback count goes on
    encoder.clearBuffer(this.status);
    const pass = encoder.beginComputePass();
    pass.setPipeline(this.pipelines.histogram);
    pass.setBindGroup(0, this.groups.histogram);
    pass.dispatchWorkgroups(this.tiles);
    pass.setPipeline(this.pipelines.scan);
    pass.setBindGroup(0, this.groups.scan);
    pass.dispatchWorkgroups(1);
    pass.setPipeline(this.pipelines.sweep);
    for (const sweep of this.groups.sweep) {
      pass.setBindGroup(0, sweep);
      pass.dispatchWorkgroups(this.tiles);
    }
    pass.end();
    if (this.passes % 2 === 1) {
      encoder.copyBufferToBuffer(this.keysAlt, 0, this.keys, 0, this.count * 4);
      encoder.copyBufferToBuffer(this.valuesAlt, 0, this.values, 0, this.count * 4);
    }
    this.runs++;
  }

  /** Fallbacks run so far, over `runs` sorts. */
  async fallbacks(): Promise<number> {
    const read = this.device.createBuffer({ size: 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = this.device.createCommandEncoder();
    encoder.copyBufferToBuffer(this.counters, this.passes * 4, read, 0, 4);
    this.device.queue.submit([encoder.finish()]);
    await read.mapAsync(GPUMapMode.READ);
    const value = new Uint32Array(read.getMappedRange())[0];
    read.destroy();
    return value;
  }

  dispose() {
    for (const buffer of [this.hist, this.counters, this.status, this.keysAlt, this.valuesAlt, ...this.uniforms]) buffer.destroy();
  }
}
