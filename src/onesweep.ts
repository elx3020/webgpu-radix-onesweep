/**
 * OneSweep radix sort (Adinets & Merrill 2022) for WebGPU, made portable with Decoupled Fallback
 * (Smith, Levien & Owens). Sorts u32 keys with u32 values in place, stably, 8 bits a pass, and
 * records into the caller's command encoder.
 *
 * - One read of the keys counts the digits of every pass; one workgroup scans those counts.
 * - One dispatch per pass. Each workgroup takes a tile from an atomic ticket, counts its digits and
 *   publishes them at once, ranks its keys, and looks back over earlier tiles for each digit's
 *   global offset. Each thread walks back for its own digit with plain loads; the workgroup meets
 *   only to vote, when a thread has spun past the spin limit, on which stalled tile to count itself
 *   (the fallback, which keeps GPUs without forward-progress guarantees from hanging). Then it sorts
 *   the tile in workgroup memory and writes it out coalesced.
 * - Ranking uses subgroup ballots where the device has subgroups of 32 lanes or more: nine ballots
 *   per key find the lanes holding the same digit (8 digit bits plus "past the end"), and one lane
 *   per digit adds the subgroup's count to a per-subgroup counter. Elsewhere it uses per-digit
 *   bitmasks in workgroup memory, a warp "match" emulation that needs only core WebGPU.
 * - The tile size grows with the key count (256 to 3072 keys), and at most 512 keys are sorted by
 *   one workgroup in one dispatch. No buffer is cleared: each sort leaves its state zeroed for the next.
 *
 * benchmarks.md has the measurements behind each of these choices.
 */

const WG = 256;
const PARAMS_BYTES = 32;
/** Above this many keys, a tile per workgroup; at or below, one workgroup sorts everything. */
const ONE_WORKGROUP_MAX = 2 * WG;

export interface Options {
  bits?: number;
  spinLimit?: number;
  /**
   * Keys per thread; a tile is 256 times this. 1-12 fit the 16 KB of workgroup memory WebGPU
   * guarantees. Default: chosen from the input size. Setting it also turns off the one-workgroup sort.
   */
  keysPerThread?: number;
}

// ponytail: thresholds from sweeps over 1-12 keys per thread on one NVIDIA GPU, for each ranking; re-sweep on phones.
// Subgroup ranking makes a key's ranking cheaper, so bigger tiles win sooner.
const keysPerThreadFor = (count: number, subgroups: boolean) => subgroups
  ? (count <= 8_192 ? 1 : count <= 32_768 ? 2 : count <= 98_304 ? 4 : count <= 393_216 ? 8 : 12)
  : (count <= 16_384 ? 1 : count <= 32_768 ? 2 : count <= 196_608 ? 4 : count <= 1 << 21 ? 8 : 12);

/** `body` once per key slot r of a thread, unrolled, so per-thread arrays are indexed by constants. */
type PerKey = (body: (r: string) => string) => string;
const perKey = (kpt: number): PerKey => (body) =>
  Array.from({ length: kpt }, (_, r) => `{ ${body(`${r}u`)} }`).join('\n  ');

const params = /* wgsl */ `
struct Params { count: u32, shift: u32, passIndex: u32, tiles: u32, spinLimit: u32, passes: u32, pad0: u32, pad1: u32 }
@group(0) @binding(0) var<uniform> params: Params;`;

/** Declarations the sweep and the one-workgroup sort share. */
const shared = (kpt: number) => /* wgsl */ `
const WG = ${WG}u;
const TILE = ${WG * kpt}u;
const KPT = ${kpt}u;
const NONE = 256u; // the digit of a slot past the end of the keys
fn firstLane(m: vec4<u32>) -> u32 {
  if (m.x != 0u) { return firstTrailingBit(m.x); }
  if (m.y != 0u) { return 32u + firstTrailingBit(m.y); }
  if (m.z != 0u) { return 64u + firstTrailingBit(m.z); }
  return 96u + firstTrailingBit(m.w);
}
// First 256 digits x 8 words of "which threads hold this digit", then the tile in sorted order.
var<workgroup> scratch: array<atomic<u32>, ${Math.max(WG * kpt, 2048)}>;
// The tile's digit counts. The sweep reuses them for the fallback's counts.
var<workgroup> counts: array<atomic<u32>, 256>;
// Keys of each digit ranked so far. The sweep reuses it for where each digit goes in the output.
var<workgroup> running: array<u32, 256>;
var<workgroup> digitStart: array<u32, 256>;`;

/** Counts the digits of the keys; thread t gets digit t's count as `own`. */
const countDigits = (each: PerKey) => /* wgsl */ `
  ${each((r) => `if (digits[${r}] != NONE) { atomicAdd(&counts[digits[${r}]], 1u); }`)}
  workgroupBarrier();
  let own = atomicLoad(&counts[t]);`;

/** Exclusive scan of `own` into digitStart. */
const scan = /* wgsl */ `
  digitStart[t] = own;
  workgroupBarrier();
  for (var offset = 1u; offset < 256u; offset <<= 1u) {
    var add = 0u;
    if (t >= offset) { add = digitStart[t - offset]; }
    workgroupBarrier();
    digitStart[t] += add;
    workgroupBarrier();
  }
  digitStart[t] -= own;`;

/**
 * Stable rank of every key within the tile, one round per key slot. Each thread sets its bit in its
 * digit's mask; the bits below its own count the earlier keys with that digit in this round.
 * ranks[r] ends as the key's position in the tile sorted by digit.
 */
const rankByMasks = (each: PerKey) => /* wgsl */ `
  let word = t >> 5u;
  let bit = 1u << (t & 31u);
  ${each((r) => `
    let d = digits[${r}];
    if (d != NONE) { atomicOr(&scratch[d * 8u + word], bit); }
    workgroupBarrier();
    var before = 0u;
    var total = 0u;
    if (d != NONE) {
      for (var w = 0u; w < 8u; w++) {
        let m = atomicLoad(&scratch[d * 8u + w]);
        total += countOneBits(m);
        if (w < word) { before += countOneBits(m); } else if (w == word) { before += countOneBits(m & (bit - 1u)); }
      }
      ranks[${r}] = digitStart[d] + running[d] + before;
    }
    workgroupBarrier();
    if (d != NONE) {
      atomicStore(&scratch[d * 8u + word], 0u); // every word with a bit set has a thread here to clear it
      if (before + 1u == total) { running[d] += total; } // the round's last key with this digit
    }
    workgroupBarrier();`)}`;

/**
 * The same ranking with subgroup ballots. Subgroup w counts its keys per digit in scratch[w * 256 + d]
 * (a lane per digit adds, so rounds need no barriers), then a scan over subgroups per digit turns
 * those counts into each subgroup's offset within the digit.
 */
const rankBySubgroup = (each: PerKey) => /* wgsl */ `
  var lanesBelow = vec4<u32>(0u);
  for (var c = 0u; c < 4u; c++) {
    if (lane >= c * 32u + 32u) { lanesBelow[c] = 0xFFFFFFFFu; } else if (lane > c * 32u) { lanesBelow[c] = (1u << (lane - c * 32u)) - 1u; }
  }
  ${each((r) => `
    let d = digits[${r}];
    var peers = subgroupBallot(true);
    for (var b = 0u; b < 9u; b++) {
      let one = ((d >> b) & 1u) == 1u;
      let vote = subgroupBallot(one);
      peers &= select(~vote, vote, one);
    }
    let below = peers & lanesBelow;
    let within = countOneBits(below.x) + countOneBits(below.y) + countOneBits(below.z) + countOneBits(below.w);
    var before = 0u;
    if (d != NONE && within == 0u) {
      before = atomicAdd(&scratch[warp * 256u + d], countOneBits(peers.x) + countOneBits(peers.y) + countOneBits(peers.z) + countOneBits(peers.w));
    }
    ranks[${r}] = subgroupShuffle(before, firstLane(peers)) + within;`)}
  workgroupBarrier();
  var sum = 0u;
  for (var w = 0u; w < WG / sg; w++) {
    let c = atomicLoad(&scratch[w * 256u + t]);
    atomicStore(&scratch[w * 256u + t], sum);
    sum += c;
  }
  workgroupBarrier();
  ${each((r) => `if (digits[${r}] != NONE) { ranks[${r}] += digitStart[digits[${r}]] + atomicLoad(&scratch[warp * 256u + digits[${r}]]); }`)}
  workgroupBarrier();`;

const rank = (each: PerKey, sg: boolean) => (sg ? rankBySubgroup(each) : rankByMasks(each));
/** WGSL to enable subgroups, the builtins main needs for them, and where key slot r of a thread is in the tile. */
const enable = (sg: boolean) => (sg ? 'enable subgroups;\nvar<workgroup> warpTicket: atomic<u32>;\n' : '');
const lanes = (sg: boolean) => (sg ? ', @builtin(subgroup_size) sg: u32, @builtin(subgroup_invocation_id) lane: u32' : '');
// Each subgroup takes its index from a ticket, because WGSL doesn't say which invocations form a
// subgroup. Its keys are then one contiguous run of the tile, in the order its index gives.
// ponytail: assumes full subgroups (256 / sg of them), which holds when sg divides 256, as every power of two up to 128 does.
const warpBase = (sg: boolean) => (sg ? `var ticketed = 0u;
  if (subgroupElect()) { ticketed = atomicAdd(&warpTicket, 1u); }
  let warp = subgroupBroadcastFirst(ticketed);
  let warpBase = warp * sg * KPT;
  ` : '');
const at = (sg: boolean) => (r: string) => (sg ? `(warpBase + ${r} * sg + lane)` : `(${r} * WG + t)`);

const perThread = (kpt: number) => /* wgsl */ `
  var keys: array<u32, ${kpt}>;
  var vals: array<u32, ${kpt}>;
  var digits: array<u32, ${kpt}>;
  var ranks: array<u32, ${kpt}>;`;

/** Counts the digits of every pass in one read of the keys, and zeroes this tile's status words. */
const histogramShader = (kpt: number, passes: number, each: PerKey) => params + /* wgsl */ `
const WG = ${WG}u;
const TILE = ${WG * kpt}u;
@group(0) @binding(1) var<storage, read> keysIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> status: array<atomic<u32>>;
var<workgroup> counts: array<atomic<u32>, ${passes * 256}>;

@compute @workgroup_size(${WG})
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) t: u32) {
  let base = group.x * TILE;
  ${each((r) => `
    let i = base + ${r} * WG + t;
    if (i < params.count) {
      let key = keysIn[i];
      for (var p = 0u; p < ${passes}u; p++) { atomicAdd(&counts[p * 256u + ((key >> (8u * p)) & 255u)], 1u); }
    }`)}
  for (var p = 0u; p < ${passes}u; p++) { atomicStore(&status[(p * params.tiles + group.x) * 256u + t], 0u); }
  workgroupBarrier();
  for (var p = 0u; p < ${passes}u; p++) {
    let c = atomicLoad(&counts[p * 256u + t]);
    if (c != 0u) { atomicAdd(&hist[p * 256u + t], c); }
  }
}`;

/** One workgroup: each pass's 256 digit counts become exclusive global starts. Zeroes the counts and tickets. */
const scanShader = (passes: number) => /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> hist: array<u32>;
@group(0) @binding(1) var<storage, read_write> offsets: array<u32>;
@group(0) @binding(2) var<storage, read_write> counters: array<u32>;
var<workgroup> sums: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) t: u32) {
  if (t < ${passes}u) { counters[t] = 0u; }
  for (var p = 0u; p < ${passes}u; p++) {
    let own = hist[p * 256u + t];
    hist[p * 256u + t] = 0u;
    sums[t] = own;
    workgroupBarrier();
    for (var offset = 1u; offset < 256u; offset <<= 1u) {
      var add = 0u;
      if (t >= offset) { add = sums[t - offset]; }
      workgroupBarrier();
      sums[t] += add;
      workgroupBarrier();
    }
    offsets[p * 256u + t] = sums[t] - own;
    workgroupBarrier();
  }
}`;

/** One digit pass. Thread t owns digit t in the look-back. */
const sweepShader = (kpt: number, each: PerKey, sg: boolean) => enable(sg) + params + shared(kpt) + /* wgsl */ `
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

const AGGREGATE = 0x40000000u; // the tile's own count is known
const INCLUSIVE = 0x80000000u; // the count of this and every earlier tile is known
const FLAGS = 0xC0000000u;
const VALUE = 0x3FFFFFFFu;

var<workgroup> ticket: u32;
// The look-back's vote: the highest j among threads stuck on tile j - 1 (0: nobody is stuck).
var<workgroup> stuckOn: atomic<u32>;
var<workgroup> stuckSeen: u32;

fn digitOf(key: u32) -> u32 { return (key >> params.shift) & 255u; }
fn slot(tile: u32, digit: u32) -> u32 { return (params.passIndex * params.tiles + tile) * 256u + digit; }

@compute @workgroup_size(${WG})
fn main(@builtin(local_invocation_index) t: u32${lanes(sg)}) {
  ${warpBase(sg)}if (t == 0u) { ticket = atomicAdd(&counters[params.passIndex], 1u); }
  let tile = workgroupUniformLoad(&ticket);
  let base = tile * TILE;

  // Key r of thread t is element base + r * WG + t: reads are coalesced, and (r, t) order is input order.
  ${perThread(kpt)}
  ${each((r) => `
    let i = base + ${at(sg)(r)};
    digits[${r}] = NONE;
    if (i < params.count) { keys[${r}] = keysIn[i]; vals[${r}] = valuesIn[i]; digits[${r}] = digitOf(keys[${r}]); }`)}
  ${countDigits(each)}
  atomicMax(&status[slot(tile, t)], select(AGGREGATE, INCLUSIVE, tile == 0u) | own);
  ${scan}
  ${rank(each, sg)}

  // Decoupled look-back with fallback. Each thread walks back over tiles j - 1, j - 2, ... for its
  // own digit, alone and without barriers, until it reaches an inclusive count or spins on an
  // unpublished tile past the spin limit. Then the workgroup votes on the highest stalled tile,
  // counts that tile's digits from its keys, and publishes them. atomicMax never lowers a flag, and
  // every party computes the same counts for a tile.
  var prefix = 0u;
  var done = tile == 0u;
  var j = tile;
  loop {
    var spins = 0u;
    while (!done && spins <= params.spinLimit) {
      let s = atomicLoad(&status[slot(j - 1u, t)]);
      if ((s & FLAGS) == 0u) {
        spins += 1u;
        continue;
      }
      prefix += s & VALUE;
      done = (s & FLAGS) == INCLUSIVE;
      j -= 1u;
      spins = 0u;
    }
    if (!done) { atomicMax(&stuckOn, j); }
    workgroupBarrier();
    if (t == 0u) { stuckSeen = atomicExchange(&stuckOn, 0u); }
    let k = workgroupUniformLoad(&stuckSeen);
    if (k == 0u) { break; }

    atomicStore(&counts[t], 0u);
    workgroupBarrier();
    let other = (k - 1u) * TILE;
    ${each((r) => `
      let i = other + ${r} * WG + t;
      if (i < params.count) { atomicAdd(&counts[digitOf(keysIn[i])], 1u); }`)}
    workgroupBarrier();
    let mine = select(AGGREGATE, INCLUSIVE, k == 1u) | atomicLoad(&counts[t]);
    let now = max(atomicMax(&status[slot(k - 1u, t)], mine), mine);
    if (!done && j == k) {
      prefix += now & VALUE;
      done = (now & FLAGS) == INCLUSIVE;
      j -= 1u;
    }
    if (t == 0u) { atomicAdd(&counters[params.passes], 1u); }
  }
  if (tile != 0u) { atomicMax(&status[slot(tile, t)], INCLUSIVE | (prefix + own)); }
  // Tile position p of digit d goes to running[d] + p (wrapping arithmetic: the sum is in range).
  running[t] = offsets[params.passIndex * 256u + t] + prefix - digitStart[t];
  workgroupBarrier();

  // Sort the tile in workgroup memory first, so that neighbouring threads write neighbouring addresses.
  ${each((r) => `if (digits[${r}] != NONE) { atomicStore(&scratch[ranks[${r}]], keys[${r}]); }`)}
  workgroupBarrier();
  let valid = min(TILE, params.count - base);
  var dst: array<u32, ${kpt}>;
  ${each((r) => `
    let p = ${r} * WG + t;
    if (p < valid) {
      let key = atomicLoad(&scratch[p]);
      dst[${r}] = running[digitOf(key)] + p;
      keysOut[dst[${r}]] = key;
    }`)}
  workgroupBarrier();
  ${each((r) => `if (digits[${r}] != NONE) { atomicStore(&scratch[ranks[${r}]], vals[${r}]); }`)}
  workgroupBarrier();
  ${each((r) => `
    let p = ${r} * WG + t;
    if (p < valid) { valuesOut[dst[${r}]] = atomicLoad(&scratch[p]); }`)}
}`;

/** The whole sort in one workgroup, for inputs that fit in one tile: keys and values never leave the workgroup between passes. */
const tinyShader = (kpt: number, count: number, passes: number, each: PerKey, sg: boolean) => enable(sg) + shared(kpt) + /* wgsl */ `
@group(0) @binding(0) var<storage, read_write> keyData: array<u32>;
@group(0) @binding(1) var<storage, read_write> valueData: array<u32>;

@compute @workgroup_size(${WG})
fn main(@builtin(local_invocation_index) t: u32${lanes(sg)}) {
  ${warpBase(sg)}${perThread(kpt)}
  ${each((r) => `
    let i = ${at(sg)(r)};
    if (i < ${count}u) { keys[${r}] = keyData[i]; vals[${r}] = valueData[i]; }`)}
  for (var digitPass = 0u; digitPass < ${passes}u; digitPass++) {
    ${each((r) => `digits[${r}] = select(NONE, (keys[${r}] >> (8u * digitPass)) & 255u, ${at(sg)(r)} < ${count}u);`)}
    ${countDigits(each)}
    atomicStore(&counts[t], 0u); // for the next pass; nobody else reads slot t now
    ${scan}
    ${rank(each, sg)}
    running[t] = 0u;
    // Into sorted order, through workgroup memory: (r, t) order stays input order for the next pass.
    ${each((r) => `if (digits[${r}] != NONE) { atomicStore(&scratch[ranks[${r}]], keys[${r}]); }`)}
    workgroupBarrier();
    ${each((r) => `if (${at(sg)(r)} < ${count}u) { keys[${r}] = atomicLoad(&scratch[${at(sg)(r)}]); }`)}
    workgroupBarrier();
    ${each((r) => `if (digits[${r}] != NONE) { atomicStore(&scratch[ranks[${r}]], vals[${r}]); }`)}
    workgroupBarrier();
    ${each((r) => `if (${at(sg)(r)} < ${count}u) { vals[${r}] = atomicLoad(&scratch[${at(sg)(r)}]); }`)}
    workgroupBarrier();
    for (var w = t; w < 2048u; w += WG) { atomicStore(&scratch[w], 0u); } // the ranking masks start empty
  }
  ${each((r) => `
    let i = ${at(sg)(r)};
    if (i < ${count}u) { keyData[i] = keys[${r}]; valueData[i] = vals[${r}]; }`)}
}`;

export class OneSweep {
  readonly passes: number;
  readonly tiles: number;
  readonly keysPerThread: number;
  /** Ranks with subgroup ballots (the device has subgroups of 32 lanes or more). */
  readonly subgroups: boolean;
  /** Sorts encoded so far; the fallback count is over all of them. */
  runs = 0;
  private buffers: GPUBuffer[] = [];
  private counters?: GPUBuffer;
  private keysAlt?: GPUBuffer;
  private valuesAlt?: GPUBuffer;
  private uniforms: GPUBuffer[] = [];
  private steps: { pipeline: GPUComputePipeline; group: GPUBindGroup; groups: number }[] = [];

  /** Sorts `keys` and `values` (u32 each, `count` of them) in place by the low `bits` bits of the keys. */
  constructor(private device: GPUDevice, private keys: GPUBuffer, private values: GPUBuffer, private count: number,
              { bits = 32, spinLimit = 64, keysPerThread }: Options = {}) {
    this.passes = Math.ceil(bits / 8);
    const info = (device as GPUDevice & { adapterInfo?: { subgroupMinSize?: number } }).adapterInfo;
    // At least 32 lanes, so the per-subgroup digit counters (256 / lanes x 256) fit in the 2048-word mask area.
    this.subgroups = device.features.has('subgroups') && (info?.subgroupMinSize ?? 0) >= 32;
    const pipeline = (code: string) => device.createComputePipeline({
      layout: 'auto', compute: { module: device.createShaderModule({ code }), entryPoint: 'main' },
    });
    const group = (target: GPUComputePipeline, buffers: GPUBuffer[]) => device.createBindGroup({
      layout: target.getBindGroupLayout(0),
      entries: buffers.map((resource, binding) => ({ binding, resource })),
    });

    if (keysPerThread === undefined && count <= ONE_WORKGROUP_MAX) {
      this.keysPerThread = Math.max(1, Math.ceil(count / WG));
      this.tiles = 1;
      const sort = pipeline(tinyShader(this.keysPerThread, count, this.passes, perKey(this.keysPerThread), this.subgroups));
      this.steps = [{ pipeline: sort, group: group(sort, [keys, values]), groups: 1 }];
      return;
    }

    this.keysPerThread = keysPerThread ?? keysPerThreadFor(count, this.subgroups);
    this.tiles = Math.ceil(count / (WG * this.keysPerThread));
    if (this.tiles > device.limits.maxComputeWorkgroupsPerDimension) throw new Error('OneSweep: too many tiles for one dispatch row; use more keys per thread');

    const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
    const buffer = (size: number, usage = storage) => {
      const created = device.createBuffer({ size: Math.max(16, size), usage });
      this.buffers.push(created);
      return created;
    };
    this.keysAlt = buffer(count * 4);
    this.valuesAlt = buffer(count * 4);
    const hist = buffer(this.passes * 256 * 4);
    const offsets = buffer(this.passes * 256 * 4);
    this.counters = buffer((this.passes + 1) * 4);
    const status = buffer(this.passes * this.tiles * 256 * 4);
    this.uniforms = Array.from({ length: this.passes }, () =>
      buffer(PARAMS_BYTES, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST));
    this.setSpinLimit(spinLimit);

    const each = perKey(this.keysPerThread);
    const histogram = pipeline(histogramShader(this.keysPerThread, this.passes, each));
    const scanning = pipeline(scanShader(this.passes));
    const sweep = pipeline(sweepShader(this.keysPerThread, each, this.subgroups));
    this.steps = [
      { pipeline: histogram, group: group(histogram, [this.uniforms[0], keys, hist, status]), groups: this.tiles },
      { pipeline: scanning, group: group(scanning, [hist, offsets, this.counters]), groups: 1 },
      ...this.uniforms.map((uniform, p) => {
        const [keysIn, valuesIn, keysOut, valuesOut] = p % 2 === 0
          ? [keys, values, this.keysAlt!, this.valuesAlt!]
          : [this.keysAlt!, this.valuesAlt!, keys, values];
        return { pipeline: sweep, group: group(sweep, [uniform, keysIn, valuesIn, keysOut, valuesOut, offsets, status, this.counters!]), groups: this.tiles };
      }),
    ];
  }

  /** Look-back rounds a workgroup waits on a tile before counting it itself (0: at once). */
  setSpinLimit(spinLimit: number) {
    for (let p = 0; p < this.uniforms.length; p++) {
      this.device.queue.writeBuffer(this.uniforms[p], 0,
        new Uint32Array([this.count, 8 * p, p, this.tiles, spinLimit, this.passes, 0, 0]));
    }
  }

  encode(encoder: GPUCommandEncoder) {
    const pass = encoder.beginComputePass();
    for (const step of this.steps) {
      pass.setPipeline(step.pipeline);
      pass.setBindGroup(0, step.group);
      pass.dispatchWorkgroups(step.groups);
    }
    pass.end();
    if (this.keysAlt && this.passes % 2 === 1) {
      encoder.copyBufferToBuffer(this.keysAlt, 0, this.keys, 0, this.count * 4);
      encoder.copyBufferToBuffer(this.valuesAlt!, 0, this.values, 0, this.count * 4);
    }
    this.runs++;
  }

  /** Fallbacks run so far, over `runs` sorts (always 0 for the one-workgroup sort). */
  async fallbacks(): Promise<number> {
    if (!this.counters) return 0;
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
    for (const buffer of this.buffers) buffer.destroy();
  }
}
