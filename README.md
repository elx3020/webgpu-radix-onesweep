# webgpu-radix-onesweep

A portable OneSweep radix sort for WebGPU.

**[Watch it sort live](https://elx3020.github.io/webgpu-radix-onesweep/)** on your own GPU.

The sort follows OneSweep (Adinets & Merrill, 2022), a radix sort that moves every key only once per pass, with Decoupled Fallback (Smith, Levien & Owens), which keeps it from hanging on GPUs where WebGPU doesn't guarantee forward progress. It sorts u32 keys with u32 values, stably and in place, and records into your command encoder. It uses subgroups where the device has them and needs no optional WebGPU feature. The whole sort is one file, [`src/onesweep.ts`](src/onesweep.ts). It was written for the contact grids of a WebGPU cloth solver.

On an NVIDIA Blackwell in Chrome it sorts 4M u32 keys in 0.86 ms, 4.4x faster than webgpu-radix-sort. [benchmarks.md](benchmarks.md) has the results on that GPU and on an iPad, how they were measured, and what each optimization bought.

## How it works

A least-significant-digit (LSD) radix sort sorts by one digit at a time, lowest first. It works because every pass is stable: keys with the same digit keep their order. Here a digit is 8 bits, so a 32-bit key takes 4 passes and a 14-bit key 2.

A classic GPU radix sort reads every key twice per pass, once to count digits and once to scatter them. OneSweep counts the digits of every pass up front, in one read, and then moves the keys in a single sweep per pass:

1. **Histogram:** one read of the keys counts every digit of every pass.
2. **Scan:** one workgroup turns each pass's 256 counts into the global start of each digit.
3. **Sweep:** one dispatch per pass. Each workgroup takes a tile of keys and:
   - counts the tile's digits and publishes the counts at once, for the tiles after it;
   - ranks each key: how many keys before it in the tile share its digit;
   - looks back over the tiles before it, for how many keys of each digit they hold;
   - sorts the tile in workgroup memory, so that its writes are coalesced, and writes it out.

A key lands at its digit's global start, plus the keys with that digit in earlier tiles, plus its rank in its tile.

**Decoupled look-back.** Every tile publishes a status word per digit: first its own count, then the count of itself and every tile before it (the inclusive count). To learn how many keys of a digit came before it, a tile walks back, adding own counts until it reaches an inclusive count. Then it publishes its own inclusive count, so later tiles can stop there. Thread `t` walks back for digit `t` on its own, so all 256 digits look back at once, with no barriers.

**Ranking.** With subgroups of 32 lanes or more, each key takes 9 ballots (8 digit bits plus "past the end") to find the lanes holding the same digit, and one lane per digit adds the subgroup's count to a per-subgroup counter. Each subgroup takes its index from a counter, since WGSL doesn't say which invocations form a subgroup, and loads its keys as one contiguous run, which keeps the sort stable. Without subgroups, threads with the same digit find each other through per-digit bitmasks in workgroup memory.

**Tile size** grows with the input, from 256 keys up to 3072 keys above about 400k keys (2M without subgroups). Inputs of 512 keys or fewer are sorted by one workgroup in a single dispatch. The kernels zero their counters for the next sort themselves, so no buffer is cleared between sorts.

**Forward progress.** WebGPU doesn't promise that one workgroup keeps running while another waits on it, and a plain decoupled look-back can hang on Apple and ARM GPUs. Two things prevent that:
- **Tile ids in start order.** Each workgroup takes its tile id from an atomic counter when it starts, so it only waits on tiles that a running workgroup owns.
- **The fallback.** After a bounded number of fruitless looks at a tile (the spin limit), the waiting workgroup counts that tile's digits from its keys and publishes them itself. Nothing waits forever.

## Usage

```ts
import { OneSweep } from 'webgpu-radix-onesweep'; // src/onesweep.ts

const sort = new OneSweep(device, keysBuffer, valuesBuffer, count, { bits: 32, spinLimit: 64 });
const encoder = device.createCommandEncoder();
sort.encode(encoder); // sorts keysBuffer and valuesBuffer in place
device.queue.submit([encoder.finish()]);
```

- Both buffers need `STORAGE | COPY_DST` usage.
- Build one `OneSweep` per buffer pair and count: its kernels are generated for that count.
- `bits` sorts by the low bits only (14 bits takes 2 passes instead of 4).
- For the faster ranking, create the device with `requiredFeatures: ['subgroups']` when the adapter has it. `sort.subgroups` says whether it is used.
- `fallbacks()` reads how many times a workgroup counted a stalled tile itself, summed over every sort so far.

The package isn't on npm. Another project installs it from git, pinned to a commit, and compiles the TypeScript itself (Vite does):

```json
"webgpu-radix-onesweep": "github:elx3020/webgpu-radix-onesweep#<commit>"
```

It has no runtime dependencies; three.js and webgpu-radix-sort are only for the demo and the benchmark.

## Demo

The [demo](https://elx3020.github.io/webgpu-radix-onesweep/) draws the values as pixel columns, one per value and as tall as the value, and sorts them live with OneSweep, webgpu-radix-sort or three.js `CountingSort`. Every frame is drawn from the sort's own GPU buffers, mid-sort. Since a workgroup only waits on lower tiles, the demo can dispatch each pass a few tiles at a time, from outside, with no demo code in `src/onesweep.ts`. **Run all** plays each sort on the same values, then times it at full speed.

To run it locally: `npm install`, `npm run dev`, and open http://localhost:5175. The benchmark is at `/bench.html`; see [benchmarks.md](benchmarks.md#running-it).

## References

- Andy Adinets, Duane Merrill. *Onesweep: A Faster Least Significant Digit Radix Sort for GPUs.* 2022.
- Duane Merrill, Michael Garland. [Single-pass Parallel Prefix Scan with Decoupled Look-back](https://research.nvidia.com/publication/2016-03_single-pass-parallel-prefix-scan-decoupled-look-back). 2016.
- Thomas Smith, Raph Levien, John D. Owens. [Decoupled Fallback: A Portable Single-Pass GPU Scan](https://escholarship.org/uc/item/0bk9z4bt).
- Linh Ha, Jens Krüger, Cláudio Silva. [Fast 4-way parallel radix sorting on GPUs](https://www.sci.utah.edu/~csilva/papers/cgf.pdf). 2009.
- [Linebender wiki: GPU sorting](https://linebender.org/wiki/gpu/sorting/).

## License

[Apache-2.0](LICENSE)
