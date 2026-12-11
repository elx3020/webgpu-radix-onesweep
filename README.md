# webgpu-radix-onesweep

A portable OneSweep radix sort for WebGPU, and a benchmark that compares it with other WebGPU sorts.

The sort is LSD radix sort following OneSweep (Adinets & Merrill, 2022), with Decoupled Fallback (Smith, Levien & Owens) so it does not depend on forward-progress guarantees that WebGPU doesn't give. It sorts u32 keys with u32 values, is stable, and uses no optional WebGPU features. It is being developed here first and will later be used in a cloth solver for contact grids.

There are two versions. `src/onesweep-v2.ts` is the current one. `src/onesweep-v1.ts` is kept unchanged as the baseline that v2 is measured against.

## How it works

The sort takes 8 bits per pass, so 4 passes for a 32-bit key and 2 for a 16-bit one:

1. **Histogram:** one read of the keys counts every digit of every pass.
2. **Scan:** one workgroup turns those counts into global digit starts.
3. **Sweep:** one dispatch per digit. Each workgroup takes a tile of keys:
   - it counts the tile's digits and publishes the counts for the tiles after it;
   - it ranks the tile's keys stably in workgroup memory;
   - it finds where its keys go with a decoupled look-back over the tiles before it;
   - it scatters them, first sorting the tile locally so that writes are coalesced.

In v2 the tile size depends on the input: 256 keys up to 16k keys, growing to 3072 keys above 2M. Inputs of 512 keys or fewer are sorted by one workgroup in a single dispatch. The kernels zero the counters for the next sort themselves, so no buffer clears are needed.

WebGPU doesn't promise that one workgroup keeps running while another waits on it, and a plain decoupled look-back can hang on Apple and ARM GPUs. Two things prevent that here:

- **Tile ids in start order.** Each workgroup takes its tile id from an atomic counter when it starts, so it only waits on tiles that a running workgroup owns.
- **The fallback.** After a bounded number of fruitless looks at a tile (the spin limit), the waiting workgroup counts that tile's digits from its keys and publishes them itself. Nothing waits forever.

Subgroups are an optional WebGPU feature, so they aren't used. Threads with the same digit find each other through per-digit bitmasks in workgroup memory instead.

```ts
import { OneSweep } from './src/onesweep-v2.ts';

const sort = new OneSweep(device, keysBuffer, valuesBuffer, count, { bits: 32, spinLimit: 64 });
const encoder = device.createCommandEncoder();
sort.encode(encoder); // sorts keysBuffer and valuesBuffer in place
device.queue.submit([encoder.finish()]);
```

Both buffers need `STORAGE | COPY_DST` usage. Build one `OneSweep` per buffer pair and count. Its kernels are generated for that count.

## Benchmark

The page sorts the same keys with each method on one WebGPU device, reads every result back, and checks that it is sorted, a permutation of the input, and stable.

| Method | Notes |
|---|---|
| three.js `CountingSort` (0.187) | One counting pass; keys of 16 bits or fewer only |
| [webgpu-radix-sort](https://github.com/kishimisu/WebGPU-Radix-Sort) (1.0.7) | 4-way radix sort, 2 bits a pass (Ha, Krüger & Silva 2009) |
| OneSweep v1, v2 | This repo, at the page's spin limit |
| OneSweep v1, v2, fallback at once | Spin limit 0: a workgroup falls back on the first look that finds a tile unpublished |

Keys are 14-bit "grid" keys (contact-grid cell hashes) and full u32 keys, from 256 to 4M of them.

### Running it

```sh
npm install
npm run dev        # http://localhost:5175
npm run dev:phone  # https on the LAN, for WebGPU on a phone
```

Open the page in a browser with WebGPU and press **Run**, or open `/?run` to start at once. Untick a sort to leave it out. **GPU time** picks how the GPU column is measured: timestamps (the default), the wall clock of one submit (no timestamps needed, but it includes the browser's cost of processing the commands, which inflates sorts with many dispatches), or off. The results come out as a Markdown table, followed by every error and warning the page saw: console errors and warnings, GPU errors, and device loss. A step that takes over 30 s, or a lost device, stops the run and says where it stopped. Each cell shows wall ms (median, one submit per sort, including a reset copy of the input) / GPU ms, then the check. GPU ms comes from timestamps around a batch of 100 sorts in one command buffer, minus 100 reset copies, so Chrome's coarse timestamps don't matter. Wall ms is mostly submit overhead (about 0.15–0.2 ms) for anything under 1M keys.

### Results

These are GPU ms per sort, for the sort alone, on an NVIDIA Blackwell GPU in Chrome 158 (2026-12-11). Every result was checked, and both OneSweep versions were stable.

| Keys | n | three `CountingSort` | webgpu-radix-sort | OneSweep v1 | OneSweep v2 |
|---|---|---|---|---|---|
| 14-bit grid | 256 | 1.426 | 0.034 | 0.014 | **0.003** |
| 14-bit grid | 2k | 1.421 | 0.035 | 0.041 | **0.015** |
| 14-bit grid | 16k | 1.432 | 0.035 | 0.046 | **0.025** |
| 14-bit grid | 131k | 1.419 | 0.098 | 0.056 | **0.050** |
| 14-bit grid | 1M | 1.469 | 0.427 | 0.249 | **0.234** |
| 14-bit grid | 4M | 1.613 | 1.832 | 0.887 | **0.828** |
| u32 | 256 | n/a | 0.070 | 0.027 | **0.013** |
| u32 | 2k | n/a | 0.071 | 0.084 | **0.028** |
| u32 | 16k | n/a | 0.070 | 0.093 | **0.047** |
| u32 | 131k | n/a | 0.197 | 0.113 | **0.102** |
| u32 | 1M | n/a | 0.856 | 0.517 | **0.492** |
| u32 | 4M | n/a | 3.674 | 1.847 | **1.719** |

v2 is now the fastest at every size: from 1.4x faster than webgpu-radix-sort (16k grid keys) to over 5x (256 keys).

- **Tile size by input size** made most of the difference below about 200k keys. v1's 2048-key tiles left only 1–8 workgroups busy at 2k–16k keys; 256-key tiles keep 8–64 busy. A sweep over 1–16 keys per thread on this GPU set the thresholds. 16 keys per thread never won, so v2 stays within the 16 KB of workgroup memory WebGPU guarantees.
- **One workgroup for the whole sort** wins only up to 512 keys, where it is up to 3x faster. Above that, one workgroup running every ranking round in series loses to many small tiles.
- **No buffer clears** gave about 5% at 1M–4M keys.
- **Publishing a tile's counts before ranking** made no measurable difference to speed here. With a spin limit of 0, though, v1 fell back about 170 times per pass at 1M keys and v2 not once: tiles now almost never find a predecessor unpublished. That should matter on GPUs that schedule workgroups less fairly. It also means the fallback-at-once column no longer exercises the fallback on NVIDIA. It was tested separately, by disabling the early publish, which forced up to 52,741 fallbacks per sort, all with correct results.
- **Unrolling the per-key loops** in the generated WGSL didn't change the sweep, because the compiler already unrolls it. It made the one-workgroup sort about 8% faster.

Per byte moved, OneSweep is still several times slower than a plain copy, so large inputs have room left. None of this has been measured on the Pixel 8 or iPad M2 yet, where the tile thresholds may differ and the fallback should actually run.

## Next

- Let each thread look back for its own digit, instead of the whole workgroup moving in lockstep.
- Rank with subgroup ballots where `subgroups` is available, and keep the current path as the fallback. Ranking appears to dominate: one workgroup takes about 17 µs per pass to rank and shuffle 2048 keys.
- Measure on Apple and ARM GPUs, and re-sweep the tile size there.

## References

- Andy Adinets, Duane Merrill. *Onesweep: A Faster Least Significant Digit Radix Sort for GPUs.* 2022.
- Duane Merrill, Michael Garland. [Single-pass Parallel Prefix Scan with Decoupled Look-back](https://research.nvidia.com/publication/2016-03_single-pass-parallel-prefix-scan-decoupled-look-back). 2016.
- Thomas Smith, Raph Levien, John D. Owens. [Decoupled Fallback: A Portable Single-Pass GPU Scan](https://escholarship.org/uc/item/0bk9z4bt).
- Linh Ha, Jens Krüger, Cláudio Silva. [Fast 4-way parallel radix sorting on GPUs](https://www.sci.utah.edu/~csilva/papers/cgf.pdf). 2009.
- [Linebender wiki: GPU sorting](https://linebender.org/wiki/gpu/sorting/).

## License

[Apache-2.0](LICENSE)
