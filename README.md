# webgpu-radix-onesweep

A portable OneSweep radix sort for WebGPU, and a benchmark that compares it with other WebGPU sorts.

The sort is LSD radix sort following OneSweep (Adinets & Merrill, 2022), with Decoupled Fallback (Smith, Levien & Owens) so it does not depend on forward-progress guarantees that WebGPU doesn't give. It sorts u32 keys with u32 values, is stable, and uses no optional WebGPU features. It is being developed here first and will later be used in a cloth solver for contact grids.

## How it works

`src/onesweep.ts` sorts 8 bits per pass, so 4 passes for a 32-bit key and 2 for a 16-bit one:

1. **Histogram:** one read of the keys counts every digit of every pass.
2. **Scan:** one workgroup turns those counts into global digit starts.
3. **Sweep:** one dispatch per digit. Each workgroup takes a 2048-key tile:
   - it ranks the tile's keys stably in workgroup memory;
   - it finds where its keys go with a decoupled look-back over the tiles before it;
   - it scatters them, first sorting the tile locally so that writes are coalesced.

WebGPU doesn't promise that one workgroup keeps running while another waits on it, and a plain decoupled look-back can hang on Apple and ARM GPUs. Two things prevent that here:

- **Tile ids in start order.** Each workgroup takes its tile id from an atomic counter when it starts, so it only waits on tiles that a running workgroup owns.
- **The fallback.** After a bounded number of fruitless looks at a tile (the spin limit), the waiting workgroup counts that tile's digits from its keys and publishes them itself. Nothing waits forever.

Subgroups are an optional WebGPU feature, so they aren't used. Threads with the same digit find each other through per-digit bitmasks in workgroup memory instead.

```ts
import { OneSweep } from './src/onesweep.ts';

const sort = new OneSweep(device, keysBuffer, valuesBuffer, count, { bits: 32, spinLimit: 64 });
const encoder = device.createCommandEncoder();
sort.encode(encoder); // sorts keysBuffer and valuesBuffer in place
device.queue.submit([encoder.finish()]);
```

Both buffers need `STORAGE | COPY_DST` usage. The sort handles at most 2^26 keys.

## Benchmark

The page sorts the same keys with each method on one WebGPU device, reads every result back, and checks that it is sorted, a permutation of the input, and stable.

| Method | Notes |
|---|---|
| three.js `CountingSort` (0.187) | One counting pass; keys of 16 bits or fewer only |
| [webgpu-radix-sort](https://github.com/kishimisu/WebGPU-Radix-Sort) (1.0.7) | 4-way radix sort, 2 bits a pass (Ha, Krüger & Silva 2009) |
| OneSweep | This repo, at the page's spin limit |
| OneSweep, fallback at once | Spin limit 0, which forces the fallback path |

Keys are 14-bit "grid" keys (contact-grid cell hashes) and full u32 keys, from 2k to 4M of them.

### Running it

```sh
npm install
npm run dev        # http://localhost:5175
npm run dev:phone  # https on the LAN, for WebGPU on a phone
```

Open the page in a browser with WebGPU and press **Run**, or open `/?run` to start at once. The results come out as a Markdown table. Each cell shows wall ms (median, one submit per sort, including a reset copy of the input) / GPU ms (the mean of 50 sorts in one command buffer, from timestamps), then the check. In Chrome, turn on `chrome://flags/#enable-webgpu-developer-features` for timestamps finer than 100 µs.

### First results

These are GPU ms per sort, for the sort alone, on an NVIDIA Blackwell GPU in Chrome 158. All results were checked, and OneSweep was stable.

| Keys | n | three `CountingSort` | webgpu-radix-sort | OneSweep |
|---|---|---|---|---|
| 14-bit grid | 2k | 1.43 | **0.034** | 0.039 |
| 14-bit grid | 16k | 1.44 | **0.037** | 0.046 |
| 14-bit grid | 131k | 1.44 | 0.138 | **0.060** |
| 14-bit grid | 1M | 1.50 | 0.436 | **0.246** |
| 14-bit grid | 4M | 1.64 | 1.851 | **0.886** |
| u32 | 2k | n/a | **0.069** | 0.087 |
| u32 | 16k | n/a | **0.069** | 0.094 |
| u32 | 131k | n/a | 0.206 | **0.115** |
| u32 | 1M | n/a | 0.904 | **0.535** |
| u32 | 4M | n/a | 3.650 | **1.844** |

OneSweep is about 2x faster than webgpu-radix-sort from 131k keys up. It makes 4 passes instead of 16 and about 6 dispatches instead of 48–80. Per byte it is still about 3x slower, which leaves a lot of room. Below about 16k keys it is slightly slower, because 2048-key tiles leave only a few workgroups busy. No fallback ran on NVIDIA at a spin limit of 64. The devices where the fallback should matter, a Pixel 8 and an iPad M2, haven't been measured yet.

## Next

The next ideas to try, in expected order of payoff. None has been measured yet.

- Publish each tile's digit counts before ranking, so later tiles stall less.
- Let each thread look back for its own digit, instead of the whole workgroup moving in lockstep.
- Rank with subgroup ballots where `subgroups` is available, and keep the current path as the fallback.
- Choose the tile size from the input size, and sort in one dispatch when the input fits in one tile.
- Measure on Apple and ARM GPUs, where the fallback actually runs.

## References

- Andy Adinets, Duane Merrill. *Onesweep: A Faster Least Significant Digit Radix Sort for GPUs.* 2022.
- Duane Merrill, Michael Garland. [Single-pass Parallel Prefix Scan with Decoupled Look-back](https://research.nvidia.com/publication/2016-03_single-pass-parallel-prefix-scan-decoupled-look-back). 2016.
- Thomas Smith, Raph Levien, John D. Owens. [Decoupled Fallback: A Portable Single-Pass GPU Scan](https://escholarship.org/uc/item/0bk9z4bt).
- Linh Ha, Jens Krüger, Cláudio Silva. [Fast 4-way parallel radix sorting on GPUs](https://www.sci.utah.edu/~csilva/papers/cgf.pdf). 2009.
- [Linebender wiki: GPU sorting](https://linebender.org/wiki/gpu/sorting/).

## License

[Apache-2.0](LICENSE)
