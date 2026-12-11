# webgpu-radix-onesweep

A portable OneSweep radix sort for WebGPU, and a benchmark that compares it with other WebGPU sorts.

The sort is LSD radix sort following OneSweep (Adinets & Merrill, 2022), with Decoupled Fallback (Smith, Levien & Owens) so it does not depend on forward-progress guarantees that WebGPU doesn't give. It sorts u32 keys with u32 values, is stable, and uses no optional WebGPU features. It is being developed here first and will later be used in a cloth solver for contact grids.

There are three versions, each kept unchanged once the next one exists so it can be measured against: `src/onesweep-v1.ts`, `src/onesweep-v2.ts`, and the current `src/onesweep-v3.ts`. v3 ranks keys with subgroup operations when the device has them, and falls back to workgroup-memory bitmasks when it doesn't.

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

Subgroups are an optional WebGPU feature. v3 ranks with subgroup ballots when the device has subgroups of 32 lanes or more; otherwise, as in v1 and v2, threads with the same digit find each other through per-digit bitmasks in workgroup memory.

```ts
import { OneSweep } from 'webgpu-radix-onesweep'; // src/index.ts: the current version, v3

const sort = new OneSweep(device, keysBuffer, valuesBuffer, count, { bits: 32, spinLimit: 64 });
const encoder = device.createCommandEncoder();
sort.encode(encoder); // sorts keysBuffer and valuesBuffer in place
device.queue.submit([encoder.finish()]);
```

Both buffers need `STORAGE | COPY_DST` usage. Build one `OneSweep` per buffer pair and count. Its kernels are generated for that count.

The package isn't on npm. Another project installs it from git, pinned to a commit, and compiles the TypeScript itself (Vite does):

```json
"webgpu-radix-onesweep": "github:elx3020/webgpu-radix-onesweep#<commit>"
```

It has no runtime dependencies; three.js and webgpu-radix-sort are only for the benchmark.

## Benchmark

The page sorts the same keys with each method on one WebGPU device, reads every result back, and checks that it is sorted, a permutation of the input, and stable.

| Method | Notes |
|---|---|
| three.js `CountingSort` (0.187) | One counting pass; keys of 16 bits or fewer only |
| [webgpu-radix-sort](https://github.com/kishimisu/WebGPU-Radix-Sort) (1.0.7) | 4-way radix sort, 2 bits a pass (Ha, Krüger & Silva 2009) |
| OneSweep v1, v2, v3 | This repo, at the page's spin limit |
| OneSweep v1, v2, v3, fallback at once | Spin limit 0: a workgroup falls back on the first look that finds a tile unpublished |

Keys are 14-bit "grid" keys (contact-grid cell hashes) and full u32 keys, from 256 to 4M of them.

### Running it

```sh
npm install
npm run dev        # http://localhost:5175
npm run dev:phone  # https on the LAN, for WebGPU on a phone
```

Open the page in a browser with WebGPU and press **Run**, or open `/?run` to start at once. Untick a sort to leave it out.

**GPU time** picks how the GPU column is measured. Each option times a batch of 100 sorts in one command buffer, minus 100 reset copies:
- **timestamps** (default): timestamp markers around each batch. Coarse browser timestamps divide out over the batch. This loses the device on the iPad (see [Known issue](#known-issue-gpu-timestamps-lose-the-device-on-the-ipad)).
- **timestamps on a dispatch (WebKit test)**: the same markers, but each one runs one tiny dispatch and writes timestamps at its beginning and end, as three does. On NVIDIA it agrees with plain timestamps within the noise (4M u32 keys: 0.879 against 0.883 ms). Not yet run on the iPad.
- **wall clock of one submit**: from submitting the batch until the queue is done. It needs no timestamps, but it includes the browser's work processing the commands, which inflates sorts with many dispatches.
- **off**.

The output is Markdown: one table per key kind, then every error and warning the page saw (console errors and warnings, GPU errors, device loss). Each cell shows wall ms (median, one submit per sort, including a reset copy of the input) / GPU ms, then the check. A step that takes over 30 s, or a lost device, stops the run and names the step.

## Summary

Two devices so far, an NVIDIA Blackwell (Chrome 158, Windows) and an iPad (Chrome 158 for iOS, which is WebKit on Metal). Every sort on both was checked.

| | NVIDIA Blackwell | iPad |
|---|---|---|
| Fastest OneSweep | v3, at every size from 2k keys up | v2 at 1M keys; v2 and v3 within a few percent elsewhere; v1 at 16k |
| 4M u32 keys, best OneSweep | 0.90 ms (v3) | 14.1 ms (v3) |
| against webgpu-radix-sort | 4.4x faster | not measured (its timestamps run lost the device) |
| 4M grid keys, three `CountingSort` against best OneSweep | OneSweep 3.4x faster | CountingSort 2x faster |
| Subgroups | yes: v3 ranks with ballots | no: v3 falls back to v2's ranking |
| Fallbacks at the default spin limit | none (v1, v2, v3) | v1 up to ~10 per pass; v2 and v3 none |

What the work so far has shown:
1. **Ranking is the main cost.** Subgroup ballots halved OneSweep's time on NVIDIA. The iPad's WebGPU has no subgroups, so it stays on bitmask ranking, and v3 gains little there.
2. **The tile size has to be chosen per device.** The thresholds tuned on NVIDIA make v2 and v3 10–20% slower than v1 at 16k keys on the iPad.
3. **The per-thread look-back depends on the device.** It is about 10% faster on NVIDIA at 2k–131k keys, but 16% slower on the iPad at 1M keys.
4. **Publishing a tile's counts before ranking removes the fallback's work on Apple.** v1 falls back up to ~10 times per pass at the default spin limit there; v2 and v3 never fall back, even at a spin limit of 0.
5. **For ≤16-bit grid keys on a bandwidth-poor GPU, a counting sort is the next thing to try.** three's serial one already beats every OneSweep at 4M grid keys on the iPad.
6. **On WebKit, the benchmark's timestamp markers lose the device** (see [Known issue](#known-issue-gpu-timestamps-lose-the-device-on-the-ipad)). The iPad is measured by the wall clock of one submit instead.

## Results

Every result on both devices was checked: sorted, a permutation of the input, and stable for both OneSweep versions.

### NVIDIA Blackwell (Chrome 158, Windows)

GPU ms per sort, sort alone, from timestamps, all columns from one session (2026-12-11). Absolute times on this machine vary by about 10% between sessions. Below about 16k keys a cell moves by 5–10 µs between runs: a rerun gave v2 0.027 and v3 0.014 at 16k grid keys.

| Keys | n | three `CountingSort` | webgpu-radix-sort | OneSweep v1 | OneSweep v2 | OneSweep v3 |
|---|---|---|---|---|---|---|
| 14-bit grid | 256 | 1.427 | 0.036 | 0.014 | **0.004** | 0.007 |
| 14-bit grid | 2k | 1.444 | 0.036 | 0.048 | 0.014 | **0.012** |
| 14-bit grid | 16k | 1.431 | 0.037 | 0.053 | 0.039 | **0.007** |
| 14-bit grid | 131k | 1.425 | 0.115 | 0.047 | 0.066 | **0.033** |
| 14-bit grid | 1M | 1.465 | 0.466 | 0.286 | 0.265 | **0.151** |
| 14-bit grid | 4M | 1.652 | 1.942 | 0.986 | 0.914 | **0.483** |
| u32 | 256 | n/a | 0.087 | 0.028 | **0.012** | **0.012** |
| u32 | 2k | n/a | 0.084 | 0.100 | **0.030** | 0.031 |
| u32 | 16k | n/a | 0.090 | 0.101 | 0.052 | **0.035** |
| u32 | 131k | n/a | 0.222 | 0.128 | 0.112 | **0.070** |
| u32 | 1M | n/a | 0.932 | 0.573 | 0.553 | **0.289** |
| u32 | 4M | n/a | 3.935 | 2.028 | 1.896 | **0.902** |

v3 is about 2x faster than v2 from 131k keys up, and 4.4x faster than webgpu-radix-sort at 4M u32 keys. The wall-clock column is mostly submit overhead (0.15–0.2 ms) below 1M keys.

What v3 changed (measured against v2 in the same session):
- **Ranking with subgroup ballots** about halves the time from 131k keys up (4M u32 keys: 1.88 → 0.94 ms). Ranking was the main cost, as suspected. Each key takes 9 ballots (8 digit bits plus "past the end") to find the lanes that share its digit, and one lane per digit adds the subgroup's count to a per-subgroup counter, so a ranking round needs no barriers. Because ranking got cheaper, bigger tiles win sooner, so the subgroup path has its own tile-size thresholds from a new sweep. It loads each subgroup's keys as one contiguous run, which keeps the sort stable.
- **Per-thread look-back**, measured without subgroups: about 10% faster than v2 at 2k–131k keys, where small tiles make the walk back long, and within a few percent of v2 from 1M keys up. Each thread walks back for its own digit with plain loads and no barriers. The workgroup only meets to vote on which stalled tile to count itself.
- At 256 keys, v3 with subgroups is a few µs slower than v2 on grid keys in both runs. Its one-workgroup sort pays for a scan across subgroups in every pass.

What v2 changed (measured against v1 in an earlier session):

- **Tile size by input size** made most of the difference below about 200k keys. v1's 2048-key tiles left only 1–8 workgroups busy at 2k–16k keys; 256-key tiles keep 8–64 busy. A sweep over 1–16 keys per thread on this GPU set the thresholds. 16 keys per thread never won, so v2 stays within the 16 KB of workgroup memory WebGPU guarantees.
- **One workgroup for the whole sort** wins only up to 512 keys, where it is up to 3x faster. Above that, one workgroup running every ranking round in series loses to many small tiles.
- **No buffer clears** gave about 5% at 1M–4M keys.
- **Publishing a tile's counts before ranking** made no measurable difference to speed here. With a spin limit of 0, though, v1 fell back about 170 times per pass at 1M keys and v2 not once: tiles now almost never find a predecessor unpublished. It also means the fallback-at-once column no longer exercises v2's fallback on NVIDIA. It was tested separately, by disabling the early publish, which forced up to 52,741 fallbacks per sort, all with correct results.
- **Unrolling the per-key loops** in the generated WGSL didn't change the sweep, because the compiler already unrolls it. It made the one-workgroup sort about 8% faster.

Per byte moved, OneSweep is still several times slower than a plain copy, so large inputs have room left.

### iPad (Chrome 158 for iOS, which is WebKit on Metal; iPadOS 27.2.1)

GPU ms per sort, from the wall clock of one submit (2026-12-11), because timestamps lose the device here (see [Known issue](#known-issue-gpu-timestamps-lose-the-device-on-the-ipad)). OneSweep records at most 6 dispatches per sort, so that method adds little to it. On the NVIDIA it read about 4% above timestamps for v2 at 4M keys, and a few µs above at small sizes. three's `CountingSort` is still timed by its own timestamps, which work. webgpu-radix-sort was left out; its only iPad run lost the device under timestamps. The browser reports the GPU only as "apple".

| Keys | n | three `CountingSort` | OneSweep v1 | OneSweep v2 |
|---|---|---|---|---|
| 14-bit grid | 256 | 1.989 | 0.150 | **0.070** |
| 14-bit grid | 2k | 1.991 | 0.200 | **0.120** |
| 14-bit grid | 16k | 1.998 | **0.220** | 0.260 |
| 14-bit grid | 131k | 2.050 | **0.460** | **0.460** |
| 14-bit grid | 1M | 2.478 | 2.140 | **1.540** |
| 14-bit grid | 4M | **3.721** | 7.620 | 7.260 |
| u32 | 256 | n/a | 0.270 | **0.080** |
| u32 | 2k | n/a | 0.310 | **0.200** |
| u32 | 16k | n/a | **0.350** | 0.390 |
| u32 | 131k | n/a | 0.790 | **0.730** |
| u32 | 1M | n/a | 4.060 | **2.890** |
| u32 | 4M | n/a | 15.300 | **14.430** |

Fallbacks per digit pass, averaged over every sort the page ran:

| Keys | n | v1, spin limit 64 | v1, spin limit 0 | v2, either |
|---|---|---|---|---|
| 14-bit grid | 131k | 0.5 | 4.7 | 0 |
| 14-bit grid | 1M | 3.0 | 37 | 0 |
| 14-bit grid | 4M | 9.6 | 76 | 0 |
| u32 | 131k | 1.2 | 3.5 | 0 |
| u32 | 1M | 4.4 | 30 | 0 |
| u32 | 4M | 10 | 84 | 0 |

- **The fallback is needed on Apple.** v1 falls back even at the default spin limit of 64, which never happened on NVIDIA. Every result stayed correct, so the fallback works where it matters.
- **v2 never falls back on Apple either, even at a spin limit of 0.** Publishing counts before ranking is what keeps tiles from waiting here.
- **v2 against v1:** 1.5–3.4x faster up to 2k keys, about 1.4x at 1M, and 5% at 4M. **At 16k keys v2 is 10–20% slower.** It uses 256-key tiles there, a threshold tuned on NVIDIA; this GPU seems to want larger tiles at that size.
- **three's `CountingSort` beats both OneSweeps at 4M grid keys** (3.7 against 7.3–7.6 ms), despite its one-thread prefix pass costing a flat ~2 ms. It makes one pass over the keys and writes only an index per key, unstably. A 14-bit OneSweep makes two passes that move keys and values, and this GPU has far less bandwidth than the Blackwell. That makes a parallel counting sort for grid keys (proposal 9 in the analysis) more interesting for phones.
- **Speed:** the iPad is 6–10x slower than the Blackwell from 2k keys up, for v2. The timing methods differ between the two devices, which matters by a few percent for OneSweep.
- **Overhead:** a submit is cheap on the iPad. The reset copy alone took 0.03 ms of wall clock, so wall and GPU times are close.

#### v3 on the iPad (second iPad run)

The iPad has no subgroups, so v3 there is v2 plus the per-thread look-back. GPU ms per sort from the wall clock of one submit, all three versions from the same run:

| Keys | n | OneSweep v1 | OneSweep v2 | OneSweep v3 | v3 against v2 |
|---|---|---|---|---|---|
| 14-bit grid | 256 | 0.160 | **0.060** | **0.060** | same |
| 14-bit grid | 2k | 0.190 | **0.120** | **0.120** | same |
| 14-bit grid | 16k | **0.210** | 0.260 | 0.250 | −4% |
| 14-bit grid | 131k | 0.470 | **0.450** | 0.480 | +7% |
| 14-bit grid | 1M | 2.150 | **1.540** | 1.780 | **+16%** |
| 14-bit grid | 4M | 7.610 | 7.290 | **7.240** | −1% |
| u32 | 256 | 0.270 | **0.080** | **0.080** | same |
| u32 | 2k | 0.320 | **0.190** | **0.190** | same |
| u32 | 16k | **0.340** | 0.390 | 0.370 | −5% |
| u32 | 131k | 0.760 | **0.720** | 0.730 | +1% |
| u32 | 1M | 4.090 | **2.910** | 3.380 | **+16%** |
| u32 | 4M | 14.990 | 14.640 | **14.080** | −4% |

- **The iPad's numbers are reproducible.** v1 and v2 came out within about 2% of the first iPad run (v2 at 1M grid keys 1.54 ms both times, v1 at 4M grid keys 7.62 and 7.61 ms). Differences above about 5% are real.
- **The per-thread look-back is a net loss on the iPad at 1M keys:** 16% slower on both key kinds. It is 1–4% faster at 4M keys and within the noise at 131k and below. Up to 2k keys v2 and v3 run the same code (the one-workgroup sort, or a single short look-back), so they tie.
- **It did not fix the 16k slowdown.** v3 is still 10–20% slower than v1 there. That points at the tile size rather than the look-back: v2 and v3 use 256-key tiles at 16k keys, from the NVIDIA sweep, where v1 used 2048-key tiles.
- **Why the look-back is slower on Apple is not measured.** One hypothesis: in v3 each SIMD group stays in its walk loop until its slowest lane finishes, and threads spin with tight loads on status words not yet published, which may compete with the tiles they are waiting on. v2's threads wait at barriers instead.
- **Fallbacks:** as before, v1 falls back at the default spin limit (up to 9.7 per pass at 4M keys) and v2 and v3 never do.
- **three's `CountingSort` still beats every OneSweep at 4M grid keys** (3.6 against 7.2 ms).

## Known issue: GPU timestamps lose the device on the iPad

With **GPU time** set to timestamps, every sort the page times itself (webgpu-radix-sort, OneSweep v1 and v2) loses the WebGPU device in its GPU-time step. Each had already sorted correctly in its wall-time step. The device-lost reason is "unknown", with no message. Before the page had timeouts, the run then hung, presumably on a wait that the lost device never resolved.

What the runs establish:
- **The timestamp markers are the trigger.** The same batch, 100 × (reset copy, sort) in one command buffer, completes with "wall clock of one submit". That mode differs only by leaving out the markers and the query resolve.
- **The markers alone are fine.** The reset-copy column's batch, markers around copies with no compute work, survived.
- **three's timestamps work.** three writes begin and end timestamps on passes that do work. The page's markers are empty compute passes that write only an end timestamp.

What isn't known is which of those differences Metal rejects. WebKit doesn't pass Metal's error to the page. A likely fix: give each marker pass one tiny dispatch and write both begin and end timestamps, as three does. The page offers it as **timestamps on a dispatch (WebKit test)**; it hasn't been run on the iPad yet. Until it has, use "wall clock of one submit" there.

## Next

- **Tile size per device:** add a keys-per-thread control to the page, sweep it on the iPad, and pick the thresholds by device (or by whether subgroups are present).
- **Look-back per device:** keep the per-thread look-back where it wins (NVIDIA) and v2's lockstep look-back where it doesn't (the iPad at 1M keys). First find out why it loses on Apple.
- **A parallel counting sort for grid keys,** measured on both devices against v3.
- **Run "timestamps on a dispatch" on the iPad.** If it works, make it the default and run webgpu-radix-sort there.
- **Skip the subgroup scan in the one-workgroup sort,** where it costs a few µs on NVIDIA.

## References

- Andy Adinets, Duane Merrill. *Onesweep: A Faster Least Significant Digit Radix Sort for GPUs.* 2022.
- Duane Merrill, Michael Garland. [Single-pass Parallel Prefix Scan with Decoupled Look-back](https://research.nvidia.com/publication/2016-03_single-pass-parallel-prefix-scan-decoupled-look-back). 2016.
- Thomas Smith, Raph Levien, John D. Owens. [Decoupled Fallback: A Portable Single-Pass GPU Scan](https://escholarship.org/uc/item/0bk9z4bt).
- Linh Ha, Jens Krüger, Cláudio Silva. [Fast 4-way parallel radix sorting on GPUs](https://www.sci.utah.edu/~csilva/papers/cgf.pdf). 2009.
- [Linebender wiki: GPU sorting](https://linebender.org/wiki/gpu/sorting/).

## License

[Apache-2.0](LICENSE)
