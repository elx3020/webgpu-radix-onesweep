# Benchmarks

How the sort is measured, results on an NVIDIA Blackwell and an iPad, how each change paid off, and what comes next. For what the sort is and how it works, see the [README](README.md).

## The benchmark page

The benchmark page sorts the same keys with each method on one WebGPU device, reads every result back, and checks that it is sorted, a permutation of the input, and stable.

| Method | Notes |
|---|---|
| three.js `CountingSort` (0.187) | One counting pass; keys of 16 bits or fewer only |
| [webgpu-radix-sort](https://github.com/kishimisu/WebGPU-Radix-Sort) (1.0.7) | 4-way radix sort, 2 bits a pass (Ha, Krüger & Silva 2009) |
| OneSweep | This repo, at the page's spin limit |
| OneSweep, fallback at once | Spin limit 0: a workgroup falls back on the first look that finds a tile unpublished |

Keys are 14-bit "grid" keys (contact-grid cell hashes) and full u32 keys, from 256 to 4M of them.

Versions under development live in a local, gitignored `lab/` folder. The benchmark adds a column for every `lab/onesweep-*.ts` it finds, which is how a candidate is measured before it replaces `src/onesweep.ts`.

### Running it

It runs on [GitHub Pages](https://elx3020.github.io/webgpu-radix-onesweep/bench.html), or locally:

```sh
npm install
npm run dev        # http://localhost:5175 (the demo; the benchmark is /bench.html)
npm run dev:phone  # https on the LAN, for WebGPU on a phone
```

Open `/bench.html` in a browser with WebGPU and press **Run**, or open `/bench.html?run` to start at once. Untick a sort to leave it out.

**GPU time** picks how the GPU column is measured. Each option times a batch of 100 sorts in one command buffer, minus 100 reset copies:
- **timestamps** (default): timestamp markers around each batch. Coarse browser timestamps divide out over the batch. This loses the device on the iPad (see [Known issue](#known-issue-gpu-timestamps-lose-the-device-on-the-ipad)).
- **timestamps on a dispatch (WebKit test)**: the same markers, but each one runs one tiny dispatch and writes timestamps at its beginning and end, as three does. On NVIDIA it agrees with plain timestamps within the noise (4M u32 keys: 0.879 against 0.883 ms). Not yet run on the iPad.
- **wall clock of one submit**: from submitting the batch until the queue is done. It needs no timestamps, but it includes the browser's work processing the commands, which inflates sorts with many dispatches.
- **off**.

The output is Markdown: one table per key kind, then every error and warning the page saw (console errors and warnings, GPU errors, device loss). Each cell shows wall ms (median, one submit per sort, including a reset copy of the input) / GPU ms, then the check. A step that takes over 30 s, or a lost device, stops the run and names the step.

## Results

Every result on both devices was checked: sorted, a permutation of the input, and stable.

### NVIDIA Blackwell (Chrome 158, Windows)

GPU ms per sort, sort alone, from timestamps, all columns from one session (2026-12-11). Absolute times on this machine vary by about 10% between sessions, and below about 16k keys a cell moves by 5–10 µs between runs.

| Keys | n | three `CountingSort` | webgpu-radix-sort | OneSweep |
|---|---|---|---|---|
| 14-bit grid | 256 | 1.438 | 0.036 | **0.007** |
| 14-bit grid | 2k | 1.426 | 0.037 | **0.012** |
| 14-bit grid | 16k | 1.414 | 0.033 | **0.014** |
| 14-bit grid | 131k | 1.418 | 0.115 | **0.033** |
| 14-bit grid | 1M | 1.471 | 0.452 | **0.141** |
| 14-bit grid | 4M | 1.643 | 1.988 | **0.464** |
| u32 | 256 | n/a | 0.071 | **0.013** |
| u32 | 2k | n/a | 0.087 | **0.023** |
| u32 | 16k | n/a | 0.074 | **0.039** |
| u32 | 131k | n/a | 0.222 | **0.069** |
| u32 | 1M | n/a | 0.930 | **0.281** |
| u32 | 4M | n/a | 3.771 | **0.864** |

- OneSweep is 1.9–5.5x faster than webgpu-radix-sort at every size, and 4.4x at 4M u32 keys.
- three's `CountingSort` costs a flat ~1.4 ms at any size: its prefix pass is one thread looping over all 16,384 bins. OneSweep is 3.5x faster even at 4M grid keys.
- No fallback ran, even at a spin limit of 0: tiles publish their counts so early that none finds a predecessor unpublished.
- The wall-clock column (not shown) is mostly submit overhead, 0.15–0.2 ms, below 1M keys.

### iPad (Chrome 158 for iOS, which is WebKit on Metal; iPadOS 27.2.1)

GPU ms per sort from the wall clock of one submit (2026-12-11), because timestamps lose the device here (see [Known issue](#known-issue-gpu-timestamps-lose-the-device-on-the-ipad)). OneSweep records at most 6 dispatches per sort, so that method adds little: on the NVIDIA it read about 4% above timestamps at 4M keys. three's `CountingSort` is timed by its own timestamps, which work. webgpu-radix-sort was left out; its only iPad run lost the device under timestamps. The iPad's WebGPU has no subgroups, so this is OneSweep's bitmask ranking. The browser reports the GPU only as "apple".

| Keys | n | three `CountingSort` | OneSweep |
|---|---|---|---|
| 14-bit grid | 256 | 1.991 | **0.060** |
| 14-bit grid | 2k | 1.993 | **0.120** |
| 14-bit grid | 16k | 1.996 | **0.250** |
| 14-bit grid | 131k | 2.050 | **0.480** |
| 14-bit grid | 1M | 2.419 | **1.780** |
| 14-bit grid | 4M | **3.635** | 7.240 |
| u32 | 256 | n/a | 0.080 |
| u32 | 2k | n/a | 0.190 |
| u32 | 16k | n/a | 0.370 |
| u32 | 131k | n/a | 0.730 |
| u32 | 1M | n/a | 3.380 |
| u32 | 4M | n/a | 14.080 |

- **No fallback ran here either, even at a spin limit of 0.** The first version, which published its counts only after ranking, fell back up to ~10 times per pass on this GPU at the default spin limit of 64 (and up to 84 at 0), every result still correct. So the fallback is needed on Apple, and publishing early keeps it from running.
- **three's `CountingSort` beats OneSweep at 4M grid keys** (3.6 against 7.2 ms), despite its flat ~2 ms prefix pass. It makes one pass over the keys and writes only an index per key, unstably; a 14-bit OneSweep makes two passes that move keys and values, and this GPU has far less bandwidth than the Blackwell.
- **This GPU wants other tuning than NVIDIA's.** Earlier versions were faster at two sizes: 16% at 1M keys (with the look-back that moves all threads together) and 10–20% at 16k keys (with 2048-key tiles). See [Next](#next).
- iPad runs reproduce within about 2%; the iPad is 8–18x slower than the Blackwell from 2k keys up.

## How it got here

Each change was measured against the version before it, in the same session, and kept only if it won somewhere. GPU ms per sort.

| Change | NVIDIA Blackwell | iPad |
|---|---|---|
| **First version:** 2048-key tiles, bitmask ranking, look-back with all threads in step, buffers cleared every sort | 4M u32: 2.03 ms | 4M u32: 15.0 ms |
| **Tile size by input size** (256 keys up to 16k keys, growing above) | Most of the gain below ~200k keys: 2k u32 0.100 → 0.030 ms | Faster up to 2k keys, but 10–20% slower at 16k keys |
| **One workgroup for ≤512 keys,** one dispatch | Up to 3x faster at those sizes | 1.5–3.4x faster up to 2k keys, with the tile-size change |
| **No buffer clears** | About 5% at 1M–4M keys | |
| **Publishing a tile's counts before ranking** | No speed change; fallbacks at a spin limit of 0 fell from ~170 per pass to none | Fallbacks at the default spin limit fell from up to ~10 per pass to none |
| **Unrolled per-key loops** | 8% on the one-workgroup sort; nothing on the sweep, which the compiler already unrolls | |
| **Ranking with subgroup ballots** | About 2x from 131k keys up: 4M u32 1.90 → 0.90 ms. Ranking was the main cost. Bigger tiles now win sooner, so this path has its own tile sizes | No subgroups |
| **Per-thread look-back** | About 10% faster at 2k–131k keys (measured without subgroups), within a few percent above | 16% slower at 1M keys, 1–4% faster at 4M |
| **Subgroup index from a counter** | No measurable cost (4M u32: 0.880 → 0.864 ms). Removes the assumption that subgroup w is invocations 32w to 32w + 31 | No subgroups |

The fallback was also tested by force: with the early publish disabled and a spin limit of 0, every tile has to fall back (up to 52,741 fallbacks per sort), and every result was correct.

Per byte moved, OneSweep is still several times slower than a plain copy, so large inputs have room left.

## Known issue: GPU timestamps lose the device on the iPad

With **GPU time** set to timestamps, every sort the page times itself (webgpu-radix-sort and OneSweep) loses the WebGPU device in its GPU-time step. Each had already sorted correctly in its wall-time step. The device-lost reason is "unknown", with no message. Before the page had timeouts, the run then hung, presumably on a wait that the lost device never resolved.

What the runs establish:
- **The timestamp markers are the trigger.** The same batch, 100 × (reset copy, sort) in one command buffer, completes with "wall clock of one submit". That mode differs only by leaving out the markers and the query resolve.
- **The markers alone are fine.** The reset-copy column's batch, markers around copies with no compute work, survived.
- **three's timestamps work.** three writes begin and end timestamps on passes that do work. The page's markers are empty compute passes that write only an end timestamp.

What isn't known is which of those differences Metal rejects. WebKit doesn't pass Metal's error to the page. A likely fix: give each marker pass one tiny dispatch and write both begin and end timestamps, as three does. The page offers it as **timestamps on a dispatch (WebKit test)**; it hasn't been run on the iPad yet. Until it has, use "wall clock of one submit" there. The [demo](https://elx3020.github.io/webgpu-radix-onesweep/) already times WebKit with the wall clock.

## Next

- **Tile size per device:** add a keys-per-thread control to the page, sweep it on the iPad, and pick the thresholds by device.
- **Look-back per device:** keep the per-thread look-back where it wins (NVIDIA) and the one that moves all threads together where it doesn't (the iPad at 1M keys). First find out why it loses on Apple.
- **A parallel counting sort for grid keys,** measured on both devices against OneSweep.
- **Run "timestamps on a dispatch" on the iPad.** If it works, make it the default and run webgpu-radix-sort there.
- **Skip the subgroup scan in the one-workgroup sort,** where it costs a few µs on NVIDIA.
