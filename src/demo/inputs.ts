export type Pattern = 'random' | 'nearly sorted' | 'reversed' | 'few distinct';

/** n values below 2^bits, the same for the same seed (xorshift32). */
export function makeValues(n: number, bits: number, pattern: Pattern, seed: number): Uint32Array {
  let state = seed >>> 0 || 1;
  const next = () => {
    state ^= state << 13;
    state ^= state >>> 17;
    state ^= state << 5;
    return state >>> 0;
  };
  const mask = bits === 32 ? 0xffffffff : (1 << bits) - 1;
  const random = () => (next() & mask) >>> 0;
  if (pattern === 'few distinct') {
    const few = Array.from({ length: 16 }, random);
    return Uint32Array.from({ length: n }, () => few[next() % 16]);
  }
  const values = Uint32Array.from({ length: n }, random);
  if (pattern === 'random') return values;
  values.sort();
  if (pattern === 'reversed') return values.reverse();
  // Nearly sorted: about 2% of the values swapped with another at random.
  for (let i = Math.round(0.02 * n); i > 0; i--) {
    const a = next() % n, b = next() % n;
    [values[a], values[b]] = [values[b], values[a]];
  }
  return values;
}

/**
 * Speed 0–100 to tiles (or passes) per second, given how many make up the whole sort: the sort takes
 * 20 s at 0, about a frame at 99 (logarithmic in between), and runs at once at 100. In time, not
 * frames, so it plays the same on displays of every refresh rate.
 */
export function unitsPerSecond(speed: number, total: number): number {
  if (speed >= 100) return Infinity;
  return total / (20 * 0.001 ** (speed / 100));
}

/** Safari, and every browser on iOS and iPadOS, which all run on WebKit. */
export function isWebKit(userAgent: string): boolean {
  return /AppleWebKit/.test(userAgent) && !/Chrome\/|Chromium\/|Edg\/|Firefox\//.test(userAgent);
}

/** The spin-limit field as the sort's u32 uniform takes it: a whole number in 0–256, 64 if unreadable. */
export function spinLimit(text: string): number {
  const value = Number(text);
  if (text.trim() === '' || !Number.isFinite(value)) return 64;
  return Math.min(256, Math.max(0, Math.trunc(value)));
}

/** Below this a time is under the timer's resolution (timestamps are rounded, and a sort can be a few µs). */
const RESOLUTION_MS = 0.0005;

export function formatMs(ms: number | undefined): string {
  if (ms === undefined) return 'n/a';
  return ms < RESOLUTION_MS ? '< 0.001' : ms.toFixed(3);
}

/** How a time compares with OneSweep's; empty when either is unknown or too small to compare. */
export function vsOneSweep(time: number | undefined, base: number | undefined): string {
  if (time === undefined || base === undefined || time < RESOLUTION_MS || base < RESOLUTION_MS) return '';
  const ratio = time / base;
  const x = (r: number) => `${r >= 10 ? r.toFixed(0) : r.toFixed(1)}x`;
  return Math.abs(ratio - 1) < 0.05 ? '1x' : ratio > 1 ? `${x(ratio)} slower` : `${x(1 / ratio)} faster`;
}

/** Sorts per timed batch: more for small sorts, so the batch is long against the timer's rounding. */
export const repeatsFor = (n: number) => (n <= 131072 ? 100 : 20);
