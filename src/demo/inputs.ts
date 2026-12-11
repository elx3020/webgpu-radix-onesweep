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

/** Speed 0–100 to tiles (or passes) per frame: 1 at 0, all at 100, logarithmic in between. */
export function unitsPerFrame(speed: number, unitsPerPass: number): number {
  if (speed >= 100) return Infinity;
  return Math.max(1, Math.min(unitsPerPass, Math.round(unitsPerPass ** (speed / 100))));
}

/** Safari, and every browser on iOS and iPadOS, which all run on WebKit. */
export function isWebKit(userAgent: string): boolean {
  return /AppleWebKit/.test(userAgent) && !/Chrome\/|Chromium\/|Edg\/|Firefox\//.test(userAgent);
}
