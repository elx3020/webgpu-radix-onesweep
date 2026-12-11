/** Sorted keys, and values that are each key's original index: a stable sort keeps equal keys in index order. */
export function verdict(original: Uint32Array, keys: Uint32Array, values: Uint32Array): string {
  const n = original.length;
  const seen = new Uint8Array(n);
  let stable = true;
  for (let i = 0; i < n; i++) {
    const v = values[i];
    if (v >= n || seen[v]) return `✗ values not a permutation at ${i}`;
    seen[v] = 1;
    if (keys[i] !== original[v]) return `✗ key/value mismatch at ${i}`;
    if (i > 0 && keys[i - 1] > keys[i]) return `✗ out of order at ${i}`;
    if (i > 0 && keys[i - 1] === keys[i] && values[i - 1] > values[i]) stable = false;
  }
  return stable ? '✓' : '✓ unstable';
}
