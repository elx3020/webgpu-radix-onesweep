import assert from 'node:assert/strict';
import { test } from 'node:test';
import { formatMs, isWebKit, makeValues, repeatsFor, spinLimit, unitsPerSecond, vsOneSweep } from './inputs.ts';

test('random values are seeded and masked', () => {
  const a = makeValues(1000, 14, 'random', 1);
  assert.equal(a.length, 1000);
  assert.ok(a.every((v) => v < 1 << 14));
  assert.deepEqual(a, makeValues(1000, 14, 'random', 1));
  assert.notDeepEqual(a, makeValues(1000, 14, 'random', 2));
  assert.ok(makeValues(1000, 32, 'random', 1).some((v) => v >= 2 ** 31));
});

test('patterns', () => {
  const rev = makeValues(1000, 14, 'reversed', 1);
  assert.ok(rev.every((v, i) => i === 0 || rev[i - 1] >= v));
  const near = makeValues(1000, 14, 'nearly sorted', 1);
  const descents = near.filter((v, i) => i > 0 && near[i - 1] > v).length;
  assert.ok(descents > 0 && descents <= 40);
  assert.ok(new Set(makeValues(1000, 14, 'few distinct', 1)).size <= 16);
});

test('speed sets how long a whole sort takes', () => {
  assert.equal(unitsPerSecond(100, 64), Infinity);
  assert.equal(unitsPerSecond(0, 64), 64 / 20); // the whole sort in 20 s
  for (let s = 1; s < 100; s++) assert.ok(unitsPerSecond(s, 64) > unitsPerSecond(s - 1, 64));
  assert.ok(64 / unitsPerSecond(99, 64) < 0.03); // just below full speed: a frame or two
});

test('WebKit detection', () => {
  assert.equal(isWebKit('Mozilla/5.0 (iPad; CPU OS 27_2_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/158.0.8127.86 Mobile/15E148 Safari/604.1'), true);
  assert.equal(isWebKit('Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Safari/605.1.15'), true);
  assert.equal(isWebKit('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/158.0.0.0 Safari/537.36'), false);
  assert.equal(isWebKit('Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:150.0) Gecko/20100101 Firefox/150.0'), false);
});

test('the spin limit is a whole number in 0–256', () => {
  assert.equal(spinLimit('64'), 64);
  assert.equal(spinLimit('0'), 0);
  assert.equal(spinLimit('-1'), 0); // as a u32 it would be 4294967295: no fallback at all
  assert.equal(spinLimit('1e9'), 256);
  assert.equal(spinLimit('3.7'), 3);
  assert.equal(spinLimit(''), 64);
  assert.equal(spinLimit('abc'), 64);
});

test('times and ratios stay readable at the timer resolution', () => {
  assert.equal(formatMs(0.0123), '0.012');
  assert.equal(formatMs(undefined), 'n/a');
  assert.equal(formatMs(0), '< 0.001');
  assert.equal(formatMs(-0.002), '< 0.001');
  assert.equal(vsOneSweep(0.02, 0.02), '1x');
  assert.equal(vsOneSweep(0.033, 0.02), '1.7x slower');
  assert.equal(vsOneSweep(0.01, 0.02), '2.0x faster');
  assert.equal(vsOneSweep(1.439, 0.02), '72x slower');
  for (const [time, base] of [[0.03, 0], [0.03, -0.001], [0, 0.02], [-0.001, 0.02], [undefined, 0.02], [0.02, undefined]]) {
    assert.equal(vsOneSweep(time, base), '');
  }
});

test('small sorts are timed over more repeats', () => {
  assert.equal(repeatsFor(1024), 100);
  assert.equal(repeatsFor(131072), 100);
  assert.equal(repeatsFor(1048576), 20);
  assert.equal(repeatsFor(4194304), 20);
});
