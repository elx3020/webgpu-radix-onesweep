import assert from 'node:assert/strict';
import { test } from 'node:test';

// Node has no WebGPU, like a browser without it: the page's modules must still load, so the page can say so.
test('the demo modules load without WebGPU', async () => {
  assert.equal(typeof (globalThis as { GPUBufferUsage?: unknown }).GPUBufferUsage, 'undefined');
  // steppers.ts is left out: Node can't strip onesweep.ts's parameter properties (its WebGPU use is all inside the class).
  for (const module of ['./gpu.ts', './draw.ts', './timing.ts', './inputs.ts']) await import(module);
});
