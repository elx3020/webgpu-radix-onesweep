// The package ships no typings; this is the part of its API the benchmark uses.
declare module 'webgpu-radix-sort' {
  export class RadixSortKernel {
    constructor(options: {
      device: GPUDevice;
      keys: GPUBuffer;
      values?: GPUBuffer;
      count: number;
      bit_count?: number;
      workgroup_size?: { x: number; y: number };
      check_order?: boolean;
      local_shuffle?: boolean;
      avoid_bank_conflicts?: boolean;
    });
    dispatch(pass: GPUComputePassEncoder): void;
  }
}
