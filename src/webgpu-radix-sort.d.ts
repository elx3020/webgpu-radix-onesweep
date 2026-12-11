// The package ships no typings; this is the part of its API the benchmark and the demo use.
// The demo steps it one 2-bit pass at a time through fields that are plain JavaScript, not API.
declare module 'webgpu-radix-sort' {
  interface Step { pipeline: GPUComputePipeline; bindGroup: GPUBindGroup }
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
    pipelines: { blockSumPipeline: Step; reorderPipeline: Step }[];
    kernels: { prefixSum: { dispatch(pass: GPUComputePassEncoder): void } };
    dispatchSize: { x: number; y: number };
    buffers: { keys: GPUBuffer; tmpKeys: GPUBuffer; values?: GPUBuffer; tmpValues?: GPUBuffer } & Record<string, unknown>;
  }
}
