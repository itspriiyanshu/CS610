#pragma once

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cuda.h>
#include <iostream>
#include <random>

using std::cerr;
using std::cout;
using std::endl;

using std::chrono::duration_cast;
using HR = std::chrono::high_resolution_clock;
using HRTimer = HR::time_point;
using std::chrono::microseconds;
using std::chrono::milliseconds;

const uint32_t kBlockSize = 256;
const uint64_t kGpuMemoryLimit = 2ULL << 30;
const uint32_t kThreads = 256;
const uint32_t kItems = 8;
const uint32_t kTile = kThreads * kItems;
const uint32_t kWarps = kThreads / 32;
const uint64_t kCteChunk = 16ULL << 20;
const uint64_t kUvmChunk = 32ULL << 20;
const uint32_t kStreams = 2;
const uint32_t kMask = 0xFFFFFFFF;

#define cudaCheckError(ans)                                                    \
  {                                                                            \
    gpuAssert((ans), __FILE__, __LINE__);                                      \
  }
inline void gpuAssert(cudaError_t code, const char* file, int line,
                      bool abort = true) {
  if (code != cudaSuccess) {
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file,
            line);
    if (abort)
      exit(code);
  }
}

__device__ void block_inclusive_scan(uint64_t* s) {
  for (uint32_t offset = 1; offset < blockDim.x; offset <<= 1) {
    uint64_t v = threadIdx.x >= offset ? s[threadIdx.x - offset] : 0;
    __syncthreads();
    s[threadIdx.x] += v;
    __syncthreads();
  }
}

__global__ void block_scan_kernel(const uint64_t* in, uint64_t* out,
                                  uint64_t size, uint64_t* block_sums) {
  __shared__ uint64_t s[kBlockSize];
  const uint64_t idx =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  s[threadIdx.x] = idx < size ? in[idx] : 0;
  __syncthreads();
  block_inclusive_scan(s);
  if (idx < size)
    out[idx] = s[threadIdx.x];
  if (threadIdx.x == blockDim.x - 1)
    block_sums[blockIdx.x] = s[threadIdx.x]; // block sum
}

__global__ void scan_block_sums_kernel(uint64_t* block_sums, uint64_t count) {
  __shared__ uint64_t s[kBlockSize];
  __shared__ uint64_t carry;
  if (threadIdx.x == 0)
    carry = 0;
  __syncthreads();
  for (uint64_t base = 0; base < count; base += blockDim.x) { // batching
    const uint64_t idx = base + threadIdx.x;
    s[threadIdx.x] = idx < count ? block_sums[idx] : 0;
    __syncthreads();
    block_inclusive_scan(s);
    if (idx < count)
      block_sums[idx] = s[threadIdx.x] + carry;
    __syncthreads();
    if (threadIdx.x == 0)
      carry += s[blockDim.x - 1];
    __syncthreads();
  }
}

__global__ void add_block_offsets_kernel(uint64_t* out,
                                         const uint64_t* block_sums,
                                         uint64_t size, uint64_t carry) {
  const uint64_t idx =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= size)
    return;
  const uint64_t offset = blockIdx.x > 0 ? block_sums[blockIdx.x - 1] : 0;
  out[idx] += offset + carry;
}

__device__ inline uint32_t padded(uint32_t i) { return i + i / 16; }

__device__ uint64_t block_inclusive_sum(uint64_t v, uint64_t& total) {
  __shared__ uint64_t wsum[kWarps];
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t warp = threadIdx.x / 32;
  for (uint32_t offset = 1; offset < 32; offset <<= 1) {
    const uint64_t n = __shfl_up_sync(kMask, v, offset);
    if (lane >= offset)
      v += n;
  }
  if (lane == 31)
    wsum[warp] = v;
  __syncthreads();
  if (warp == 0) {
    uint64_t w = lane < kWarps ? wsum[lane] : 0;
    for (uint32_t offset = 1; offset < kWarps; offset <<= 1) {
      const uint64_t n = __shfl_up_sync(kMask, w, offset);
      if (lane >= offset)
        w += n;
    }
    if (lane < kWarps)
      wsum[lane] = w;
  }
  __syncthreads();
  total = wsum[kWarps - 1];
  if (warp > 0)
    v += wsum[warp - 1];
  __syncthreads();
  return v;
}

__global__ void tile_reduce_kernel(const uint64_t* in, uint64_t size,
                                   uint64_t* sums) {
  const uint64_t base = static_cast<uint64_t>(blockIdx.x) * kTile;
  uint64_t sum = 0;
  for (uint32_t j = 0; j < kItems; j++) {
    const uint64_t idx = base + j * kThreads + threadIdx.x;
    if (idx < size)
      sum += in[idx];
  }
  uint64_t total = 0;
  block_inclusive_sum(sum, total);
  if (threadIdx.x == 0)
    sums[blockIdx.x] = total;
}

__global__ void scan_tile_sums_kernel(uint64_t* sums, uint64_t count,
                                      uint64_t* carry) {
  uint64_t run = *carry;
  for (uint64_t base = 0; base < count; base += kTile) {
    const uint64_t beg = base + threadIdx.x * kItems;
    uint64_t vals[kItems];
    uint64_t sum = 0;
    for (uint32_t j = 0; j < kItems; j++) {
      vals[j] = sum;
      sum += beg + j < count ? sums[beg + j] : 0;
    }
    uint64_t total = 0;
    const uint64_t pre = run + block_inclusive_sum(sum, total) - sum;
    for (uint32_t j = 0; j < kItems; j++) {
      if (beg + j < count)
        sums[beg + j] = vals[j] + pre;
    }
    run += total;
  }
  if (threadIdx.x == 0)
    *carry = run;
}

__global__ void tile_scan_kernel(const uint64_t* in, uint64_t* out,
                                 uint64_t size, const uint64_t* offs) {
  __shared__ uint64_t s[kTile + kTile / 16];
  const uint64_t base = static_cast<uint64_t>(blockIdx.x) * kTile;
  for (uint32_t j = 0; j < kItems; j++) {
    const uint32_t i = j * kThreads + threadIdx.x;
    s[padded(i)] = base + i < size ? in[base + i] : 0;
  }
  __syncthreads();

  uint64_t vals[kItems];
  uint64_t sum = 0;
  for (uint32_t j = 0; j < kItems; j++) {
    sum += s[padded(threadIdx.x * kItems + j)];
    vals[j] = sum;
  }
  uint64_t total = 0;
  const uint64_t pre = block_inclusive_sum(sum, total) - sum + offs[blockIdx.x];
  for (uint32_t j = 0; j < kItems; j++)
    s[padded(threadIdx.x * kItems + j)] = vals[j] + pre;
  __syncthreads();

  for (uint32_t j = 0; j < kItems; j++) {
    const uint32_t i = j * kThreads + threadIdx.x;
    if (base + i < size)
      out[base + i] = s[padded(i)];
  }
}

__host__ void check_result(const uint64_t* w_ref, const uint64_t* w_opt,
                           const uint64_t size) {
  for (uint64_t i = 0; i < size; i++) {
    if (w_ref[i] != w_opt[i]) {
      cout << "Differences found between the two arrays.\n";
      assert(false);
    }
  }
  cout << "No differences found between base and test versions\n";
}

__host__ void generate_random_input(uint64_t* data, const uint64_t size) {
  std::mt19937_64 rng(42);
  std::uniform_int_distribution<uint64_t> dist(0, (1ULL << 32) - 1);
  for (uint64_t i = 0; i < size; i++) {
    data[i] = dist(rng);
  }
}

__host__ void inclusive_prefix_sum(const uint64_t* input, uint64_t* output,
                                   const uint64_t size) {
  output[0] = input[0];
  for (uint64_t i = 1; i < size; i++) {
    output[i] = output[i - 1] + input[i];
  }
}

__host__ uint64_t num_blocks(const uint64_t size) {
  return (size + kBlockSize - 1) / kBlockSize;
}

__host__ uint64_t num_tiles(const uint64_t size) {
  return (size + kTile - 1) / kTile;
}

__host__ void scan_chunk(const uint64_t* in, uint64_t* out, const uint64_t size,
                         uint64_t* sums, uint64_t* carry, cudaStream_t stream,
                         cudaEvent_t prev, cudaEvent_t done) {
  const uint64_t tiles = num_tiles(size);
  tile_reduce_kernel<<<tiles, kThreads, 0, stream>>>(in, size, sums);
  if (prev != nullptr)
    cudaCheckError(cudaStreamWaitEvent(stream, prev, 0));
  scan_tile_sums_kernel<<<1, kThreads, 0, stream>>>(sums, tiles, carry);
  cudaCheckError(cudaEventRecord(done, stream));
  tile_scan_kernel<<<tiles, kThreads, 0, stream>>>(in, out, size, sums);
  cudaCheckError(cudaGetLastError());
}

struct Pipeline {
  cudaStream_t streams[kStreams];
  cudaEvent_t done[kStreams];
  uint64_t* sums[kStreams];
  uint64_t* buf[kStreams];
  uint64_t* carry;
};

__host__ void pipeline_create(Pipeline& p, const uint64_t chunk, bool alloc) {
  for (uint32_t s = 0; s < kStreams; s++) {
    cudaCheckError(
        cudaStreamCreateWithFlags(&p.streams[s], cudaStreamNonBlocking));
    cudaCheckError(
        cudaEventCreateWithFlags(&p.done[s], cudaEventDisableTiming));
    cudaCheckError(cudaMalloc(&p.sums[s], num_tiles(chunk) * sizeof(uint64_t)));
    p.buf[s] = nullptr;
    if (alloc)
      cudaCheckError(cudaMalloc(&p.buf[s], chunk * sizeof(uint64_t)));
  }
  cudaCheckError(cudaMalloc(&p.carry, sizeof(uint64_t)));
}

__host__ void pipeline_destroy(Pipeline& p) {
  for (uint32_t s = 0; s < kStreams; s++) {
    cudaCheckError(cudaStreamDestroy(p.streams[s]));
    cudaCheckError(cudaEventDestroy(p.done[s]));
    cudaCheckError(cudaFree(p.sums[s]));
    if (p.buf[s] != nullptr)
      cudaCheckError(cudaFree(p.buf[s]));
  }
  cudaCheckError(cudaFree(p.carry));
}

__host__ void inclusive_scan_on_device(const uint64_t* in, uint64_t* out,
                                       const uint64_t size,
                                       uint64_t* block_sums,
                                       const uint64_t carry) {
  const uint64_t blocks = num_blocks(size);
  block_scan_kernel<<<blocks, kBlockSize>>>(in, out, size, block_sums);
  scan_block_sums_kernel<<<1, kBlockSize>>>(block_sums, blocks);
  add_block_offsets_kernel<<<blocks, kBlockSize>>>(out, block_sums, size,
                                                   carry);
  cudaCheckError(cudaGetLastError());
}

__host__ cudaMemLocation mem_location(int device) {
  cudaMemLocation loc = {};
  if (device == cudaCpuDeviceId) {
    loc.type = cudaMemLocationTypeHost;
  } else {
    loc.type = cudaMemLocationTypeDevice;
    loc.id = device;
  }
  return loc;
}

__host__ cudaError_t mem_advise(const void* ptr, size_t bytes,
                                cudaMemoryAdvise advice, int device) {
#if CUDART_VERSION >= 13000
  return cudaMemAdvise(ptr, bytes, advice, mem_location(device));
#else
  return cudaMemAdvise_v2(ptr, bytes, advice, mem_location(device));
#endif
}

__host__ cudaError_t mem_prefetch(const void* ptr, size_t bytes, int device,
                                  cudaStream_t stream) {
#if CUDART_VERSION >= 13000
  return cudaMemPrefetchAsync(ptr, bytes, mem_location(device), 0, stream);
#else
  return cudaMemPrefetchAsync_v2(ptr, bytes, mem_location(device), 0, stream);
#endif
}

__host__ uint64_t parse_size(int argc, char** argv) {
  const uint64_t size = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 0;
  if (size == 0) {
    cerr << "Usage: " << argv[0] << " <number of elements>\n";
    exit(EXIT_FAILURE);
  }
  return size;
}

__host__ void* limit_gpu_memory() {
  size_t free_bytes = 0;
  size_t total_bytes = 0;
  cudaCheckError(cudaMemGetInfo(&free_bytes, &total_bytes));
  void* reserved = nullptr;
  if (free_bytes > kGpuMemoryLimit) {
    cudaCheckError(cudaMalloc(&reserved, free_bytes - kGpuMemoryLimit));
  }
  return reserved;
}

__host__ void release_gpu_memory(void* reserved) {
  if (reserved != nullptr) {
    cudaCheckError(cudaFree(reserved));
  }
}
