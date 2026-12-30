#include "prefix-sum.cuh"

struct Hints {
  const char* name;
  bool read_mostly;
  bool out_on_host;
  bool copy_back;
};

__host__ double uvm_sum_opt(const uint64_t* input, uint64_t* output,
                            const uint64_t size, const Hints& h) {
  int device = 0;
  cudaCheckError(cudaGetDevice(&device));
  const uint64_t chunk = std::min(size, kUvmChunk);
  const size_t bytes = size * sizeof(uint64_t);
  Pipeline p;
  pipeline_create(p, chunk, false);

  HRTimer start = HR::now();
  if (h.read_mostly)
    cudaCheckError(
        mem_advise(input, bytes, cudaMemAdviseSetReadMostly, device));
  if (h.out_on_host) {
    cudaCheckError(mem_advise(output, bytes, cudaMemAdviseSetPreferredLocation,
                              cudaCpuDeviceId));
    cudaCheckError(
        mem_advise(output, bytes, cudaMemAdviseSetAccessedBy, device));
  }
  cudaCheckError(cudaMemsetAsync(p.carry, 0, sizeof(uint64_t), p.streams[0]));
  uint64_t i = 0;
  for (uint64_t offset = 0; offset < size; offset += chunk, i++) {
    const uint32_t s = i % kStreams;
    const uint64_t len = std::min(chunk, size - offset);
    const size_t nbytes = len * sizeof(uint64_t);
    cudaCheckError(mem_prefetch(input + offset, nbytes, device, p.streams[s]));
    if (!h.out_on_host)
      cudaCheckError(
          mem_prefetch(output + offset, nbytes, device, p.streams[s]));
    scan_chunk(input + offset, output + offset, len, p.sums[s], p.carry,
               p.streams[s], i > 0 ? p.done[(i - 1) % kStreams] : nullptr,
               p.done[s]);
    if (h.copy_back && !h.out_on_host)
      cudaCheckError(
          mem_prefetch(output + offset, nbytes, cudaCpuDeviceId, p.streams[s]));
  }
  cudaCheckError(cudaDeviceSynchronize());
  HRTimer stop = HR::now();

  if (h.read_mostly)
    cudaCheckError(
        mem_advise(input, bytes, cudaMemAdviseUnsetReadMostly, device));
  if (h.out_on_host) {
    cudaCheckError(mem_advise(
        output, bytes, cudaMemAdviseUnsetPreferredLocation, cudaCpuDeviceId));
    cudaCheckError(
        mem_advise(output, bytes, cudaMemAdviseUnsetAccessedBy, device));
  }
  pipeline_destroy(p);
  return duration_cast<microseconds>(stop - start).count() / 1000.0;
}

const Hints kVariants[] = {
    {"prefetch", false, false, false},
    {"prefetch + read-mostly input", true, false, false},
    {"prefetch + read-mostly input + prefetch output to host", true, false,
     true},
    {"prefetch + read-mostly input + output preferred on host", true, true,
     false},
    {"prefetch + output preferred on host", false, true, false},
};

__host__ void run_uvm_variants(const uint64_t* h_input, const uint64_t* h_ref,
                               uint64_t* um_in, uint64_t* um_out,
                               const uint64_t size) {
  for (const Hints& h : kVariants) {
    std::copy_n(h_input, size, um_in);
    std::fill_n(um_out, size, 0);
    cout << "UVM optimized (" << h.name
         << "): " << uvm_sum_opt(um_in, um_out, size, h) << " ms\n";
    check_result(h_ref, um_out, size);
  }
}

#ifndef PREFIX_SUM_NO_MAIN
int main(int argc, char** argv) {
  const uint64_t size = parse_size(argc, argv);
  void* reserved = limit_gpu_memory();

  auto* h_input = new uint64_t[size];
  generate_random_input(h_input, size);
  auto* h_ref = new uint64_t[size];
  inclusive_prefix_sum(h_input, h_ref, size);
  cout << h_ref[size - 1] << "\n";

  uint64_t* um_in = nullptr;
  uint64_t* um_out = nullptr;
  cudaCheckError(cudaMallocManaged(&um_in, size * sizeof(uint64_t)));
  cudaCheckError(cudaMallocManaged(&um_out, size * sizeof(uint64_t)));
  run_uvm_variants(h_input, h_ref, um_in, um_out, size);

  cudaCheckError(cudaFree(um_in));
  cudaCheckError(cudaFree(um_out));
  release_gpu_memory(reserved);
  delete[] h_input;
  delete[] h_ref;
  return EXIT_SUCCESS;
}
#endif
