#include "prefix-sum.cuh"

__host__ double cte_sum_opt(const uint64_t* h_input, uint64_t* h_output,
                            const uint64_t size) {
  const uint64_t chunk = std::min(size, kCteChunk);
  Pipeline p;
  pipeline_create(p, chunk, true);

  HRTimer start = HR::now();
  cudaCheckError(cudaMemsetAsync(p.carry, 0, sizeof(uint64_t), p.streams[0]));
  uint64_t i = 0;
  for (uint64_t offset = 0; offset < size; offset += chunk, i++) {
    const uint32_t s = i % kStreams;
    const uint64_t len = std::min(chunk, size - offset);
    cudaCheckError(cudaMemcpyAsync(p.buf[s], h_input + offset,
                                   len * sizeof(uint64_t),
                                   cudaMemcpyHostToDevice, p.streams[s]));
    scan_chunk(p.buf[s], p.buf[s], len, p.sums[s], p.carry, p.streams[s],
               i > 0 ? p.done[(i - 1) % kStreams] : nullptr, p.done[s]);
    cudaCheckError(cudaMemcpyAsync(h_output + offset, p.buf[s],
                                   len * sizeof(uint64_t),
                                   cudaMemcpyDeviceToHost, p.streams[s]));
  }
  cudaCheckError(cudaDeviceSynchronize());
  HRTimer stop = HR::now();

  pipeline_destroy(p);
  return duration_cast<microseconds>(stop - start).count() / 1000.0;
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

  uint64_t* pin_in = nullptr;
  uint64_t* pin_out = nullptr;
  cudaCheckError(cudaMallocHost(&pin_in, size * sizeof(uint64_t)));
  cudaCheckError(cudaMallocHost(&pin_out, size * sizeof(uint64_t)));
  std::copy_n(h_input, size, pin_in);
  cout << "CTE optimized: " << cte_sum_opt(pin_in, pin_out, size) << " ms\n";
  check_result(h_ref, pin_out, size);

  cudaCheckError(cudaFreeHost(pin_in));
  cudaCheckError(cudaFreeHost(pin_out));
  release_gpu_memory(reserved);
  delete[] h_input;
  delete[] h_ref;
  return EXIT_SUCCESS;
}
#endif
