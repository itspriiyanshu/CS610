#include "prefix-sum.cuh"

__host__ double uvm_sum_basic(const uint64_t* input, uint64_t* output,
                              const uint64_t size) {
  uint64_t* d_block_sums = nullptr;
  cudaCheckError(
      cudaMalloc(&d_block_sums, num_blocks(size) * sizeof(uint64_t)));

  HRTimer start = HR::now();
  inclusive_scan_on_device(input, output, size, d_block_sums, 0);
  cudaCheckError(cudaDeviceSynchronize());
  HRTimer stop = HR::now();

  cudaCheckError(cudaFree(d_block_sums));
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

  uint64_t* um_in = nullptr;
  uint64_t* um_out = nullptr;
  cudaCheckError(cudaMallocManaged(&um_in, size * sizeof(uint64_t)));
  cudaCheckError(cudaMallocManaged(&um_out, size * sizeof(uint64_t)));
  std::copy_n(h_input, size, um_in);
  cout << "UVM basic: " << uvm_sum_basic(um_in, um_out, size) << " ms\n";
  check_result(h_ref, um_out, size);

  cudaCheckError(cudaFree(um_in));
  cudaCheckError(cudaFree(um_out));
  release_gpu_memory(reserved);
  delete[] h_input;
  delete[] h_ref;
  return EXIT_SUCCESS;
}
#endif
